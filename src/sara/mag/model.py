"""Syclient MAG (`SaraMAGModel`) — Fixed-Parameter Reasoning Architecture.

Combines three architectural pillars:
  A. Prelude -> Weight-Tied Recurrent Core -> Coda with h_0 input injection,
     truncated BPTT over depth (`bptt_depth_steps`), and an Adaptive Halting Gate.
  B. Gated Delta-Rule Fast-Weight Memory (`O(1)` state size per layer/depth slot).
  C. Internal Critic / Consistency Head for latent self-verification.

Recurrent Depth State Handling:
    Each unique Prelude block (`L_pre`) and Coda block (`L_coda`) maintains one
    `DeltaRuleState`. Within the weight-tied Recurrent Core (`L_core` unique blocks
    executed for up to `R` depth steps), each `(depth_step r, core_layer l)` pair
    maintains its own independent `DeltaRuleState` (`core_states[r][l]`).
    This guarantees:
      1. Strict causality across sequence dimension `T` (depth `r` at position `t`
         never sees tokens `> t` from any depth).
      2. Exact mathematical equivalence between full-sequence chunkwise prefill
         and token-by-token recurrent decoding.
      3. Strictly O(1) memory footprint with respect to sequence length `T`.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint

from sara.mag.blocks import (
    AdaLNZeroModulator,
    AdaptiveHaltingGate,
    BlockState,
    InternalCriticHead,
    LatentBranchProposer,
    SaraMAGBlock,
    StepLoRALinear,
)
from sara.mag.config import SaraMAGConfig
from sara.mag.delta_rule import DeltaRuleState
from sara.mag.episodic_memory import EpisodicState


@dataclass
class SaraMAGState:
    """Complete O(1) Dual-Layer recurrent state (L1 Delta-Rule + L2 Episodic Memory).

    Attributes:
        prelude_states: One `BlockState` per prelude block (`len == n_prelude_layers`).
        core_states: Nested list `core_states[r][l]` for depth step `r` and core block `l`.
            Length along `r` is at least `max_recurrent_steps` (unvisited slots may be `None`).
        coda_states: One `BlockState` per coda block (`len == n_coda_layers`).
    """

    prelude_states: list[BlockState]
    core_states: list[list[BlockState | None]]
    coda_states: list[BlockState]

    def state_bytes(self) -> int:
        """Total byte footprint of all allocated L1+L2 state tensors (O(1) in T)."""
        total = sum(s.state_bytes() for s in self.prelude_states)
        for depth_slot in self.core_states:
            for s in depth_slot:
                if s is not None:
                    total += s.state_bytes()
        total += sum(s.state_bytes() for s in self.coda_states)
        return total

    def tensor_shapes(self) -> dict[str, tuple[int, ...]]:
        """Return a mapping of L1+L2 state names to tensor shapes for verification/telemetry."""
        shapes: dict[str, tuple[int, ...]] = {}
        for i, s in enumerate(self.prelude_states):
            shapes[f"prelude.{i}.S"] = tuple(s.delta_state.S.shape)
            shapes[f"prelude.{i}.conv"] = tuple(s.delta_state.conv_state.shape)
            if s.episodic_state is not None:
                shapes[f"prelude.{i}.E"] = tuple(s.episodic_state.E.shape)
        for r, depth_slot in enumerate(self.core_states):
            for l, s in enumerate(depth_slot):
                if s is not None:
                    shapes[f"core.r{r}.l{l}.S"] = tuple(s.delta_state.S.shape)
                    shapes[f"core.r{r}.l{l}.conv"] = tuple(s.delta_state.conv_state.shape)
                    if s.episodic_state is not None:
                        shapes[f"core.r{r}.l{l}.E"] = tuple(s.episodic_state.E.shape)
        for i, s in enumerate(self.coda_states):
            shapes[f"coda.{i}.S"] = tuple(s.delta_state.S.shape)
            shapes[f"coda.{i}.conv"] = tuple(s.delta_state.conv_state.shape)
            if s.episodic_state is not None:
                shapes[f"coda.{i}.E"] = tuple(s.episodic_state.E.shape)
        return shapes

    def detach(self) -> SaraMAGState:
        return SaraMAGState(
            prelude_states=[s.detach() for s in self.prelude_states],
            core_states=[
                [s.detach() if s is not None else None for s in depth_slot]
                for depth_slot in self.core_states
            ],
            coda_states=[s.detach() for s in self.coda_states],
        )

    def clone(self) -> SaraMAGState:
        return SaraMAGState(
            prelude_states=[s.clone() for s in self.prelude_states],
            core_states=[
                [s.clone() if s is not None else None for s in depth_slot]
                for depth_slot in self.core_states
            ],
            coda_states=[s.clone() for s in self.coda_states],
        )


@dataclass
class SaraMAGOutput:
    """Structured output returned by `SaraMAGModel.forward`."""

    logits: torch.Tensor
    critic_scores: torch.Tensor
    loss: torch.Tensor | None = None
    lm_loss: torch.Tensor | None = None
    ponder_loss: torch.Tensor | None = None
    critic_loss: torch.Tensor | None = None
    branch_consistency_loss: torch.Tensor | None = None
    past_state: SaraMAGState | None = None
    steps_taken: torch.Tensor | None = None
    expected_steps: torch.Tensor | None = None
    halting_probs: torch.Tensor | None = None


@dataclass
class LatentSearchStepOutput:
    """Structured output returned by `SaraMAGModel.latent_search_step`."""

    logits: torch.Tensor
    critic_logits: torch.Tensor
    critic_probs: torch.Tensor
    past_state: SaraMAGState
    steps_taken: torch.Tensor
    search_triggered: torch.Tensor
    branch_counts: torch.Tensor
    winning_branches: torch.Tensor


@dataclass
class SaraMAGGenerateOutput:
    """Structured output returned by `SaraMAGModel.generate`."""

    sequences: torch.Tensor
    steps_per_token: list[torch.Tensor]
    halting_steps: torch.Tensor
    mean_steps: float
    critic_scores: torch.Tensor
    search_triggered_mask: torch.Tensor
    branch_counts: torch.Tensor
    past_state: SaraMAGState


class SaraMAGModel(nn.Module):
    """Syclient MAG: Prelude -> Weight-Tied Recurrent Core -> Coda with Gated Delta-Rule."""

    def __init__(self, config: SaraMAGConfig) -> None:
        super().__init__()
        self.config = config

        # Token embeddings
        self.embed_tokens = nn.Embedding(config.vocab_size, config.d_model)

        # Pillar A: Prelude -> Weight-Tied Recurrent Core -> Coda
        self.prelude = nn.ModuleList(
            [SaraMAGBlock(config, is_core=False) for _ in range(config.n_prelude_layers)]
        )
        self.core = nn.ModuleList(
            [SaraMAGBlock(config, is_core=True) for _ in range(config.n_core_layers)]
        )
        self.coda = nn.ModuleList(
            [SaraMAGBlock(config, is_core=False) for _ in range(config.n_coda_layers)]
        )

        # Recurrent Core input injection & depth conditioning
        self.h0_adapter = nn.Linear(config.d_model, config.d_model, bias=config.bias)
        self.core_in_norm = nn.RMSNorm(config.d_model, eps=config.rms_norm_eps)
        init_scale = 1.0 / math.sqrt(float(config.max_recurrent_steps))
        self.core_residual_scale = nn.Parameter(
            torch.full((config.d_model,), init_scale, dtype=torch.float32)
        )
        if config.use_step_embedding or config.use_adaln_zero:
            self.step_embed: nn.Embedding | None = nn.Embedding(
                config.max_recurrent_steps, config.d_model
            )
        else:
            self.step_embed = None

        # Adaptive Halting Gate
        self.halt_gate = AdaptiveHaltingGate(config)

        # Final norm + LM Head
        self.final_norm = nn.RMSNorm(config.d_model, eps=config.rms_norm_eps)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        if config.tie_word_embeddings:
            self.lm_head.weight = self.embed_tokens.weight

        # Pillar C: Internal Critic / Consistency Head + Stage 3 Latent Branch Proposer
        self.critic_head = InternalCriticHead(config)
        self.branch_proposer = LatentBranchProposer(config)

        self._init_weights()

    def _init_weights(self) -> None:
        """Initialize weights cleanly while preserving gate/scale bias initializations."""
        std = self.config.initializer_range
        residual_std = std / math.sqrt(max(1, 2 * self.config.total_unique_layers))

        for name, module in self.named_modules():
            if isinstance(module, nn.Linear):
                if name.endswith(("o_proj", "down_proj", "down_proj.base")):
                    nn.init.normal_(module.weight, mean=0.0, std=residual_std)
                else:
                    nn.init.normal_(module.weight, mean=0.0, std=std)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=std)
            elif isinstance(module, nn.Conv1d):
                nn.init.normal_(module.weight, mean=0.0, std=std)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

        # Restore specialized gate biases, AdaLN-Zero, and StepLoRA zero-inits
        for block in (*self.prelude, *self.core, *self.coda):
            block.delta_rule._reset_gate_biases()
            if block.episodic_memory is not None:
                block.episodic_memory._reset_gate_biases()
            if block.adaln_mod is not None:
                block.adaln_mod.reset_zero_init()
        for module in self.modules():
            if isinstance(module, StepLoRALinear):
                module.reset_lora_parameters()
        self.branch_proposer.reset_branch_parameters()
        nn.init.constant_(self.halt_gate.proj.bias, self.config.halt_bias_init)

        # Re-tie word embeddings if requested
        if self.config.tie_word_embeddings:
            self.lm_head.weight = self.embed_tokens.weight

    def count_unique_parameters(self, trainable_only: bool = False) -> int:
        """Return exact unique parameter count (deduplicating tied weights, meta-safe)."""
        seen: set[tuple[str, int]] = set()
        total = 0
        for p in self.parameters():
            if trainable_only and not p.requires_grad:
                continue
            key = ("meta", id(p)) if p.is_meta else (str(p.device), p.data_ptr())
            if key not in seen:
                seen.add(key)
                total += p.numel()
        return total

    def get_step_embedding(
        self,
        r_idx: int,
        total_steps: int | None = None,
    ) -> torch.Tensor | None:
        """Retrieve learned step embedding for `r_idx`, smoothly interpolating if `R > R_max`."""
        if self.step_embed is None:
            return None
        r_max = self.config.max_recurrent_steps
        if r_idx < r_max:
            return self.step_embed.weight[r_idx]
        if r_max == 1 or total_steps is None or total_steps <= 1:
            return self.step_embed.weight[-1]
        pos = min(
            float(r_max - 1),
            float(r_idx) * float(r_max - 1) / float(total_steps - 1),
        )
        lo = int(math.floor(pos))
        hi = min(r_max - 1, lo + 1)
        w = pos - lo
        if lo == hi or w == 0.0:
            return self.step_embed.weight[lo]
        return (1.0 - w) * self.step_embed.weight[lo] + w * self.step_embed.weight[hi]

    def _run_core_pass(
        self,
        x: torch.Tensor,
        step_states: list[BlockState | None] | None,
        use_chunkwise: bool | None,
        use_checkpoint: bool,
        step_cond: torch.Tensor | None = None,
        step_idx: int | None = None,
        total_steps: int | None = None,
    ) -> tuple[torch.Tensor, list[BlockState]]:
        """Execute one full pass through the `n_core_layers` unique core blocks."""
        h = x
        new_states: list[BlockState] = []

        if use_checkpoint and step_states is None:
            if step_cond is not None:
                def _ckpt_fn_cond(inp: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
                    cur = inp
                    for block in self.core:
                        cur, _ = block(
                            cur,
                            past_state=None,
                            use_chunkwise=use_chunkwise,
                            step_cond=cond,
                            step_idx=step_idx,
                            total_steps=total_steps,
                        )
                    return cur

                h = grad_checkpoint(_ckpt_fn_cond, h, step_cond, use_reentrant=False)
            else:
                def _ckpt_fn(inp: torch.Tensor) -> torch.Tensor:
                    cur = inp
                    for block in self.core:
                        cur, _ = block(
                            cur,
                            past_state=None,
                            use_chunkwise=use_chunkwise,
                            step_cond=None,
                            step_idx=step_idx,
                            total_steps=total_steps,
                        )
                    return cur

                h = grad_checkpoint(_ckpt_fn, h, use_reentrant=False)
            return h, new_states

        for l_idx, block in enumerate(self.core):
            st = step_states[l_idx] if step_states is not None else None
            h, new_st = block(
                h,
                past_state=st,
                use_chunkwise=use_chunkwise,
                step_cond=step_cond,
                step_idx=step_idx,
                total_steps=total_steps,
            )
            new_states.append(new_st)
        return h, new_states

    def _geometric_prior(self, num_steps: int, device: torch.device) -> torch.Tensor:
        """Truncated geometric prior distribution over steps `1 .. num_steps`."""
        p = float(self.config.ponder_prior_p)
        idx = torch.arange(num_steps, device=device, dtype=torch.float32)
        prior = ((1.0 - p) ** idx) * p
        prior = prior / prior.sum().clamp_min(1e-8)
        return prior  # (num_steps,)

    def compute_loss(
        self,
        logits: torch.Tensor,
        labels: torch.Tensor,
        ponder_loss: torch.Tensor | None = None,
        critic_scores: torch.Tensor | None = None,
        hidden_states: torch.Tensor | None = None,
        ponder_loss_weight: float | None = None,
        critic_loss_weight: float | None = None,
        branch_consistency_loss_weight: float | None = None,
        ignore_index: int = -100,
    ) -> dict[str, torch.Tensor]:
        """Compute combined LM + Ponder + Internal Critic + optional Branch Consistency loss.

        Follows standard causal LM shifting (`logits[:, :-1]` predicts `labels[:, 1:]`)
        for full compatibility with `sara.data.dataset.PackedDataset` and `uint16` shards.
        """
        shift_logits = logits[:, :-1, :].contiguous().float()
        shift_labels = labels[:, 1:].contiguous().long()

        lm_loss = F.cross_entropy(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1),
            ignore_index=ignore_index,
        )

        p_weight = (
            self.config.ponder_loss_weight
            if ponder_loss_weight is None
            else float(ponder_loss_weight)
        )
        c_weight = (
            self.config.critic_loss_weight
            if critic_loss_weight is None
            else float(critic_loss_weight)
        )
        b_weight = (
            self.config.branch_consistency_loss_weight
            if branch_consistency_loss_weight is None
            else float(branch_consistency_loss_weight)
        )

        total_loss = lm_loss
        out: dict[str, torch.Tensor] = {"lm_loss": lm_loss}

        if ponder_loss is not None:
            out["ponder_loss"] = ponder_loss
            if p_weight > 0.0:
                total_loss = total_loss + p_weight * ponder_loss

        if critic_scores is not None and c_weight > 0.0:
            valid_mask = shift_labels != ignore_index
            if torch.any(valid_mask):
                shift_critic = critic_scores[:, :-1, 0].contiguous().float()
                with torch.no_grad():
                    detached_logits = shift_logits.detach()
                    preds = detached_logits.argmax(dim=-1)
                    is_correct = (preds == shift_labels).float()
                    probs = F.softmax(detached_logits, dim=-1)
                    entropy = -(probs * probs.clamp_min(1e-8).log()).sum(dim=-1)
                    max_ent = max(math.log(float(detached_logits.size(-1))), 1e-6)
                    low_ent_conf = (1.0 - entropy / max_ent).clamp(0.0, 1.0)
                    y_target = 0.7 * is_correct + 0.3 * low_ent_conf
                critic_loss = F.binary_cross_entropy_with_logits(
                    shift_critic[valid_mask], y_target[valid_mask]
                )
            else:
                critic_loss = shift_logits.new_zeros(())
            out["critic_loss"] = critic_loss
            total_loss = total_loss + c_weight * critic_loss

        if hidden_states is not None and b_weight > 0.0 and self.config.latent_search_branches > 1:
            # Multi-branch latent consistency & diversity loss on detached hidden states
            branches = self.branch_proposer(
                hidden_states.detach(),
                num_branches=self.config.latent_search_branches,
                noise_std=0.0,
            )  # (B, K, T, D)
            anchor = branches[:, :1]  # (B, 1, T, D)
            deltas = branches[:, 1:] - anchor  # (B, K-1, T, D)
            # Encourage bounded perturbations and low pairwise cosine overlap between branches
            if deltas.size(1) > 1:
                flat = F.normalize(deltas.float().reshape(-1, deltas.size(1), deltas.size(-1)), p=2, dim=-1, eps=1e-6)
                gram = torch.matmul(flat, flat.transpose(-1, -2))  # (N, K-1, K-1)
                eye = torch.eye(deltas.size(1), device=gram.device, dtype=gram.dtype).unsqueeze(0)
                ortho_loss = ((gram - eye) ** 2).mean()
            else:
                ortho_loss = shift_logits.new_zeros(())
            norm_reg = (deltas.float().pow(2).mean())
            branch_loss = ortho_loss + 0.1 * norm_reg
            out["branch_consistency_loss"] = branch_loss
            total_loss = total_loss + b_weight * branch_loss

        out["loss"] = total_loss
        return out

    def forward(
        self,
        input_ids: torch.Tensor,
        labels: torch.Tensor | None = None,
        past_state: SaraMAGState | None = None,
        use_cache: bool = False,
        recurrent_steps: int | None = None,
        bptt_depth_steps: int | None = None,
        adaptive_halting: bool | None = None,
        use_chunkwise: bool | None = None,
        ponder_loss_weight: float | None = None,
        critic_loss_weight: float | None = None,
    ) -> SaraMAGOutput:
        """Run `SaraMAGModel` forward pass.

        Args:
            input_ids: Token indices of shape `(B, T)`.
            labels: Optional target token indices `(B, T)` (`-100` ignored).
            past_state: Optional `SaraMAGState` for O(1) incremental decoding.
            use_cache: Whether to return the updated `SaraMAGState` in `past_state`.
            recurrent_steps: Override number of latent core steps `R`.
            bptt_depth_steps: Override truncated BPTT depth window `k` during training.
            adaptive_halting: If `True` in eval mode, performs dynamic early exit when
                cumulative halting mass crosses `1 - halt_epsilon`. Defaults to
                `not self.training`.
            use_chunkwise: Override chunkwise vs recurrent delta-rule execution.
            ponder_loss_weight: Optional override for ponder loss weight.
            critic_loss_weight: Optional override for critic loss weight.
        """
        B, T = input_ids.shape
        device = input_ids.device

        # 1. Token embeddings -> Prelude
        h = self.embed_tokens(input_ids)
        new_prelude_states: list[BlockState] = []
        for i, block in enumerate(self.prelude):
            st = past_state.prelude_states[i] if past_state is not None else None
            h, new_st = block(h, past_state=st, use_chunkwise=use_chunkwise)
            if use_cache:
                new_prelude_states.append(new_st)
        h0 = h

        # 2. Weight-Tied Recurrent Core
        do_early_exit = (not self.training) if adaptive_halting is None else (
            adaptive_halting and not self.training
        )
        if recurrent_steps is None:
            R = (
                self.config.max_recurrent_steps
                if do_early_exit
                else self.config.default_recurrent_steps
            )
        else:
            R = int(recurrent_steps)

        if R < 1:
            raise ValueError(f"recurrent_steps must be >= 1, got {R}")

        k_bptt = (
            self.config.bptt_depth_steps
            if bptt_depth_steps is None
            else int(bptt_depth_steps)
        )
        if k_bptt < 1:
            raise ValueError(f"bptt_depth_steps must be >= 1, got {k_bptt}")

        # Prepare core state container (supports runtime R > max_recurrent_steps)
        num_core_slots = max(self.config.max_recurrent_steps, R)
        new_core_states: list[list[BlockState | None]] = [
            [None for _ in range(self.config.n_core_layers)]
            for _ in range(num_core_slots)
        ]
        if past_state is not None:
            for r in range(min(len(past_state.core_states), num_core_slots)):
                new_core_states[r] = list(past_state.core_states[r])

        h0_inj = self.h0_adapter(h0)
        scale = self.core_residual_scale.to(dtype=h.dtype).view(1, 1, -1)

        ponder_loss: torch.Tensor | None = None
        steps_taken: torch.Tensor | None = None
        expected_steps: torch.Tensor | None = None
        halting_probs: torch.Tensor | None = None

        if do_early_exit:
            # Inference mode: true dynamic early exit
            eps = float(self.config.halt_epsilon)
            rem = torch.ones((B, T, 1), device=device, dtype=torch.float32)
            cum_halt = torch.zeros((B, T, 1), device=device, dtype=torch.float32)
            still_running = torch.ones((B, T, 1), device=device, dtype=torch.bool)
            steps_taken = torch.zeros((B, T), device=device, dtype=torch.long)
            h_acc = torch.zeros((B, T, self.config.d_model), device=device, dtype=torch.float32)
            probs_list: list[torch.Tensor] = []

            for r_idx in range(R):
                prev_slot = (
                    past_state.core_states[r_idx]
                    if (past_state is not None and r_idx < len(past_state.core_states))
                    else None
                )
                has_prev = prev_slot is not None and all(s is not None for s in prev_slot)

                step_emb = self.get_step_embedding(r_idx, total_steps=R)
                core_in = h + h0_inj
                if self.config.use_step_embedding and step_emb is not None:
                    core_in = core_in + step_emb.to(dtype=h.dtype).view(1, 1, -1)
                core_in = self.core_in_norm(core_in)

                delta_h, step_out_states = self._run_core_pass(
                    core_in,
                    step_states=prev_slot if has_prev else None,
                    use_chunkwise=use_chunkwise,
                    use_checkpoint=False,
                    step_cond=step_emb,
                    step_idx=r_idx,
                    total_steps=R,
                )
                h_next = h + scale * delta_h

                if use_cache:
                    if T == 1 and has_prev and prev_slot is not None:
                        batch_active = still_running[:, 0, 0]
                        new_core_states[r_idx] = [
                            new_s.select_active(batch_active, old_s)
                            for new_s, old_s in zip(step_out_states, prev_slot)
                            if old_s is not None
                        ]
                    else:
                        new_core_states[r_idx] = step_out_states

                h = torch.where(still_running, h_next, h)
                lam = self.halt_gate(h)  # (B, T, 1) float32
                is_last = r_idx == (R - 1)

                p_cand = rem * lam
                will_halt = (cum_halt + p_cand >= (1.0 - eps)) | is_last
                p_r = torch.where(will_halt, rem, p_cand)
                p_r = torch.where(still_running, p_r, torch.zeros_like(p_r))

                h_acc = h_acc + p_r * h.float()
                cum_halt = cum_halt + p_r
                rem = (rem - p_r).clamp_min(0.0)
                steps_taken = steps_taken + still_running.squeeze(-1).long()
                probs_list.append(p_r.squeeze(-1))
                still_running = still_running & (~will_halt)

                if not torch.any(still_running):
                    break

            h = h_acc.to(dtype=h.dtype)
            halting_probs = torch.stack(probs_list, dim=-1)  # (B, T, R_executed)
            step_idx = torch.arange(
                1, halting_probs.shape[-1] + 1, device=device, dtype=torch.float32
            )
            expected_steps = (halting_probs * step_idx).sum(dim=-1)
        else:
            # Training / fixed-depth differentiable PonderNet path with truncated BPTT
            grad_enabled = torch.is_grad_enabled()
            no_grad_steps = max(0, R - k_bptt) if (self.training and grad_enabled) else 0
            use_ckpt = (
                self.training
                and self.config.gradient_checkpointing
                and grad_enabled
                and (not use_cache)
                and (past_state is None)
            )

            rem = torch.ones((B, T, 1), device=device, dtype=torch.float32)
            h_acc = torch.zeros((B, T, self.config.d_model), device=device, dtype=torch.float32)
            probs_list = []

            for r_idx in range(R):
                in_no_grad = r_idx < no_grad_steps
                if r_idx == no_grad_steps and no_grad_steps > 0:
                    h = h.detach()
                    rem = rem.detach()
                    h_acc = h_acc.detach()

                prev_slot = (
                    past_state.core_states[r_idx]
                    if (past_state is not None and r_idx < len(past_state.core_states))
                    else None
                )
                has_prev = prev_slot is not None and all(s is not None for s in prev_slot)

                with torch.set_grad_enabled(grad_enabled and not in_no_grad):
                    h0_step = h0_inj.detach() if in_no_grad else h0_inj
                    step_emb = self.get_step_embedding(r_idx, total_steps=R)
                    core_in = h + h0_step
                    if self.config.use_step_embedding and step_emb is not None:
                        core_in = core_in + step_emb.to(dtype=h.dtype).view(1, 1, -1)
                    core_in = self.core_in_norm(core_in)

                    delta_h, step_out_states = self._run_core_pass(
                        core_in,
                        step_states=prev_slot if has_prev else None,
                        use_chunkwise=use_chunkwise,
                        use_checkpoint=(use_ckpt and not in_no_grad),
                        step_cond=step_emb,
                        step_idx=r_idx,
                        total_steps=R,
                    )
                    h = h + scale * delta_h
                    if use_cache:
                        new_core_states[r_idx] = step_out_states

                    if r_idx == R - 1:
                        p_r = rem
                    else:
                        lam = self.halt_gate(h)  # (B, T, 1) float32
                        p_r = rem * lam
                        rem = rem * (1.0 - lam)

                    h_acc = h_acc + p_r * h.float()
                    probs_list.append(p_r.squeeze(-1))

            h = h_acc.to(dtype=h.dtype)
            halting_probs = torch.stack(probs_list, dim=-1)  # (B, T, R)
            step_idx = torch.arange(1, R + 1, device=device, dtype=torch.float32)
            expected_steps = (halting_probs * step_idx).sum(dim=-1)
            steps_taken = torch.full((B, T), R, device=device, dtype=torch.long)

            # KL divergence KL(p || geometric_prior)
            prior = self._geometric_prior(R, device=device).view(1, 1, R)
            eps_kl = 1e-8
            kl = (
                halting_probs * (torch.log(halting_probs.clamp_min(eps_kl)) - torch.log(prior))
            ).sum(dim=-1)
            ponder_loss = kl.mean()

        # 3. Coda
        new_coda_states: list[BlockState] = []
        for i, block in enumerate(self.coda):
            st = past_state.coda_states[i] if past_state is not None else None
            h, new_st = block(h, past_state=st, use_chunkwise=use_chunkwise)
            if use_cache:
                new_coda_states.append(new_st)

        # 4. Internal Critic Head & LM Head
        critic_scores = self.critic_head(h)  # (B, T, 1)
        h_final = self.final_norm(h)
        logits = self.lm_head(h_final)  # (B, T, vocab_size)

        out_state = (
            SaraMAGState(
                prelude_states=new_prelude_states,
                core_states=new_core_states,
                coda_states=new_coda_states,
            )
            if use_cache
            else None
        )

        loss = None
        lm_loss = None
        critic_loss = None
        branch_consistency_loss = None
        if labels is not None:
            loss_dict = self.compute_loss(
                logits=logits,
                labels=labels,
                ponder_loss=ponder_loss,
                critic_scores=critic_scores,
                hidden_states=h,
                ponder_loss_weight=ponder_loss_weight,
                critic_loss_weight=critic_loss_weight,
            )
            loss = loss_dict["loss"]
            lm_loss = loss_dict["lm_loss"]
            critic_loss = loss_dict.get("critic_loss")
            branch_consistency_loss = loss_dict.get("branch_consistency_loss")

        return SaraMAGOutput(
            logits=logits,
            critic_scores=critic_scores,
            loss=loss,
            lm_loss=lm_loss,
            ponder_loss=ponder_loss,
            critic_loss=critic_loss,
            branch_consistency_loss=branch_consistency_loss,
            past_state=out_state,
            steps_taken=steps_taken,
            expected_steps=expected_steps,
            halting_probs=halting_probs,
        )

    @torch.no_grad()
    def latent_search_step(
        self,
        input_ids: torch.Tensor,
        past_state: SaraMAGState | None = None,
        recurrent_steps: int | None = None,
        adaptive_halting: bool = True,
        critic_search_threshold: float | None = None,
        num_branches: int | None = None,
        search_steps: int | None = None,
        noise_std: float | None = None,
        use_chunkwise: bool | None = None,
    ) -> LatentSearchStepOutput:
        """System-2 single-token decoding step with Critic-Guided Latent Search.

        1. Runs Prelude and the base Recurrent Core pass (with adaptive halting).
        2. Evaluates `c = sigmoid(InternalCriticHead(h_core))`.
        3. Whenever `c < critic_search_threshold` and `num_branches > 1`:
           - Clones active L1 + L2 `SaraMAGState` across `K` candidate branches
             without mutating the parent state.
           - Rolls all `K` branches forward `R_search` core steps (with StepLoRA,
             AdaLN-Zero, L1, and L2 active).
           - Scores all `K` resulting latent states with `InternalCriticHead`.
           - Commits only the winning branch `k* = argmax_k c` hidden state and
             memory state before running Coda + LM Head.
        """
        B, T = input_ids.shape
        if T != 1:
            raise ValueError(
                f"latent_search_step expects single-token input_ids (B, 1), got shape {tuple(input_ids.shape)}"
            )
        device = input_ids.device

        threshold = (
            self.config.critic_search_threshold
            if critic_search_threshold is None
            else float(critic_search_threshold)
        )
        K = (
            self.config.latent_search_branches
            if num_branches is None
            else int(num_branches)
        )
        R_search = (
            self.config.latent_search_steps
            if search_steps is None
            else int(search_steps)
        )
        noise = (
            self.config.latent_search_noise_std
            if noise_std is None
            else float(noise_std)
        )

        # 1. Prelude
        h = self.embed_tokens(input_ids)
        new_prelude_states: list[BlockState] = []
        for i, block in enumerate(self.prelude):
            st = past_state.prelude_states[i] if past_state is not None else None
            h, new_st = block(h, past_state=st, use_chunkwise=False)
            new_prelude_states.append(new_st)
        h0 = h
        h0_inj = self.h0_adapter(h0)
        scale = self.core_residual_scale.to(dtype=h.dtype).view(1, 1, -1)

        # 2. Base Recurrent Core pass
        R = (
            (self.config.max_recurrent_steps if adaptive_halting else self.config.default_recurrent_steps)
            if recurrent_steps is None
            else int(recurrent_steps)
        )
        total_slots = max(self.config.max_recurrent_steps, R + max(0, R_search))
        new_core_states: list[list[BlockState | None]] = [
            [None for _ in range(self.config.n_core_layers)]
            for _ in range(total_slots)
        ]
        if past_state is not None:
            for r in range(min(len(past_state.core_states), total_slots)):
                new_core_states[r] = list(past_state.core_states[r])

        eps = float(self.config.halt_epsilon)
        rem = torch.ones((B, 1, 1), device=device, dtype=torch.float32)
        cum_halt = torch.zeros((B, 1, 1), device=device, dtype=torch.float32)
        still_running = torch.ones((B, 1, 1), device=device, dtype=torch.bool)
        steps_taken = torch.zeros((B, 1), device=device, dtype=torch.long)
        h_acc = torch.zeros((B, 1, self.config.d_model), device=device, dtype=torch.float32)

        r_executed = 0
        for r_idx in range(R):
            r_executed = r_idx + 1
            prev_slot = (
                past_state.core_states[r_idx]
                if (past_state is not None and r_idx < len(past_state.core_states))
                else None
            )
            has_prev = prev_slot is not None and all(s is not None for s in prev_slot)

            step_emb = self.get_step_embedding(r_idx, total_steps=R)
            core_in = h + h0_inj
            if self.config.use_step_embedding and step_emb is not None:
                core_in = core_in + step_emb.to(dtype=h.dtype).view(1, 1, -1)
            core_in = self.core_in_norm(core_in)

            delta_h, step_out_states = self._run_core_pass(
                core_in,
                step_states=prev_slot if has_prev else None,
                use_chunkwise=False,
                use_checkpoint=False,
                step_cond=step_emb,
                step_idx=r_idx,
                total_steps=R,
            )
            h_next = h + scale * delta_h

            if has_prev and prev_slot is not None:
                batch_active = still_running[:, 0, 0]
                new_core_states[r_idx] = [
                    new_s.select_active(batch_active, old_s)
                    for new_s, old_s in zip(step_out_states, prev_slot)
                    if old_s is not None
                ]
            else:
                new_core_states[r_idx] = step_out_states

            h = torch.where(still_running, h_next, h)
            if adaptive_halting:
                lam = self.halt_gate(h)
                is_last = r_idx == (R - 1)
                p_cand = rem * lam
                will_halt = (cum_halt + p_cand >= (1.0 - eps)) | is_last
                p_r = torch.where(will_halt, rem, p_cand)
                p_r = torch.where(still_running, p_r, torch.zeros_like(p_r))
                h_acc = h_acc + p_r * h.float()
                cum_halt = cum_halt + p_r
                rem = (rem - p_r).clamp_min(0.0)
                steps_taken = steps_taken + still_running.squeeze(-1).long()
                still_running = still_running & (~will_halt)
                if not torch.any(still_running):
                    break
            else:
                if r_idx == R - 1:
                    p_r = rem
                else:
                    lam = self.halt_gate(h)
                    p_r = rem * lam
                    rem = rem * (1.0 - lam)
                h_acc = h_acc + p_r * h.float()
                steps_taken = torch.full((B, 1), R, device=device, dtype=torch.long)

        h_core = h_acc.to(dtype=h.dtype)

        # 3. Critic evaluation & System-2 Multi-Branch Latent Search
        c_init_logits = self.critic_head(h_core)  # (B, 1, 1)
        c_init_prob = torch.sigmoid(c_init_logits.float()).view(B)
        trigger_mask = c_init_prob < threshold  # (B,) bool

        branch_counts = torch.ones((B,), device=device, dtype=torch.long)
        winning_branches = torch.full((B,), -1, device=device, dtype=torch.long)

        if K > 1 and R_search > 0 and torch.any(trigger_mask):
            # Fork hidden state into K candidate latent trajectories
            h_branches = self.branch_proposer(
                h_core, num_branches=K, noise_std=noise
            )  # (B, K, 1, D)
            h_bk = h_branches.reshape(B * K, 1, self.config.d_model)
            h0_inj_bk = h0_inj.repeat_interleave(K, dim=0)

            search_total = r_executed + R_search
            branch_step_states: dict[int, list[BlockState]] = {}

            for s in range(R_search):
                r_idx = r_executed + s
                prev_slot = (
                    new_core_states[r_idx]
                    if r_idx < len(new_core_states)
                    else None
                )
                has_prev = prev_slot is not None and all(st is not None for st in prev_slot)
                prev_slot_bk: list[BlockState | None] | None = (
                    [st.clone().repeat_interleave(K, dim=0) for st in prev_slot if st is not None]
                    if has_prev and prev_slot is not None
                    else None
                )

                step_emb = self.get_step_embedding(r_idx, total_steps=search_total)
                core_in_bk = h_bk + h0_inj_bk
                if self.config.use_step_embedding and step_emb is not None:
                    core_in_bk = core_in_bk + step_emb.to(dtype=h_bk.dtype).view(1, 1, -1)
                core_in_bk = self.core_in_norm(core_in_bk)

                delta_bk, out_states_bk = self._run_core_pass(
                    core_in_bk,
                    step_states=prev_slot_bk,
                    use_chunkwise=False,
                    use_checkpoint=False,
                    step_cond=step_emb,
                    step_idx=r_idx,
                    total_steps=search_total,
                )
                h_bk = h_bk + scale * delta_bk
                branch_step_states[r_idx] = out_states_bk

            # Score all K candidate trajectories via InternalCriticHead
            c_bk_probs = torch.sigmoid(self.critic_head(h_bk).float()).view(B, K)
            best_k = c_bk_probs.argmax(dim=-1)  # (B,)
            flat_idx = torch.arange(B, device=device) * K + best_k  # (B,)

            h_win = h_bk.index_select(0, flat_idx)  # (B, 1, D)
            h_core = torch.where(trigger_mask.view(B, 1, 1), h_win, h_core)

            # Commit only winning branch memory states for triggered batch items
            for r_idx, out_states_bk in branch_step_states.items():
                win_states = [st.index_select(flat_idx, dim=0) for st in out_states_bk]
                old_slot = new_core_states[r_idx]
                if all(s is not None for s in old_slot):
                    new_core_states[r_idx] = [
                        w_s.select_active(trigger_mask, o_s)
                        for w_s, o_s in zip(win_states, old_slot)
                        if o_s is not None
                    ]
                else:
                    new_core_states[r_idx] = win_states

            steps_taken = steps_taken + trigger_mask.long().unsqueeze(1) * R_search
            branch_counts = torch.where(
                trigger_mask,
                torch.full((B,), K, device=device, dtype=torch.long),
                branch_counts,
            )
            winning_branches = torch.where(trigger_mask, best_k, winning_branches)

        # 4. Coda -> Critic & LM Head
        new_coda_states: list[BlockState] = []
        h_out = h_core
        for i, block in enumerate(self.coda):
            st = past_state.coda_states[i] if past_state is not None else None
            h_out, new_st = block(h_out, past_state=st, use_chunkwise=False)
            new_coda_states.append(new_st)

        critic_logits = self.critic_head(h_out)
        critic_probs = torch.sigmoid(critic_logits.float()).squeeze(-1)  # (B, 1)
        logits = self.lm_head(self.final_norm(h_out))

        committed_state = SaraMAGState(
            prelude_states=new_prelude_states,
            core_states=new_core_states,
            coda_states=new_coda_states,
        )

        return LatentSearchStepOutput(
            logits=logits,
            critic_logits=critic_logits,
            critic_probs=critic_probs,
            past_state=committed_state,
            steps_taken=steps_taken,
            search_triggered=trigger_mask,
            branch_counts=branch_counts,
            winning_branches=winning_branches,
        )

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 16,
        temperature: float = 1.0,
        top_k: int | None = None,
        do_sample: bool = False,
        adaptive_halting: bool = True,
        recurrent_steps: int | None = None,
        eos_token_id: int | None = None,
        enable_latent_search: bool = True,
        critic_search_threshold: float | None = None,
        latent_search_branches: int | None = None,
        latent_search_steps: int | None = None,
        latent_search_noise_std: float | None = None,
    ) -> SaraMAGGenerateOutput:
        """Autoregressive generation with O(1) Dual-Layer state, adaptive halting,
        and System-2 Critic-Guided Latent Search.
        """
        was_training = self.training
        self.eval()
        try:
            # Prefill prompt
            out = self.forward(
                input_ids=input_ids,
                past_state=None,
                use_cache=True,
                adaptive_halting=adaptive_halting,
                recurrent_steps=recurrent_steps,
            )
            past_state = out.past_state
            assert past_state is not None

            B = input_ids.size(0)
            device = input_ids.device
            generated = input_ids
            steps_per_token: list[torch.Tensor] = []
            if out.steps_taken is not None:
                steps_per_token.append(out.steps_taken)

            critic_history: list[torch.Tensor] = [
                torch.sigmoid(out.critic_scores[:, -1:, 0].float())
            ]
            search_triggered_list: list[torch.Tensor] = []
            branch_counts_list: list[torch.Tensor] = []

            next_logits = out.logits[:, -1, :]
            for _ in range(max_new_tokens):
                if do_sample:
                    scaled = next_logits.float() / max(temperature, 1e-6)
                    if top_k is not None and top_k > 0:
                        k_val = min(top_k, scaled.size(-1))
                        top_vals, _ = torch.topk(scaled, k_val, dim=-1)
                        scaled = scaled.masked_fill(scaled < top_vals[:, -1:], float("-inf"))
                    probs = F.softmax(scaled, dim=-1)
                    next_token = torch.multinomial(probs, num_samples=1)
                else:
                    next_token = next_logits.argmax(dim=-1, keepdim=True)

                generated = torch.cat([generated, next_token], dim=1)

                if eos_token_id is not None and torch.all(next_token == eos_token_id):
                    break

                if enable_latent_search:
                    search_out = self.latent_search_step(
                        input_ids=next_token,
                        past_state=past_state,
                        recurrent_steps=recurrent_steps,
                        adaptive_halting=adaptive_halting,
                        critic_search_threshold=critic_search_threshold,
                        num_branches=latent_search_branches,
                        search_steps=latent_search_steps,
                        noise_std=latent_search_noise_std,
                    )
                    past_state = search_out.past_state
                    next_logits = search_out.logits[:, -1, :]
                    steps_per_token.append(search_out.steps_taken)
                    critic_history.append(search_out.critic_probs)
                    search_triggered_list.append(search_out.search_triggered.unsqueeze(1))
                    branch_counts_list.append(search_out.branch_counts.unsqueeze(1))
                else:
                    step_out = self.forward(
                        input_ids=next_token,
                        past_state=past_state,
                        use_cache=True,
                        adaptive_halting=adaptive_halting,
                        recurrent_steps=recurrent_steps,
                    )
                    past_state = step_out.past_state
                    assert past_state is not None
                    next_logits = step_out.logits[:, -1, :]
                    if step_out.steps_taken is not None:
                        steps_per_token.append(step_out.steps_taken)
                    critic_history.append(
                        torch.sigmoid(step_out.critic_scores[:, -1:, 0].float())
                    )
                    search_triggered_list.append(
                        torch.zeros((B, 1), device=device, dtype=torch.bool)
                    )
                    branch_counts_list.append(
                        torch.ones((B, 1), device=device, dtype=torch.long)
                    )

            halting_steps = (
                torch.cat(steps_per_token, dim=1)
                if steps_per_token
                else torch.zeros((B, 0), device=device, dtype=torch.long)
            )
            critic_scores = torch.cat(critic_history, dim=1)
            search_triggered_mask = (
                torch.cat(search_triggered_list, dim=1)
                if search_triggered_list
                else torch.zeros((B, 0), device=device, dtype=torch.bool)
            )
            branch_counts = (
                torch.cat(branch_counts_list, dim=1)
                if branch_counts_list
                else torch.ones((B, 0), device=device, dtype=torch.long)
            )

            return SaraMAGGenerateOutput(
                sequences=generated,
                steps_per_token=steps_per_token,
                halting_steps=halting_steps,
                mean_steps=float(halting_steps.float().mean().item())
                if halting_steps.numel() > 0
                else 0.0,
                critic_scores=critic_scores,
                search_triggered_mask=search_triggered_mask,
                branch_counts=branch_counts,
                past_state=past_state,
            )
        finally:
            if was_training:
                self.train()
