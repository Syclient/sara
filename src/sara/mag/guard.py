"""Layer 2: Inference Security Firewall & Anti-Extraction Guard (`sara/mag/guard.py`).

Protects `SaraMAGModel` when exposed to external demos, partners, or API servers:
  1. Strict Compute-DoS Caps (batch size, prompt length, new tokens, recurrent depth,
     System-2 latent search branches & search steps) enforced before GPU allocation.
  2. Input Sanitization (tensor rank, integer dtype, token ID range `[0, vocab_size)`).
  3. Anti-Model-Extraction Output Stripping (`public_mode=True` removes raw logits,
     hidden states, L1/L2 `past_state`, exact `critic_scores`, and internal telemetry).
  4. Constant-Time Bearer Token Auth (`hmac.compare_digest` vs `SARA_API_TOKEN`)
     and Thread-Safe Sliding-Window Rate Limiter per client identity.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import hmac
import os
import threading
import time

import torch

from sara.mag.model import SaraMAGGenerateOutput, SaraMAGModel, SaraMAGOutput


class SecurityPolicyViolation(Exception):
    """Raised when an inference request violates `SaraSecurityPolicy`."""


class AuthenticationError(SecurityPolicyViolation):
    """Raised when bearer token authentication fails."""


class RateLimitExceeded(SecurityPolicyViolation):
    """Raised when a client exceeds the sliding-window rate limit."""


@dataclass
class SaraSecurityPolicy:
    """Hard security limits and anti-extraction policy for `SaraInferenceGuard`."""

    max_batch_size: int = 8
    max_prompt_length: int = 2048
    max_new_tokens: int = 512
    max_recurrent_steps: int = 8
    max_latent_search_branches: int = 4
    max_latent_search_steps: int = 2
    public_mode: bool = True
    require_auth: bool = False
    rate_limit_requests: int = 60
    rate_limit_window_seconds: float = 60.0
    env_token_name: str = "SARA_API_TOKEN"

    def __post_init__(self) -> None:
        if self.max_batch_size < 1:
            raise ValueError("max_batch_size must be >= 1")
        if self.max_prompt_length < 1:
            raise ValueError("max_prompt_length must be >= 1")
        if self.max_new_tokens < 1:
            raise ValueError("max_new_tokens must be >= 1")
        if self.max_recurrent_steps < 1:
            raise ValueError("max_recurrent_steps must be >= 1")
        if self.max_latent_search_branches < 1:
            raise ValueError("max_latent_search_branches must be >= 1")
        if self.max_latent_search_steps < 0:
            raise ValueError("max_latent_search_steps must be >= 0")
        if self.rate_limit_requests < 1:
            raise ValueError("rate_limit_requests must be >= 1")
        if self.rate_limit_window_seconds <= 0.0:
            raise ValueError("rate_limit_window_seconds must be > 0")


@dataclass
class PublicGenerateResponse:
    """Sanitized external response returned when `public_mode=True`.

    Strictly omits raw logits, hidden states, L1/L2 `past_state` tensors,
    exact `critic_scores`, halting step telemetry, and branch statistics to
    prevent model extraction and distillation attacks.
    """

    sequences: torch.Tensor
    tokens_generated: int
    status: str = "ok"


class SlidingWindowRateLimiter:
    """Thread-safe per-client sliding-window rate limiter."""

    def __init__(self, max_requests: int, window_seconds: float) -> None:
        self.max_requests = int(max_requests)
        self.window_seconds = float(window_seconds)
        self._lock = threading.Lock()
        self._events: dict[str, deque[float]] = {}

    def check_and_record(self, client_id: str) -> None:
        now = time.monotonic()
        cutoff = now - self.window_seconds
        with self._lock:
            q = self._events.get(client_id)
            if q is None:
                q = deque()
                self._events[client_id] = q
            while q and q[0] <= cutoff:
                q.popleft()
            if len(q) >= self.max_requests:
                raise RateLimitExceeded(
                    f"Rate limit exceeded for client '{client_id}': "
                    f"max {self.max_requests} requests per {self.window_seconds:.1f}s."
                )
            q.append(now)

    def reset(self, client_id: str | None = None) -> None:
        with self._lock:
            if client_id is None:
                self._events.clear()
            else:
                self._events.pop(client_id, None)


class SaraInferenceGuard:
    """Production security firewall wrapping `SaraMAGModel`."""

    _ALLOWED_TOKEN_DTYPES = (torch.int64, torch.int32, torch.int16, torch.uint8)

    def __init__(
        self,
        model: SaraMAGModel,
        policy: SaraSecurityPolicy | None = None,
        api_token: str | None = None,
    ) -> None:
        self.model = model
        self.policy = policy or SaraSecurityPolicy()
        self._explicit_api_token = api_token
        self.rate_limiter = SlidingWindowRateLimiter(
            max_requests=self.policy.rate_limit_requests,
            window_seconds=self.policy.rate_limit_window_seconds,
        )

    def _resolve_expected_token(self) -> str:
        token = self._explicit_api_token
        if token is None:
            token = os.environ.get(self.policy.env_token_name)
        if not token:
            raise AuthenticationError(
                f"Authentication required but '{self.policy.env_token_name}' is not configured."
            )
        return token

    def verify_auth(self, bearer_token: str | None) -> None:
        """Constant-time bearer token verification via `hmac.compare_digest`."""
        if not self.policy.require_auth:
            return
        if not bearer_token or not isinstance(bearer_token, str):
            raise AuthenticationError("Missing bearer token.")
        presented = bearer_token.strip()
        if presented.lower().startswith("bearer "):
            presented = presented[7:].strip()
        expected = self._resolve_expected_token()
        if not hmac.compare_digest(presented.encode("utf-8"), expected.encode("utf-8")):
            raise AuthenticationError("Invalid bearer token.")

    def sanitize_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Validate shape, dtype, finiteness, and `[0, vocab_size)` bounds before GPU work."""
        if not isinstance(input_ids, torch.Tensor):
            raise SecurityPolicyViolation(
                f"input_ids must be a torch.Tensor, got {type(input_ids).__name__}."
            )
        if input_ids.ndim != 2:
            raise SecurityPolicyViolation(
                f"input_ids must be 2D (batch_size, seq_len), got shape {tuple(input_ids.shape)}."
            )
        if input_ids.is_floating_point() or input_ids.is_complex():
            raise SecurityPolicyViolation(
                f"input_ids must be an integer tensor, got dtype {input_ids.dtype}."
            )
        if input_ids.dtype not in self._ALLOWED_TOKEN_DTYPES:
            raise SecurityPolicyViolation(
                f"Unsupported input_ids dtype {input_ids.dtype}; expected integer token IDs."
            )

        batch_size, prompt_len = int(input_ids.shape[0]), int(input_ids.shape[1])
        if batch_size < 1 or batch_size > self.policy.max_batch_size:
            raise SecurityPolicyViolation(
                f"batch_size={batch_size} violates policy cap [1, {self.policy.max_batch_size}]."
            )
        if prompt_len < 1 or prompt_len > self.policy.max_prompt_length:
            raise SecurityPolicyViolation(
                f"prompt_length={prompt_len} violates policy cap [1, {self.policy.max_prompt_length}]."
            )

        min_id = int(input_ids.min().item())
        max_id = int(input_ids.max().item())
        vocab_size = self.model.config.vocab_size
        if min_id < 0 or max_id >= vocab_size:
            raise SecurityPolicyViolation(
                f"Token IDs out of valid range [0, {vocab_size - 1}]: "
                f"min={min_id}, max={max_id}."
            )
        return input_ids.long()

    def _validate_compute_budget(
        self,
        max_new_tokens: int,
        recurrent_steps: int | None,
        latent_search_branches: int | None,
        latent_search_steps: int | None,
    ) -> tuple[int, int, int, int]:
        """Enforce hard Compute-DoS caps before running inference."""
        if not isinstance(max_new_tokens, int) or max_new_tokens < 1 or max_new_tokens > self.policy.max_new_tokens:
            raise SecurityPolicyViolation(
                f"max_new_tokens={max_new_tokens} violates policy cap [1, {self.policy.max_new_tokens}]."
            )

        eff_r = (
            min(self.model.config.default_recurrent_steps, self.policy.max_recurrent_steps)
            if recurrent_steps is None
            else int(recurrent_steps)
        )
        if eff_r < 1 or eff_r > self.policy.max_recurrent_steps:
            raise SecurityPolicyViolation(
                f"recurrent_steps={eff_r} violates policy cap [1, {self.policy.max_recurrent_steps}]."
            )

        eff_k = (
            min(self.model.config.latent_search_branches, self.policy.max_latent_search_branches)
            if latent_search_branches is None
            else int(latent_search_branches)
        )
        if eff_k < 1 or eff_k > self.policy.max_latent_search_branches:
            raise SecurityPolicyViolation(
                f"latent_search_branches={eff_k} violates policy cap [1, {self.policy.max_latent_search_branches}]."
            )

        eff_s = (
            min(self.model.config.latent_search_steps, self.policy.max_latent_search_steps)
            if latent_search_steps is None
            else int(latent_search_steps)
        )
        if eff_s < 0 or eff_s > self.policy.max_latent_search_steps:
            raise SecurityPolicyViolation(
                f"latent_search_steps={eff_s} violates policy cap [0, {self.policy.max_latent_search_steps}]."
            )

        return max_new_tokens, eff_r, eff_k, eff_s

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        *,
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
        bearer_token: str | None = None,
        client_id: str = "anonymous",
    ) -> PublicGenerateResponse | SaraMAGGenerateOutput:
        """Guarded generation entrypoint with auth, rate limiting, DoS caps, and output stripping."""
        self.verify_auth(bearer_token)
        self.rate_limiter.check_and_record(client_id)

        sanitized_ids = self.sanitize_input_ids(input_ids)
        if not (0.0 < float(temperature) <= 10.0) or not torch.isfinite(torch.tensor(float(temperature))):
            raise SecurityPolicyViolation(f"Invalid temperature: {temperature}")

        max_new, eff_r, eff_k, eff_s = self._validate_compute_budget(
            max_new_tokens=max_new_tokens,
            recurrent_steps=recurrent_steps,
            latent_search_branches=latent_search_branches,
            latent_search_steps=latent_search_steps,
        )

        device = next(self.model.parameters()).device
        sanitized_ids = sanitized_ids.to(device=device)

        raw_out = self.model.generate(
            input_ids=sanitized_ids,
            max_new_tokens=max_new,
            temperature=temperature,
            top_k=top_k,
            do_sample=do_sample,
            adaptive_halting=adaptive_halting,
            recurrent_steps=eff_r,
            eos_token_id=eos_token_id,
            enable_latent_search=enable_latent_search,
            critic_search_threshold=critic_search_threshold,
            latent_search_branches=eff_k,
            latent_search_steps=eff_s,
        )

        if self.policy.public_mode:
            tokens_generated = int(raw_out.sequences.shape[1] - sanitized_ids.shape[1])
            return PublicGenerateResponse(
                sequences=raw_out.sequences.detach().clone(),
                tokens_generated=tokens_generated,
                status="ok",
            )

        return raw_out

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        *,
        recurrent_steps: int | None = None,
        bearer_token: str | None = None,
        client_id: str = "anonymous",
    ) -> SaraMAGOutput:
        """Owner-only guarded forward pass. Strictly blocked in `public_mode=True`."""
        self.verify_auth(bearer_token)
        self.rate_limiter.check_and_record(client_id)

        if self.policy.public_mode:
            raise SecurityPolicyViolation(
                "Direct forward() exposing raw logits and internal states is forbidden in public_mode."
            )

        sanitized_ids = self.sanitize_input_ids(input_ids)
        _, eff_r, _, _ = self._validate_compute_budget(
            max_new_tokens=1,
            recurrent_steps=recurrent_steps,
            latent_search_branches=1,
            latent_search_steps=0,
        )
        device = next(self.model.parameters()).device
        return self.model(
            input_ids=sanitized_ids.to(device=device),
            use_cache=False,
            recurrent_steps=eff_r,
        )
