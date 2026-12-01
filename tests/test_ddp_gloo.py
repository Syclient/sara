"""Test 2-process Distributed Data Parallel (DDP) training on CPU using Gloo."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import pytest
import torch
import torch.distributed as dist

from sara.configuration_sara import SaraLMConfig
from sara.data.dataset import PackedDataset
from sara.modeling_sara import SaraForCausalLM
from sara.train.config import TrainConfig
from sara.train.trainer import Trainer


_WORKER_SCRIPT = """
import json
import os
from pathlib import Path
import sys

# Ensure repository root is on sys.path
root_dir = os.environ.get("SARA_REPO_ROOT", "")
if root_dir and root_dir not in sys.path:
    sys.path.insert(0, root_dir)

import torch
import torch.distributed as dist
from sara.configuration_sara import SaraLMConfig
from sara.data.dataset import PackedDataset
from sara.modeling_sara import SaraForCausalLM
from sara.train.config import TrainConfig
from sara.train.trainer import Trainer

def main():
    rank = int(sys.argv[1])
    world_size = int(sys.argv[2])
    init_url = sys.argv[3]
    out_json = sys.argv[4]

    os.environ["USE_LIBUV"] = "0"
    dist.init_process_group("gloo", init_method=init_url, rank=rank, world_size=world_size)

    # Synthetic deterministic data
    torch.manual_seed(999)
    tokens = torch.randint(0, 256, (4000,), dtype=torch.long)
    dataset = PackedDataset(
        tokens=tokens,
        seq_len=16,
        seed=42,
        epoch=0,
        rank=rank,
        world_size=world_size,
        random_offset=True,
    )

    starts = dataset.window_starts.tolist()

    model_cfg = SaraLMConfig(
        vocab_size=259,
        d_model=32,
        n_layers=1,
        n_heads=2,
        d_head=16,
        k=2,
        nb=2,
        use_mlp=False,
    )
    # Ensure all ranks start from identical weights
    torch.manual_seed(1234)
    model = SaraForCausalLM(model_cfg)

    train_cfg = TrainConfig(
        learning_rate=2e-3,
        warmup_steps=2,
        max_steps=6,
        batch_size=2,
        grad_accum_steps=1,
        log_interval=1,
        device="cpu",
        precision="fp32",
        seed=100,
    )

    trainer = Trainer(train_cfg, model=model, train_dataset=dataset)
    trainer.train()

    # Get sample parameter to check synchronization across ranks
    sample_weight = trainer.get_raw_model().model.layers[0].mixer.out_proj.weight.detach().cpu().numpy().tolist()

    res = {
        "rank": rank,
        "starts": starts,
        "sample_weight": sample_weight,
        "final_step": trainer.step,
    }
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(res, f)

    dist.destroy_process_group()

if __name__ == "__main__":
    main()
"""


def test_ddp_gloo_cpu_two_ranks(tmp_path: Path) -> None:
    """Verify 2-process DDP on CPU with Gloo backend: ranks see disjoint data, losses/weights synced."""
    if not dist.is_available() or not dist.is_gloo_available():
        pytest.skip("Gloo distributed backend not available on this system.")

    worker_py = tmp_path / "ddp_worker.py"
    worker_py.write_text(_WORKER_SCRIPT, encoding="utf-8")

    import socket
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.bind(("127.0.0.1", 0))
    free_port = s.getsockname()[1]
    s.close()
    init_url = f"tcp://127.0.0.1:{free_port}"

    out_rank0 = tmp_path / "rank0_out.json"
    out_rank1 = tmp_path / "rank1_out.json"

    repo_root = str(Path(__file__).resolve().parents[1])
    env = os.environ.copy()
    env["SARA_REPO_ROOT"] = repo_root
    env["PYTHONPATH"] = repo_root + os.pathsep + env.get("PYTHONPATH", "")

    p0 = subprocess.Popen(
        [sys.executable, str(worker_py), "0", "2", init_url, str(out_rank0)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
    )
    p1 = subprocess.Popen(
        [sys.executable, str(worker_py), "1", "2", init_url, str(out_rank1)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
    )

    try:
        out0, err0 = p0.communicate(timeout=30)
        out1, err1 = p1.communicate(timeout=30)
    except subprocess.TimeoutExpired:
        p0.kill()
        p1.kill()
        pytest.fail("DDP Gloo test timed out after 30 seconds.")

    assert p0.returncode == 0, f"Rank 0 failed with code {p0.returncode}: {err0}\n{out0}"
    assert p1.returncode == 0, f"Rank 1 failed with code {p1.returncode}: {err1}\n{out1}"

    data0 = json.loads(out_rank0.read_text(encoding="utf-8"))
    data1 = json.loads(out_rank1.read_text(encoding="utf-8"))

    # 1. Both ranks completed max_steps
    assert data0["final_step"] == 6
    assert data1["final_step"] == 6

    # 2. Ranks saw disjoint data windows
    starts0 = set(data0["starts"])
    starts1 = set(data1["starts"])
    assert len(starts0) > 0 and len(starts1) > 0
    assert starts0.isdisjoint(starts1), "Ranks saw overlapping data windows in DDP!"

    # 3. Model weights remained synced by DDP all_reduce
    w0 = torch.tensor(data0["sample_weight"])
    w1 = torch.tensor(data1["sample_weight"])
    assert torch.allclose(w0, w1, atol=1e-5), "Model weights drifted between DDP ranks!"
