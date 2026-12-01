"""Unit tests for orthogonality of Cayley-transformed transition blocks."""

from __future__ import annotations

import pytest
import torch

from sara import SaraConfig, SaraMixer, cayley


@pytest.mark.parametrize("k", [1, 2, 4, 8])
@pytest.mark.parametrize("scale", [0.0, 0.01, 1.0, 10.0, 100.0])
def test_cayley_orthogonality_and_det(k: int, scale: float) -> None:
    """Verify R^T R ~ I, R R^T ~ I, and det(R) ~ +1 across scales and block sizes."""
    torch.manual_seed(505 + k)
    m = torch.randn(6, 8, k, k, dtype=torch.float32) * scale
    r = cayley(m)

    eye = torch.eye(k, dtype=torch.float32).expand_as(r)
    rtr = r.transpose(-1, -2) @ r
    rrt = r @ r.transpose(-1, -2)
    dets = torch.linalg.det(r)

    torch.testing.assert_close(rtr, eye, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(rrt, eye, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(dets, torch.ones_like(dets), atol=1e-5, rtol=1e-5)


def test_mixer_orthogonal_blocks() -> None:
    """Verify SaraMixer.get_orthogonal_blocks() returns orthogonal matrices for both memories."""
    torch.manual_seed(606)
    cfg = SaraConfig()
    mixer = SaraMixer(cfg)
    # Perturb parameters with large random values to test non-trivial rotations
    with torch.no_grad():
        mixer.cayley_m_w.normal_(0.0, 5.0)
        mixer.cayley_m_e.normal_(0.0, 5.0)

    r_w, r_e = mixer.get_orthogonal_blocks()
    eye = torch.eye(cfg.k, dtype=r_w.dtype).expand_as(r_w)

    torch.testing.assert_close(
        r_w.transpose(-1, -2) @ r_w, eye, atol=1e-5, rtol=1e-5
    )
    torch.testing.assert_close(
        r_e.transpose(-1, -2) @ r_e, eye, atol=1e-5, rtol=1e-5
    )
