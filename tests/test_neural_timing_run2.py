from __future__ import annotations

import numpy as np
import torch

from geo_llm_scheduler.neural_timing.run2 import budget, imitation_loss, sparse_policy


def test_sparse_draws_match_greedy_cap_and_mask() -> None:
    gen = torch.Generator().manual_seed(321)
    logits = torch.zeros((2, 3, 12, 7), requires_grad=True)
    with torch.no_grad():
        logits[..., 5:] = -1e9
        logits[1, :, :, 1:] = -1e9
    alpha = torch.full_like(logits, 2.0)
    beta = torch.full_like(logits, 3.0)
    for m in (1, 2, 4, 8):
        sampled = sparse_policy(logits, alpha, beta, count=8, cap=m, rng=gen)
        greedy = sparse_policy(logits, alpha, beta, count=1, cap=m, rng=None)
        for sample in (sampled, greedy):
            assert (sample.indices[0].count_nonzero(dim=-1) <= m).all()
            assert (sample.indices[0].count_nonzero(dim=-1) >= 1).all()
            assert sample.indices.max() < 5
            assert not sample.indices[1].any()
            assert not sample.fraction[sample.indices == 0].any()
            assert torch.isfinite(sample.log_prob).all()
        (sampled.log_prob.sum() + sampled.entropy.sum()).backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all()
    assert [budget(50, 0), budget(100, 0), budget(200, 0), budget(200, 2)] == [1, 2, 4, 8]


def test_sample_logprob_is_mixed_probability_with_latent_residual() -> None:
    # Alpha=beta=1 gives a uniform latent density and zero log score.
    logits = torch.full((1, 1, 2, 7), -1e9)
    logits[..., 0] = 0
    logits[0, 0, 0, 1], logits[0, 0, 1, 1] = 2.0, 0.0
    one = torch.ones_like(logits)
    draw = sparse_policy(logits, one, one, count=24, cap=1, rng=torch.Generator().manual_seed(4))
    masses = torch.tensor([2.0, 0.0]).softmax(0) * 0.85 + 0.075
    winners = draw.indices[0, 0].argmax(-1)
    assert torch.allclose(draw.log_prob[0, 0], masses[winners].log(), atol=1e-6)


def test_bc_ranking_moves_toward_selected_anchor() -> None:
    logits = torch.zeros((1, 1, 3, 7), requires_grad=True)
    labels = torch.tensor([[[0, 4, 0]]])
    shapes = torch.full_like(logits, 2.0)
    loss = imitation_loss(logits, shapes, shapes, labels)
    loss.backward()
    assert logits.grad is not None
    assert float(logits.grad[0, 0, 1, 4]) < 0
    assert np.isfinite(float(loss.detach()))
