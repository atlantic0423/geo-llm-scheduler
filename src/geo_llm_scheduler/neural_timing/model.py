"""Single 96-wide preference-conditioned network for structured time actions."""

from __future__ import annotations

import torch
from torch import nn

from geo_llm_scheduler.neural_timing.actions import ANCHOR_COUNT
from geo_llm_scheduler.neural_timing.features import FEATURE_DIMS, TensorMap


def _aggregate(
    tokens: torch.Tensor, index: torch.Tensor, mask: torch.Tensor, size: int
) -> torch.Tensor:
    b, _, d = tokens.shape
    expanded = index[..., None].expand_as(tokens)
    sums = tokens.new_zeros((b, size, d)).scatter_add(1, expanded, tokens * mask[..., None])
    counts = tokens.new_zeros((b, size)).scatter_add(1, index, mask.to(tokens.dtype))
    source = tokens.masked_fill(~mask[..., None], float("-inf"))
    high = tokens.new_full((b, size, d), float("-inf")).scatter_reduce(
        1, expanded, source, reduce="amax"
    )
    high = high.masked_fill(~torch.isfinite(high), 0)
    return torch.cat((sums, sums / counts.clamp(min=1)[..., None], high), dim=-1)


def _sequence(tokens: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    pooled = tokens.masked_fill(~mask[..., None], 0).sum(dim=-2)
    mean = pooled / mask.sum(dim=-1, keepdim=True).clamp(min=1)
    maximum = tokens.masked_fill(~mask[..., None], float("-inf")).amax(dim=-2)
    maximum = maximum.masked_fill(~torch.isfinite(maximum), 0)
    return torch.cat((pooled, mean, maximum), dim=-1)


class TimingPolicy(nn.Module):
    """Hierarchical static encoder and a shared vectorized FiLM preference head."""

    def __init__(self, width: int = 96) -> None:
        super().__init__()
        self.width = width
        self.embed = nn.ModuleDict(
            {
                k: nn.Sequential(nn.Linear(d, width), nn.LayerNorm(width), nn.GELU())
                for k, d in FEATURE_DIMS.items()
            }
        )
        self.pair = nn.Linear(2 * width, width)
        self.machine = nn.Linear(4 * width, width)
        self.region = nn.Linear(10 * width, width)
        self.op_context = nn.Linear(3 * width, width)
        layer = nn.TransformerEncoderLayer(
            width, 4, 2 * width, batch_first=True, norm_first=True, dropout=0
        )
        self.global_encoder = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        self.film = nn.Sequential(nn.Linear(2, width), nn.GELU(), nn.Linear(width, 2 * width))
        self.action = nn.Sequential(
            nn.Linear(width, width), nn.GELU(), nn.Linear(width, 3 * ANCHOR_COUNT)
        )
        with torch.no_grad():
            self.action[-1].bias[:ANCHOR_COUNT].zero_()
            self.action[-1].bias[0] = 2.4
        self.anchor_bias = nn.Sequential(nn.Linear(2, 24), nn.GELU(), nn.Linear(24, 1))

    def encode(self, batch: TensorMap) -> torch.Tensor:
        """Encode each spatial skeleton exactly once, independently of preference count."""
        op = self.embed["ops"](batch["ops"])
        pair = op.reshape(op.shape[0], -1, 2, self.width).flip(2).reshape_as(op)
        op = self.pair(torch.cat((op, pair), -1))
        m = self.embed["machines"](batch["machines"])
        ma = _aggregate(op, batch["ms"], batch["ops_mask"], m.shape[1])
        m = self.machine(torch.cat((m, ma), -1))
        r = self.embed["regions"](batch["regions"])
        ra = _aggregate(m, batch["home"], batch["machines_mask"], r.shape[1])
        ta = _sequence(self.embed["tariffs"](batch["tariffs"]), batch["tariff_mask"])
        wa = _sequence(self.embed["windows"](batch["windows"]), batch["window_mask"])
        r = self.region(torch.cat((r, ra, ta, wa), -1))
        mi = batch["ms"][..., None].expand(-1, -1, self.width)
        ri = batch["home"].gather(1, batch["ms"])[..., None].expand_as(mi)
        op = self.op_context(torch.cat((op, m.gather(1, mi), r.gather(1, ri)), -1))
        tokens = torch.cat((op, m, r), dim=1)
        mask = torch.cat([batch[f"{name}_mask"] for name in ("ops", "machines", "regions")], dim=1)
        return self.global_encoder(tokens, src_key_padding_mask=~mask)[:, : op.shape[1]]

    def condition(
        self,
        static: torch.Tensor,
        preferences: torch.Tensor,
        batch: TensorMap,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Broadcast static features across K and return anchor logits and Beta shapes."""
        scale, bias = self.film(torch.stack((preferences, 1 - preferences), -1)).chunk(2, -1)
        hidden = static[:, None, :, :] * (1 + scale[:, :, None, :]) + bias[:, :, None, :]
        logits, raw_alpha, raw_beta = self.action(hidden).float().chunk(3, -1)
        logits = logits + self.anchor_bias(batch["anchor_features"]).squeeze(-1)[:, None]
        mask = batch["anchor_mask"][:, None]
        logits = logits.masked_fill(~mask, -1e9)
        alpha = torch.nn.functional.softplus(raw_alpha) + 1.05
        beta = torch.nn.functional.softplus(raw_beta) + 1.05
        return logits, alpha, beta

    def forward(
        self,
        batch: TensorMap,
        preferences: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run one static encode then evaluate all requested preferences."""
        return self.condition(self.encode(batch), preferences, batch)
