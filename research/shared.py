"""Parameter-matched predictor for frozen LeWM representations."""

import torch
from torch import nn


def mlp(i, h, o):
    return nn.Sequential(nn.LayerNorm(i), nn.Linear(i, h), nn.SiLU(), nn.Linear(h, o))


class Predictor(nn.Module):
    def __init__(self):
        super().__init__()
        self.input = nn.Linear(384, 384)
        self.pos = nn.Parameter(torch.randn(1, 3, 384) * 0.02)
        self.blocks = nn.ModuleList(
            [
                nn.TransformerEncoderLayer(
                    384, 6, 1536, 0.1, "gelu", batch_first=True, norm_first=True
                )
                for _ in range(4)
            ]
        )
        self.writer = mlp(1352, 1544, 192)
        self.generator = mlp(576, 1024, 192)
        self.compressor = mlp(576, 184, 576)
        self.gate = nn.Sequential(nn.Linear(768, 198), nn.SiLU(), nn.Linear(198, 6))
        phase = torch.arange(1, 6)[:, None] * torch.tensor([0.25, 0.5, 1.0, 2.0])
        self.register_buffer("clock", torch.cat([phase.sin(), phase.cos()], 1))

    def step(self, z, a, state=None, *, intervention=None):
        # Consume exactly one (world, action block) pair. State is immutable.
        x = self.input(torch.cat([z, a], -1))[:, None]
        if state is None:
            history, m = x[:, :0], z.new_zeros(len(z), 3, 192)
        else:
            history, m = state
        tokens = torch.cat([history, x], 1)
        ctx = tokens + self.pos[:, : tokens.size(1)]
        mask = torch.ones(
            ctx.size(1), ctx.size(1), device=z.device, dtype=torch.bool
        ).triu(1)
        for layer in self.blocks:
            ctx = layer(ctx, src_mask=mask)
        ctx = ctx[:, -1]
        f = delta = torch.zeros_like(z)
        first = None
        for tick in self.clock:
            f = self.writer(
                torch.cat([ctx, m.flatten(1), f, delta, tick.expand(len(z), -1)], -1)
            )
            first = f if first is None else first
            delivered = (
                first
                if intervention == "fixed"
                else f.roll(1, 0)
                if intervention == "shuffled"
                else f
            )
            delta = self.generator(torch.cat([ctx, delivered], -1))
        alpha, beta = (
            self.gate(torch.cat([m.flatten(1), f], -1))
            .sigmoid()
            .view(-1, 2, 3, 1)
            .unbind(1)
        )
        compressed = self.compressor(m.flatten(1)).view_as(m)
        write = beta * f[:, None]
        mem = alpha * m + (1 - alpha) * compressed
        if intervention != "no_write":
            mem = mem + write
        return z + delta, (tokens[:, -2:], mem)

    def forward(self, z, a):
        state, outs = None, []
        for x, u in zip(z.unbind(1), a.unbind(1), strict=True):
            y, state = self.step(x, u, state)
            outs.append(y)
        return torch.stack(outs, 1)


def fine_tuning_loss(predictor, prediction_head, z, u):
    """Teacher forcing with six transitions and an externally supplied frozen head."""
    if z.shape[1:] != (7, 192) or u.shape[1:] != (6, 192):
        raise ValueError("Expected seven world and six action embeddings of width 192")
    prediction_head.requires_grad_(False).eval()
    raw = predictor(z[:, :-1].detach(), u.detach())
    pred = prediction_head(raw.flatten(0, 1)).unflatten(0, (len(z), 6))
    return (pred.float() - z[:, 1:].detach().float()).square().mean()
