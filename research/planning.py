"""State updates between plans and batched cross-entropy search."""

import torch
from .model import N, P, Z, clock, calibrate


def position(core, world, h):
    t = world.new_full((len(world),), h)
    return core.times(clock(t, torch.zeros_like(t)))


def observe(core, z, a, mem=None):
    """Assimilate real observations. a is grouped and standardized."""
    b, t, _ = z.shape
    assert a.shape[1] == t - 1
    z = z.reshape(b, t, N, Z)
    if mem is None:
        mem = z.new_zeros(b, N, 3, P)
    ticks = position(core, z, 1)
    obs = core.observe(z[:, :-1], z[:, 1:], core.act(a))
    for f in obs.unbind(1):
        mem = core.update(mem, f, ticks)[0]
    return z[:, -1], mem


def reobserve(core, state, new_z, executed):
    """new_z contains the five observed endpoints after acting."""
    world, mem = state
    assert new_z.size(1) == 5
    z = torch.cat([world.flatten(1)[:, None], new_z], 1)
    current, long = observe(core, z, executed, mem)
    _, short = observe(core, z[:, -4:], executed[:, -3:])
    return current, calibrate(long, short)


def cost(core, state, goal, candidates):
    """Score B x candidates x world steps x grouped actions."""
    b, n, h, d = candidates.shape
    r, m = (x.repeat_interleave(n, 0) for x in state)
    u = core.act(candidates.reshape(b * n, h, d))
    for j in range(h):
        t = position(core, r, j + 1)
        r, f = core.write(r, u[:, j], m, t)
        if j + 1 < h:
            m = core.update(m, f, t)[0]
    return (r.reshape(b, n, -1) - goal.reshape(b, 1, -1)).square().mean(-1)


@torch.no_grad()
def cem(
    core,
    state,
    goal,
    mean,
    std,
    stride,
    seed=42,
    n=300,
    iterations=30,
    top=30,
    chunk=30,
):
    """Push-T CEM convention for physical actions bounded by [-1,1]."""
    if not 2 <= top <= n or iterations < 1 or chunk < 1:
        raise ValueError("Invalid CEM budget")
    b = len(goal)
    horizon = stride * 5
    d = mean.numel()
    center = goal.new_zeros(b, horizon, d)
    scale = torch.ones_like(center)
    gen = torch.Generator(device=goal.device).manual_seed(seed)
    noise = torch.randn(iterations, b, n, horizon, d, device=goal.device, generator=gen)
    for draw in noise:
        norm = draw * scale[:, None] + center[:, None]
        norm[:, 0] = center
        raw = (norm * std + mean).clamp(-1, 1)
        grouped = ((raw - mean) / std).reshape(b, n, 5, -1)
        scores = torch.cat(
            [cost(core, state, goal, x) for x in grouped.split(chunk, dim=1)], 1
        )
        if not torch.isfinite(scores).all():
            raise FloatingPointError("Non-finite planning costs")
        idx = scores.topk(top, dim=1, largest=False).indices
        elite = norm.gather(1, idx[:, :, None, None].expand(-1, -1, horizon, d))
        center = elite.mean(1)
        scale = elite.std(1)
    return (center * std + mean).clamp(-1, 1)
