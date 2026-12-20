"""The 1.8M independent state machine. Time and action inputs are batched."""

import copy
import torch
from torch import nn
import torch.nn.functional as F

H, A, L = 4, 6, nn.Linear


def mlp(i, h, o):
    return nn.Sequential(L(i, h), nn.SiLU(), L(h, o))


N, Z, U, C, K = 64, 24, 48, 120, 5
P = Z + U + C
DIM = N * Z
PARAMS = 1800784


class ActionMap(nn.Module):
    def __init__(self):
        super().__init__()
        coord = torch.linspace(-1.75, 1.75, 8)
        self.register_buffer(
            "grid",
            torch.stack(torch.meshgrid(coord, coord, indexing="xy"), -1).reshape(
                1, 1, 64, 2
            ),
        )
        self.proj = L(A, A)
        with torch.no_grad():
            self.proj.weight.copy_(torch.eye(A))
            self.proj.bias.zero_()
        self.encode = mlp(A + 2 + A + 3, 160, 40)

    def forward(self, a):
        b, t, _ = a.shape
        offset = self.proj(a)[:, :, None] - self.grid.repeat(1, 1, 1, 3)
        near = (-1.55 * offset.float().unflatten(-1, (3, 2)).square().sum(-1)).exp()
        return self.encode(
            torch.cat(
                [
                    self.grid.expand(b, t, -1, -1),
                    a[:, :, None].expand(-1, -1, N, -1),
                    offset,
                    near,
                ],
                -1,
            )
        ).float()


def clock(d, e):
    x = d.float()
    y = e.float()
    return torch.stack(
        [
            x / 5,
            y / 5,
            x.sin(),
            x.cos(),
            y.sin(),
            y.cos(),
            (y > 0).float(),
            (x - y) / 5,
        ],
        -1,
    )


def sample_plan(B, S, device):
    triples = torch.tensor(
        [
            (l, k, r)
            for l in range(7)
            for k in range(l + 1, min(l + 4, 8))
            for r in range(k + 1, min(k + 4, 9))
        ],
        device=device,
    )
    gen = torch.Generator(device=device).manual_seed(9326)
    ix = torch.randint(len(triples), (S, B), generator=gen, device=device)
    j = torch.randint(4, (S, B, 1), generator=gen, device=device)
    return torch.cat([triples[ix], j], -1)


def endpoints(x, y, plan):
    b = torch.arange(len(x), device=x.device)
    l, k, r = plan[:, :3].unbind(1)
    video = torch.cat((x, y), 1)
    return torch.stack([video[b, l], video[b, r]], 1), video[b, k][:, None]


class Memory(nn.Module):
    def observe(self, r, s, u):
        return torch.cat((r, u, self.seed(torch.cat([r, u, s - r], -1)).float()), -1)

    def write(self, r, u, m, t):
        draft = torch.zeros_like(m[:, :, 0])
        for _ in range(2):
            x = torch.cat([r, u, m.flatten(2), draft, t], -1)
            draft = torch.cat([r, u, self.make(x).float()], -1)
            r = self.generator(r, draft)
        return r, draft

    @staticmethod
    def apply_gate(m, c, f, g):
        a, b = g.chunk(2, -1)
        return a[..., None] * m + (1 - a[..., None]) * c + b[..., None] * f[:, :, None]

    def update(self, m, f, t):
        v = m.flatten(2)
        c = self.compress(v).float().tanh().reshape_as(m)
        g = (self.gate(torch.cat([v, f, t], -1)).float() + self.bias).sigmoid()
        if self.mode == "fixed":
            g = self.fixed.expand_as(g)
        if self.mode == "keep_fixed":
            g = torch.cat((self.fixed[..., :3].expand_as(g[..., :3]), g[..., 3:]), -1)
        if self.mode == "write_fixed":
            g = torch.cat((g[..., :3], self.fixed[..., 3:].expand_as(g[..., 3:])), -1)
        if self.mode == "no_c":
            c = torch.zeros_like(c)
        return self.apply_gate(m, c, f, g), c, g

    def times(self, t):
        if self.mode == "no_time":
            t = t * 0
        return t.unsqueeze(-2).expand(*t.shape[:-1], N, 8)


def calibrate(full, reference):
    def magnitude(x):
        return x.square().mean((1, 3), keepdim=True).clamp_min(1e-16).sqrt()

    return full * (magnitude(reference) / magnitude(full))


def gate_term(core, h, rec, u, ticks, gold, j):
    b = torch.arange(len(j), device=j.device)
    # Recompute logits from the original gate inputs, detaching upstream features.
    # This preserves the gate network's gradient and the original per-grid gate shape.
    m, c, f, g = [torch.stack([r[i].detach() for r in rec], 1)[b, j] for i in range(4)]
    here = ticks[b, j]
    features = torch.cat((m.flatten(2), f, here), -1).detach()
    live = (core.gate(features).float() + core.bias).sigmoid()
    with torch.no_grad():
        state = h[b, j]
        action = u[b, 4 + j]
        tick = ticks[b, j + 1]
        target = gold[b, j + 1]

        def score(memory):
            pred = core.write(state, action, memory, tick)[0].flatten(1)
            return (pred - target).square().mean(-1)

        hold = score(m)
        # Six coordinates: retention 1..3 and writing 1..3. One sign per sample
        # and coordinate, shared across the 64 spatial cells (not pixel supervision).
        step = g * (1 - g)
        directions = []
        for i in range(6):
            delta = torch.zeros_like(g)
            delta[..., i] = step[..., i]
            lo = score(core.apply_gate(m, c, f, g - delta))
            hi = score(core.apply_gate(m, c, f, g + delta))
            directions.append(torch.tanh((lo - hi) / (0.03 * (lo + hi) + 1.0e-6)))
        sign = torch.stack(directions, -1)
        target_g = g + sign[:, None, :] * step
    return (live - target_g).square().mean(), hold, sign


class Bottleneck(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.block = nn.Sequential(
            nn.LayerNorm(d), nn.Linear(d, h), nn.SiLU(), nn.Linear(h, d)
        )

    def forward(self, x):
        return x + 0.5 * self.block(x)


def deeper(i, d, h, o):
    return nn.Sequential(nn.Linear(i, d), nn.SiLU(), Bottleneck(d, h), nn.Linear(d, o))


class VisualResidual(nn.Module):
    def __init__(self):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(192, 48, 3, padding=1, bias=False),
            nn.BatchNorm2d(48),
            nn.SiLU(),
            nn.Conv2d(48, 192, 3, padding=1, bias=False),
            nn.BatchNorm2d(192),
        )

    def forward(self, x):
        return x + 0.5 * self.block(x)


class SpatialResidual(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(192)
        self.block = nn.Sequential(
            nn.Conv2d(192, 48, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(48, 192, 3, padding=1),
        )

    def forward(self, x):
        z = self.norm(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        return x + 0.5 * self.block(z)


class Encoder(nn.Module):
    def __init__(self):
        nn.Module.__init__(self)

        def block(a, b):
            return [nn.Conv2d(a, b, 3, 2, 1, bias=False), nn.BatchNorm2d(b), nn.SiLU()]

        self.feat = nn.Sequential(
            nn.Conv2d(3, 80, 7, 7, bias=False),
            nn.BatchNorm2d(80),
            nn.SiLU(),
            *block(80, 152),
            *block(152, 192),
            VisualResidual(),
            nn.Conv2d(192, Z // 2, 1, bias=False),
        )
        self.local = nn.Sequential(
            nn.Conv2d(3, 80, 7, 7, bias=False),
            nn.BatchNorm2d(80),
            nn.SiLU(),
            nn.MaxPool2d(4),
            nn.Conv2d(80, Z // 2, 1, bias=False),
        )
        self.norm = nn.BatchNorm1d(DIM, affine=False)

    def forward(self, x):
        b, t = x.shape[:2]
        x = x.flatten(0, 1).permute(0, 3, 1, 2)
        f = torch.cat([self.feat(x), self.local(x)], 1)
        return self.norm(f.permute(0, 2, 3, 1).flatten(1)).view(b, t, -1).float()


class Generator(nn.Module):
    def __init__(self):
        super().__init__()
        self.mix = nn.Linear(P, 192)
        self.conv = nn.Sequential(
            nn.Conv2d(192, 192, 3, padding=1), SpatialResidual()
        ).to(memory_format=torch.channels_last)
        self.out = nn.Sequential(nn.SiLU(), nn.Linear(192, 2 * Z))

    def forward(self, r, p):
        x = F.silu(self.mix(p))
        h = (
            self.conv(x.reshape(-1, 8, 8, 192).permute(0, 3, 1, 2))
            .flatten(2)
            .transpose(1, 2)
        )
        d, g = self.out(h).float().chunk(2, -1)
        return r + d * torch.sigmoid(g - 1.0)


class StateMachine(Memory):
    def __init__(self):
        nn.Module.__init__(self)
        self.seed = deeper(2 * Z + U, 192, 96, C)
        self.make = deeper(Z + U + 4 * P + 8, 336, 160, C)
        self.gate = deeper(4 * P + 8, 80, 80, 6)
        self.compress = deeper(3 * P, 48, 64, 3 * P)
        self.generator = Generator()
        self.act = ActionMap()
        self.act.encode = deeper(17, 192, 64, U)
        self.register_buffer("bias", torch.tensor([1.8, 0.0, -1.8, -1.8, 0.0, 1.8]))
        self.mode = "full"
        self.fixed = None

    def write(self, world, u, m, t):
        if getattr(self, "in_bridge", False):
            return super().write(world, u, m, t)
        # Slot 7 of clock(d,0) was redundant with slot 0. Use it for k/K.
        # Internal draft is [delta, action, content]. No summation of deltas.
        draft = torch.zeros_like(m[:, :, 0])
        zero = torch.zeros_like(world)
        fixed = torch.cat([world, u, m.flatten(2)], -1)
        for k in range(1, K + 1):
            tick = torch.cat([t[..., :7], torch.full_like(t[..., 7:], k / K)], -1)
            content = self.make(torch.cat([fixed, draft, tick], -1)).float()
            proposal = torch.cat([world, u, content], -1)
            delta = self.generator(zero, proposal)
            if k < K:
                draft = torch.cat([delta, u, content], -1)
        return world + delta, proposal

    def rollout(self, z, actions, T):
        z = z.reshape(-1, H, N, Z)
        u = self.act(actions)
        m = z.new_zeros(len(z), N, 3, P)
        d = torch.arange(1, T + 1, device=z.device)
        ticks = self.times(clock(d, 0 * d)[None].expand(len(z), -1, -1))
        obs = self.observe(z[:, :-1], z[:, 1:], u[:, : H - 1])
        gates = []
        for i in range(3):
            m, _, g = self.update(m, obs[:, i], ticks[:, 0])
            gates.append(g)
        r = z[:, -1]
        ys = []
        rec = []
        for j in range(T):
            r, f = self.write(r, u[:, 3 + j], m, ticks[:, j])
            ys.append(r)
            if j + 1 < T:
                new, c, g = self.update(m, f, ticks[:, j])
                rec.append((m, c, f, g))
                gates.append(g)
                if self.mode != "hold":
                    m = new
        return torch.stack(ys, 1), rec, u, ticks, gates

    def forward(self, z, a, T):
        return self.rollout(z, a, T)[0].flatten(2)

    def bridge(self, pair, a, plan):
        self.in_bridge = True
        try:
            return self._bridge(pair, a, plan)
        finally:
            self.in_bridge = False

    def _bridge(self, pair, a, plan):
        # No interior encodings and no causal branch states.
        l, k, r = plan[:, :3].unbind(1)
        x, y = pair.reshape(-1, 2, N, Z).unbind(1)
        q = torch.arange(8, device=x.device)[None]
        u = self.act(a)

        def avg(i, j):
            w = ((q >= i[:, None]) & (q < j[:, None])).float() / (j - i)[:, None]
            return (w[..., None, None] * u).sum(1)

        ul, ur = avg(l, k), avg(k, r)
        t = self.times(clock(k - l, r - k))
        m = x.new_zeros(len(x), N, 3, P)
        m = self.update(m, self.observe(x, y, ul), t)[0]
        m = self.update(m, self.observe(y, x, ur), t)[0]
        base = torch.lerp(x, y, ((k - l) / (r - l))[:, None, None])
        pred = self.write(base, ul, m, t)[0]
        return pred.flatten(1), base.flatten(1)


def build_base(device):
    torch.manual_seed(3072)
    enc = Encoder().to(device, memory_format=torch.channels_last)
    tgt = copy.deepcopy(enc).requires_grad_(False)
    net = StateMachine().to(device)
    n = sum(p.numel() for p in [*enc.parameters(), *net.parameters()])
    assert n == PARAMS, n
    return enc, tgt, net


def roll(m, z, a, prefix, past, valid):
    b, n = len(z), len(prefix)
    z = z.reshape(b, 4, N, Z)
    u = m.act(a)
    d = torch.arange(1, 6, device=z.device)
    ticks = m.times(clock(d, 0 * d)[None].expand(b, -1, -1))
    h = torch.cat((prefix.reshape(n, 5, N, Z), z[:n, :1]), 1)
    obs = m.observe(h[:, :-1], h[:, 1:], m.act(past))
    mem = z.new_zeros(n, N, 3, P)
    for j in range(5):
        mem = m.update(mem, obs[:, j], ticks[:n, 0])[0]
    mem = torch.cat((mem * valid[:, None, None, None], z.new_zeros(b - n, N, 3, P)), 0)
    obs = m.observe(z[:, :-1], z[:, 1:], u[:, :3])
    for j in range(3):
        mem = m.update(mem, obs[:, j], ticks[:, 0])[0]
    ref = torch.zeros_like(mem[:n])
    for j in range(3):
        ref = m.update(ref, obs[:n, j], ticks[:n, 0])[0]
    keep = torch.where(valid[:, None, None, None], calibrate(mem[:n], ref), mem[:n])
    mem = torch.cat((keep, mem[n:]), 0)
    r = z[:, -1]
    out = []
    rec = []
    for j in range(5):
        r, f = m.write(r, u[:, 3 + j], mem, ticks[:, j])
        out.append(r)
        if j < 4:
            nxt, c, g = m.update(mem, f, ticks[:, j])
            rec.append((mem, c, f, g))
            mem = nxt
    return torch.stack(out, 1), rec, u, ticks


class Action5(nn.Module):
    def __init__(self, grid, dim):
        DIM_ACTION = dim
        A = 5 * dim
        super().__init__()
        self.register_buffer("grid", grid.clone())
        self.proj = nn.Linear(A, 10)
        with torch.no_grad():
            self.proj.weight.copy_(
                torch.eye(A)[[j * DIM_ACTION + i for j in range(5) for i in range(2)]]
            )
            self.proj.bias.zero_()
        self.encode = deeper(17 + A, 192, 64, U)

    def forward(self, a):
        b, t, _ = a.shape
        offset = self.proj(a)[:, :, None] - self.grid.repeat(1, 1, 1, 5)
        near = (-1.55 * offset.float().unflatten(-1, (5, 2)).square().sum(-1)).exp()
        return self.encode(
            torch.cat(
                [
                    self.grid.expand(b, t, -1, -1),
                    a[:, :, None].expand(-1, -1, N, -1),
                    offset,
                    near,
                ],
                -1,
            )
        ).float()


TASKS = {
    "push-t": (3, 2, 1800784),
    "two-room": (5, 2, 1802772),
    "reacher": (5, 2, 1802772),
    "cube": (5, 5, 1805802),
}


def build(task="push-t", device="cpu"):
    groups, dim, expected = TASKS[task]
    enc, target, core = build_base(device)
    if groups == 5:
        core.act = Action5(core.act.grid, dim).to(device)
    assert sum(p.numel() for p in [*enc.parameters(), *core.parameters()]) == expected
    return enc, target, core


def full_objective(m, z, a, gold, pair, hidden, plan, prefix, past, valid):
    h, rec, u, ticks = roll(m, z, a, prefix, past, valid)
    free = (h.flatten(2) - gold.detach()).square().mean(-1)
    mid = m.bridge(pair, a, plan)[0]
    mask_loss = (mid - hidden[:, 0].detach()).square().mean()
    j = plan[:, 3]
    b = torch.arange(len(j), device=j.device)
    imitate, hold, _ = gate_term(m, h, rec, u, ticks, gold, j)
    error = free[b, j + 1]
    hinge = torch.relu(error - 0.98 * hold).mean()
    loss = free.mean() + 0.3 * mask_loss + 0.5 * hinge + 0.25 * imitate
    return loss, torch.stack(
        [loss, free.mean(), mask_loss, error.mean(), hold.mean(), hinge, imitate]
    ).detach()


def training_loss(
    enc, target, core, video, actions, prefix, past, valid, plan, variant="A0"
):
    """Input tensors follow the window specification in README.md."""
    if variant not in ("A0", "C1", "C2", "C3", "C4", "C5"):
        raise ValueError(variant)
    x, y = video[:, :4], video[:, 4:]
    with torch.no_grad():
        gold = target(y)
    z = enc(x)
    pair = hidden = None
    if variant not in ("C1", "C5"):
        ends, inside = endpoints(x, y, plan)
        with torch.no_grad():
            hidden = target(inside)
        pair = enc(ends)
    prefix = enc(prefix)
    if variant == "A0":
        return full_objective(
            core, z, actions, gold, pair, hidden, plan, prefix, past, valid
        )[0]
    if variant == "C5":
        pred = roll(core, z, actions, prefix, past, valid)[0].flatten(2)
        return (pred - gold).square().mean()
    tag = "A4" if variant == "C4" else variant

    def objective(m, z, a, gold, pair, hidden, plan, prefix, past, valid):
        h, rec, u, ticks = roll(m, z, a, prefix, past, valid)
        free = (h.flatten(2) - gold.detach()).square().mean(-1)
        zero = free.new_zeros(())
        mask = (
            zero
            if tag == "C1"
            else (m.bridge(pair, a, plan)[0] - hidden[:, 0].detach()).square().mean()
        )
        j = plan[:, 3]
        b = torch.arange(len(j), device=j.device)
        error = free[b, j + 1]
        imitate = hold = hinge = zero
        if tag != "A4":
            if tag == "C3":
                with torch.no_grad():
                    mem = torch.stack([r[0] for r in rec], 1)[b, j]
                    pred = m.write(h[b, j], u[b, 4 + j], mem, ticks[b, j + 1])[
                        0
                    ].flatten(1)
                    hold = (pred - gold[b, j + 1]).square().mean(-1)
            else:
                imitate, hold, _ = gate_term(m, h, rec, u, ticks, gold, j)
            if tag != "C2":
                hinge = torch.relu(error - 0.98 * hold).mean()
        loss = free.mean() + 0.3 * mask + 0.5 * hinge + 0.25 * imitate
        return loss, torch.stack(
            [loss, free.mean(), mask, error.mean(), hold.mean(), hinge, imitate]
        ).detach()

    return objective(core, z, actions, gold, pair, hidden, plan, prefix, past, valid)[0]
