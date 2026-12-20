"""Offline CPU checks. Random tensors test the code path, not task performance."""

from tempfile import TemporaryDirectory
from pathlib import Path
from types import SimpleNamespace
import torch
import numpy as np
from .model import build, TASKS, sample_plan, training_loss
from .shared import Predictor
from .planning import cem, cost, observe, reobserve
from .train import train


def main():
    torch.set_num_threads(2)
    for task, (s, d, params) in TASKS.items():
        e, t, m = build(task)
        assert sum(p.numel() for p in [*e.parameters(), *m.parameters()]) == params
        x = torch.randn(2, 9, 224, 224, 3)
        a = torch.randn(2, 8, s * d)
        with torch.no_grad():
            e.eval()
            m.eval()
            z = e(x[:, :4])
            y = m(z, a, 5)
            assert y.shape == (2, 5, 1536)
            b = a.clone()
            b[:, 4:] += 2
            torch.testing.assert_close(m(z, b, 5)[:, 0], y[:, 0])
            state = observe(m, z, a[:, :3])
            goal = e(x[:, 8:9])[:, 0]
            torch.testing.assert_close(
                cost(m, state, goal, a[:, None, 3:])[:, 0],
                (y[:, -1] - goal).square().mean(-1),
            )
            second = reobserve(m, state, e(x[:, 4:]), a[:, 3:])
            if task == "push-t":
                act = cem(
                    m,
                    second,
                    goal,
                    torch.zeros(d),
                    torch.ones(d),
                    s,
                    n=4,
                    top=2,
                    iterations=2,
                    chunk=2,
                )
                assert act.shape == (2, 15, 2) and act.abs().max() <= 1
        print(task, params, "OK")
    e, t, m = build("two-room")
    a = torch.randn(2, 8, 10)
    p = sample_plan(2, 1, "cpu")[0]
    for tag in ["A0", "C1", "C2", "C3", "C4", "C5"]:
        m.zero_grad(set_to_none=True)
        loss = training_loss(
            e, t, m, x, a, x[:1, :5], a[:1, :5], torch.tensor([True]), p, tag
        )
        loss.backward()
        assert torch.isfinite(loss) and all(q.grad is None for q in t.parameters())
        for module in (e, m.make, m.compress, m.generator, m.gate):
            assert any(
                q.grad is not None and q.grad.abs().sum() > 0
                for q in module.parameters()
            )
        print(tag, "OK")
    with TemporaryDirectory() as temp:
        path = Path(temp)

        def save(name, x):
            np.save(path / name, x)

        rng = np.random.default_rng(42)
        save("frames", rng.integers(256, size=(45, 224, 224, 3), dtype=np.uint8))
        save("actions", rng.standard_normal((45, 2)).astype("f"))
        save("mean", np.zeros(2))
        save("std", np.ones(2))
        save("background", np.full((224, 224, 3), 128))
        save("anchors", np.array([[24, 1], [18, 0]]))
        cfg = SimpleNamespace(
            data=path,
            out=path / "a",
            task="push-t",
            device="cpu",
            epochs=1,
            batch=2,
            variant="A0",
            bf16=False,
            shuffle=False,
        )
        train(cfg)
        assert (cfg.out / "epoch-1.pt").is_file()
        core = Predictor()
        assert sum(p.numel() for p in core.parameters()) == 10791360
        save("z", rng.standard_normal((2, 7, 192)).astype("f"))
        save("u", rng.standard_normal((2, 6, 192)).astype("f"))
        cfg.out = path / "b"
        cfg.task = "shared"
        cfg.predictor = path / "init.pt"
        cfg.head = path / "head.pt"
        torch.save(core.state_dict(), cfg.predictor)
        nn = torch.nn
        head = nn.Sequential(
            nn.Linear(192, 2048), nn.BatchNorm1d(2048), nn.GELU(), nn.Linear(2048, 192)
        )
        torch.save(head.state_dict(), cfg.head)
        train(cfg)
        assert (cfg.out / "epoch-1.pt").is_file()
    print("Both trainers completed a synthetic CPU step.")


if __name__ == "__main__":
    main()
