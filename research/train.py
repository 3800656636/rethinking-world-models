"""Portable trainer over memory-mapped aligned windows or frozen embeddings."""

from argparse import ArgumentParser
from pathlib import Path
import math
import numpy as np
import torch
from .model import TASKS, build, sample_plan, training_loss
from .shared import Predictor, fine_tuning_loss


def load(root, key):
    return np.load(root / (key + ".npy"), mmap_mode="r", allow_pickle=False)


def train(cfg):
    device = torch.device(cfg.device)
    torch.manual_seed(3072)
    shared = cfg.task == "shared"
    data = cfg.data
    if shared:
        if not cfg.predictor or not cfg.head or cfg.variant != "A0":
            raise ValueError(
                "Shared mode requires --predictor and --head, without loss ablations."
            )
        core = Predictor().to(device)
        core.load_state_dict(
            torch.load(cfg.predictor, map_location=device, weights_only=True)
        )
        head = torch.nn.Sequential(
            torch.nn.Linear(192, 2048),
            torch.nn.BatchNorm1d(2048),
            torch.nn.GELU(),
            torch.nn.Linear(2048, 192),
        )
        head.load_state_dict(
            {
                k.removeprefix("net."): v
                for k, v in torch.load(
                    cfg.head, map_location="cpu", weights_only=True
                ).items()
            }
        )
        head.to(device).eval().requires_grad_(False)
        z, u = load(data, "z"), load(data, "u")
        assert len(z) == len(u)
        order = np.arange(len(z))
        opt = torch.optim.AdamW(core.parameters(), lr=5e-5, weight_decay=0.001)
    else:
        enc, target, core = build(cfg.task, device)
        stride, dim, _ = TASKS[cfg.task]
        frames, actions = load(data, "frames"), load(data, "actions")
        assert frames.shape[1:] == (224, 224, 3) and frames.dtype == np.uint8
        assert actions.shape[1:] == (dim,) and len(actions) == len(frames)
        anchors = load(data, "anchors")
        assert anchors.ndim == 2 and anchors.shape[1] == 2
        order = np.arange(len(anchors))
        background = torch.tensor(
            load(data, "background"), device=device, dtype=torch.float32
        )
        mean, std = load(data, "mean"), load(data, "std")
        if not (np.isfinite(std).all() and (std > 0).all()):
            raise ValueError("Invalid training standard deviation")
        opt = torch.optim.AdamW(
            [dict(params=core.parameters()), dict(params=enc.parameters())],
            lr=6e-4,
            weight_decay=0.02,
            betas=(0.9, 0.98),
        )

        def window(idx, plan):
            end, long = anchors[idx].astype(np.int64).T
            if (end < 3 * stride).any() or (end + 5 * stride >= len(frames)).any():
                raise IndexError("Window outside dataset")
            n = max(1, len(end) // 2)
            long = long[:n].astype(bool)
            origin = end[:n] - 5 * stride * long
            if (origin < 3 * stride).any():
                raise IndexError("Prefix outside dataset")

            def vision(i):
                return (
                    (torch.as_tensor(frames[i], device=device).float() - background)
                    / 48.0
                ).clamp(-5, 5)

            def command(i):
                v = (actions[i].astype(np.float32) - mean) / std
                if not np.isfinite(v).all():
                    raise ValueError("Invalid action within a window")
                return torch.as_tensor(v, device=device, dtype=torch.float32).reshape(
                    len(i), -1, stride * dim
                )

            movie = vision(end[:, None] + stride * np.arange(-3, 6))
            a = command(end[:, None] + np.arange(-3 * stride, 5 * stride))
            extra = vision(
                np.minimum(origin[:, None] + stride * np.arange(-3, 2), end[:n, None])
            )
            past = command(
                np.minimum(
                    origin[:, None] + np.arange(-3 * stride, 2 * stride),
                    end[:n, None] - 1,
                )
            )
            return training_loss(
                enc,
                target,
                core,
                movie,
                a,
                extra,
                past,
                torch.as_tensor(long, device=device),
                plan,
                cfg.variant,
            )

    batch = cfg.batch or (64 if shared else 128)
    if len(order) == 0 or batch < 2 or cfg.epochs < 1:
        raise ValueError("Check data, epochs and batch size")
    steps = math.ceil(len(order) / batch)
    if not shared:
        plans = sample_plan(batch, steps * cfg.epochs, device)
    rng = np.random.default_rng(3072)
    cfg.out.mkdir(parents=True, exist_ok=False)
    for epoch in range(cfg.epochs):
        if cfg.shuffle:
            rng.shuffle(order)
        for j, start in enumerate(range(0, len(order), batch), 1):
            idx = order[start : start + batch]
            if not shared:
                rate = (6e-4 * min(j / 150, 1) if epoch == 0 else 6e-5) * (
                    0.55 + 0.45 * math.cos(math.pi * j / steps)
                )
                opt.param_groups[0]["lr"] = rate
                opt.param_groups[1]["lr"] = rate * 0.15
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=cfg.bf16):
                if shared:
                    loss = fine_tuning_loss(
                        core,
                        head,
                        torch.as_tensor(z[idx], device=device).float(),
                        torch.as_tensor(u[idx], device=device).float(),
                    )
                else:
                    loss = window(idx, plans[epoch * steps + j - 1, : len(idx)])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [p for group in opt.param_groups for p in group["params"]],
                1.0,
                error_if_nonfinite=True,
            )
            opt.step()
            if not shared:
                with torch.no_grad():
                    for t, e in zip(target.parameters(), enc.parameters(), strict=True):
                        t.lerp_(e, 0.004)
            if j == 1 or j % 50 == 0 or j == steps:
                print(epoch + 1, j, float(loss.detach()), flush=True)
        record = {
            "epoch": epoch + 1,
            "task": cfg.task,
            "variant": cfg.variant,
            "core": core.state_dict(),
        }
        if not shared:
            record.update(online=enc.state_dict(), target=target.state_dict())
        torch.save(record, cfg.out / f"epoch-{epoch + 1}.pt")


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("task", choices=[*TASKS, "shared"])
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument(
        "--variant", choices=["A0", "C1", "C2", "C3", "C4", "C5"], default="A0"
    )
    p.add_argument("--batch", type=int)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--predictor", type=Path)
    p.add_argument("--head", type=Path)
    p.add_argument("--bf16", action="store_true")
    p.add_argument("--shuffle", action="store_true")
    train(p.parse_args())
