"""Fit small per-DOF warm starts with CPU PyTorch, export a single fused Warp layer."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

OUT = Path(__file__).resolve().parent / "results/neural"
GROUPS = {
    "arm": np.r_[0:10, 30:37],
    "thumb": np.r_[10:14, 37:41],
    "finger": np.r_[14:30, 41:57],
    "bowl_linear": np.arange(57, 87).reshape(-1, 6)[:, :3].ravel(),
    "bowl_angular": np.arange(57, 87).reshape(-1, 6)[:, 3:].ravel(),
}


def features(accel, smooth, vel, steps, is_bowl):
    """All features at step t use solved values up to t-1 only."""
    t = np.arange(steps + 1, len(accel))
    phase = t % steps
    previous, lag = accel[t - 1], accel[t - steps]
    current = smooth[t]
    previous_residual = previous - smooth[t - 1]
    lag_residual = lag - smooth[t - steps]
    estimators = np.stack(
        [
            previous,
            accel[t - 2],
            lag,
            accel[t - steps - 1],
            current + previous_residual,
            current + lag_residual,
            smooth[t - 1] + accel[t - steps - 1] - smooth[t - steps - 1],
        ],
        axis=-1,
    )
    scale = np.maximum(0.02, np.abs(estimators).max(axis=-1))
    # Velocity over one step is especially informative for resting contacts.
    speed = np.clip(vel[t] * (steps / 0.005) / scale, -3, 3)
    # Only estimate the correction on the free-motion branch.
    origin = np.zeros_like(previous) if is_bowl else estimators[..., 5]
    x = np.concatenate(
        [
            estimators / scale[..., None],
            speed[..., None],
            np.broadcast_to(
                np.stack([phase / (steps - 1), phase == 0, phase == 1], axis=-1)[:, None], (*scale.shape, 3)
            ),
        ],
        axis=-1,
    ).astype("f")
    return t, x, scale, origin


def fit(x, y, split, updates, seed):
    torch.manual_seed(seed)
    net = torch.nn.Sequential(torch.nn.Linear(x.shape[-1], 16), torch.nn.ReLU(), torch.nn.Linear(16, 1))
    train = torch.from_numpy(x[:split].reshape(-1, x.shape[-1]))
    target = torch.from_numpy(y[:split].ravel())
    optimizer = torch.optim.Adam(net.parameters(), lr=0.006)
    for i in range(updates):
        if i == updates * 3 // 4:
            optimizer.param_groups[0]["lr"] = 0.001
        rows = torch.randint(len(train), (768,))
        delta = net(train[rows])[:, 0] - target[rows]
        loss = torch.sqrt(delta.square() + 1e-5).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        pred = net(torch.from_numpy(x[split:]))[..., 0].numpy()
        weights = np.column_stack([net[0].weight.numpy(), net[0].bias.numpy(), net[2].weight.numpy().ravel()])
        return pred, weights, float(net[2].bias)


def train(seed=3, steps=10, updates=4000, adaptive=False):
    torch.set_num_threads(1)
    suffix = (f"_s{steps}" if steps != 10 else "") + ("_adaptive" if adaptive else "")
    root = OUT / f"teacher_{seed}{suffix}"
    with np.load(root / "teacher.npz") as teacher:
        accel, smooth, vel, warm, stats = [teacher[k] for k in ("accel", "smooth", "vel", "warm", "stats")]
    np.testing.assert_array_equal(warm[1:], accel[:-1])
    assert accel.shape == (4920 * steps, 87)
    assert np.array_equal(np.sort(np.concatenate(list(GROUPS.values()))), np.arange(87))
    group = np.empty(87, dtype=np.int32)
    weights, biases, report = [], [], {}
    for g, (name, ids) in enumerate(GROUPS.items()):
        group[ids] = g
        t, x, scale, origin = features(accel[:, ids], smooth[:, ids], vel[:, ids], steps, g >= 3)
        split = int(np.searchsorted(t, 3600 * steps))
        target = accel[t[:, None], ids]
        pred, w, b = fit(x, (target - origin) / scale, split, updates, 42 + g)
        weights.append(w)
        biases.append(b)
        prediction = origin[split:] + pred * scale[split:]
        idx = t[split:]
        fallback = np.abs(stats[idx, 0] - stats[idx - 1, 0]) > np.maximum(12, stats[idx, 0] // 10)
        overflow = (~np.isfinite(prediction)) | (np.abs(prediction) > 2 * scale[split:])
        native = warm[idx[:, None], ids]
        prediction = np.where(fallback[:, None] | overflow, native, prediction)
        residual = smooth[idx[:, None], ids] + (
            accel[idx[:, None] - steps, ids] - smooth[idx[:, None] - steps, ids]
        )
        valid = idx < 4800 * steps
        report[name] = {}
        for method, estimate in {
            "native": native,
            "period": accel[idx[:, None] - steps, ids],
            "smooth_residual": residual,
            "guarded_residual": np.where(fallback[:, None], native, residual),
            "neural": prediction,
        }.items():
            e = np.abs(estimate - target[split:])[valid].astype(float)
            report[name][method] = {
                "mae": e.mean(),
                "rmse": np.sqrt(np.mean(e**2)),
                "p95": np.percentile(e, 95),
            }
        print(name, {k: round(v["mae"], 5) for k, v in report[name].items()})
    np.savez(root / "model.npz", groups=group, weights=np.stack(weights), bias=np.array(biases, "f"))
    (root / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=3)
    p.add_argument("--steps", type=int, default=10)
    p.add_argument("--updates", type=int, default=4000)
    p.add_argument("--adaptive", action="store_true")
    train(**vars(p.parse_args()))
