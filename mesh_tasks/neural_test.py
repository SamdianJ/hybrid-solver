"""Verify fused Warm Start against CPU training features. No CUDA device required."""

import json
from hashlib import sha256
from types import SimpleNamespace

import numpy as np
import warp as wp

from neural_gate import GatedStart, folder
from neural_start import ADAPTIVE4_MODEL, BASE_MODEL, FROZEN, NeuralStart, ResidualStart


def check(steps=10, weights=BASE_MODEL):
    wp.init()
    wp.set_device("cpu")
    model = NeuralStart(steps, weights)
    residual = ResidualStart(steps)
    trace = weights.with_name("teacher.npz")
    if trace.is_file():
        with np.load(trace) as data:
            a, s, v, stats = (data[k] for k in ("accel", "smooth", "vel", "stats"))
        starts = (steps * i for i in (2, 421, 608, 1103, 2500, 3780, 4690))
    else:
        # No teacher is distributed. Exercise both sides of the row-jump guard.
        a, s, v = np.random.default_rng(3).standard_normal((3, 100, 87), dtype=np.float32)
        stats = np.full((100, 1), 60, dtype=np.int32)
        stats[48:66] = 90
        starts = (2 * steps,)
    d = SimpleNamespace(
        nefc=wp.zeros(1, dtype=int),
        qvel=wp.zeros((1, 87), dtype=float),
        qacc_smooth=wp.zeros((1, 87), dtype=float),
        qacc_warmstart=wp.zeros((1, 87), dtype=float),
    )
    with np.load(weights) as p:
        W = p["weights"][p["groups"]]
        bias = p["bias"][p["groups"]]
    errors = []
    for start in starts:
        model.tick.zero_()
        residual.tick.zero_()
        for t in range(start, start + 80):
            d.nefc.assign(stats[t, :1])
            d.qvel.assign(v[t : t + 1])
            d.qacc_smooth.assign(s[t : t + 1])
            d.qacc_warmstart.assign(a[t - 1 : t])
            residual(d)
            baseline = d.qacc_warmstart.numpy().copy()[0]
            d.qacc_warmstart.assign(a[t - 1 : t])
            model(d)
            y = d.qacc_warmstart.numpy()[0]
            if t < start + steps + 1 or abs(stats[t, 0] - stats[t - 1, 0]) > max(12, stats[t, 0] // 10):
                np.testing.assert_array_equal(y, a[t - 1])
                np.testing.assert_array_equal(baseline, a[t - 1])
                continue
            f = np.stack(
                [
                    a[t - 1],
                    a[t - 2],
                    a[t - steps],
                    a[t - steps - 1],
                    s[t] + (a[t - 1] - s[t - 1]),
                    s[t] + (a[t - steps] - s[t - steps]),
                    s[t - 1] + a[t - steps - 1] - s[t - steps - 1],
                ],
                axis=1,
            )
            np.testing.assert_array_equal(baseline, f[:, 5])
            scale = np.maximum(np.abs(f).max(1), 0.02)
            phase = (t - start) % steps
            x = np.column_stack(
                (
                    f / scale[:, None],
                    np.clip(v[t] * (steps * 200) / scale, -3, 3),
                    np.broadcast_to([phase / (steps - 1), phase == 0, phase == 1, 1.0], (87, 4)),
                )
            ).astype(np.float32)
            h = np.maximum(0.0, np.einsum("ijk,ik->ij", W[:, :, :12], x))
            pred = (bias + (W[:, :, 12] * h).sum(1)) * scale
            pred[:57] += f[:57, 5]
            expected = np.where(np.abs(pred) <= 2 * scale, pred, a[t - 1])
            errors.append(np.abs(y - expected) / scale)
    print("Maximum relative disagreement across", len(errors), "steps", np.max(errors))
    assert np.max(errors) < 1e-5


def check_gate(steps):
    model = GatedStart(steps)
    w, b = model.w.numpy(), model.b.numpy()
    d = SimpleNamespace(
        qacc_warmstart=wp.zeros((1, 87), dtype=float),
        qacc_smooth=wp.zeros((1, 87), dtype=float),
        nefc=wp.full(1, 30, dtype=int),
        nacon=wp.zeros(1, dtype=int),
    )
    trace = folder(steps) / "hydro.npz"
    if trace.is_file():
        with np.load(trace) as data:
            counts = data["stats"][:, 3]
    else:
        counts = np.resize([60, 60, 62, 80, 150, 150, 145, 70, 40, 40], 1000 // steps)
    for t in range(1000):
        # A unit ramp makes the two candidates easy to distinguish, 0 vs steps.
        d.qacc_smooth.fill_(float(t))
        d.qacc_warmstart.zero_()
        d.nacon.fill_(int(counts[t // steps]))
        model(d)
        phase, prev = t % steps, t // steps - 1
        expected = 0
        if prev >= 1:
            delta = (counts[prev] - counts[prev - 1]) / 10
            x = [phase / (steps - 1), phase == 0, phase == 1, counts[prev] / 200, delta, abs(delta), 1]
            score = b[0] + w[:, 7] @ np.maximum(w[:, :7] @ np.array(x, "f"), 0)
            expected = steps if score <= 0 else 0
        np.testing.assert_array_equal(d.qacc_warmstart.numpy(), expected)
    print("Selector matched NumPy on 1,000 steps at", steps, "substeps")


if __name__ == "__main__":
    check()
    check(4, ADAPTIVE4_MODEL)
    for steps in (10, 4):
        summary = json.loads((FROZEN / f"summary_{steps}.json").read_text())
        for name, expected in summary["sha256"].items():
            assert sha256((FROZEN / name).read_bytes()).hexdigest() == expected, name
        check_gate(steps)
