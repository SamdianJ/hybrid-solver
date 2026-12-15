"""Learn when to transport a contact correction, using measured iteration deltas."""

import argparse
import json

import numpy as np
import warp as wp

from neural_start import OUT, ResidualStart, weights_path


def folder(steps):
    return OUT / ("probe_3" if steps == 10 else "probe_3_s4_adaptive")


def train(steps):
    import torch

    torch.set_num_threads(1)
    torch.manual_seed(0)
    root = folder(steps)
    with np.load(root / "probe.npz") as p, np.load(root / "hydro.npz") as h:
        keep = p["steps"] >= 30 * steps
        ticks = p["steps"][keep]
        n = p["iterations"][keep]
        counts = h["stats"][:, 3]
    phase = ticks % steps
    # Counts at the end of the last two complete control cycles. Causal at every substep.
    at = ticks // steps - 1
    delta = (counts[at] - counts[at - 1]) / 10
    x = torch.FloatTensor(
        np.column_stack([phase / (steps - 1), phase == 0, phase == 1, counts[at] / 200, delta, np.abs(delta)])
    )
    y = torch.FloatTensor(n[:, 3] - n[:, 0])
    fit = ticks < 3600 * steps
    net = torch.nn.Sequential(torch.nn.Linear(6, 12), torch.nn.ReLU(), torch.nn.Linear(12, 1))
    opt = torch.optim.Adam(net.parameters(), lr=0.008)
    for _ in range(800):
        opt.zero_grad()
        loss = (net(x[fit])[:, 0] - y[fit]).square().mean()
        loss.backward()
        opt.step()
    with torch.no_grad():
        native = net(x)[:, 0].numpy() > 0
        weights = np.column_stack((net[0].weight.numpy(), net[0].bias.numpy(), net[2].weight.numpy().ravel()))
        np.savez(root / "gate.npz", weights=weights, bias=net[2].bias.numpy())
    summary = {}
    changed = np.abs(delta) >= 0.5
    for label, mask in [
        ("train", fit),
        ("held_out", ~fit),
        ("held_stable", ~fit & ~changed),
        ("held_changed", ~fit & changed),
    ]:
        summary[label] = {
            "steps": int(mask.sum()),
            "fraction_native": native[mask].mean(),
            "native": n[mask, 0].mean(),
            "residual": n[mask, 3].mean(),
            "gate": np.where(native, n[:, 0], n[:, 3])[mask].mean(),
            "oracle": np.minimum(n[mask, 0], n[mask, 3]).mean(),
        }
    print(summary)
    (root / "gate.json").write_text(json.dumps(summary, indent=2) + "\n")


@wp.kernel(enable_backward=False)
def select_start(
    warm: wp.array2d[float],
    smooth: wp.array2d[float],
    rows: wp.array[int],
    contacts: wp.array[int],
    correction: wp.array2d[float],
    last: wp.array[float],
    tick: wp.array[int],
    prev_rows: wp.array[int],
    hist: wp.array[wp.vec2],
    w: wp.array2d[float],
    b: wp.array[float],
):
    j = wp.tid()
    t = tick[j]
    steps = correction.shape[0]
    phase = t % steps
    tick[j] = t + 1
    correction[(t + steps - 1) % steps, j] = warm[0, j] - last[j]
    last[j] = smooth[0, j]
    jump = wp.abs(rows[0] - prev_rows[j])
    prev_rows[j] = rows[0]
    past = hist[j]
    if phase == steps - 1:
        hist[j] = wp.vec2(float(contacts[0]), past[0])
    if t < steps * 2 or jump > wp.max(12, rows[0] // 10):
        return
    delta = (past[0] - past[1]) * 0.1
    score = b[0]
    for k in range(wp.static(12)):
        h = (
            w[k, 0] * float(phase) / float(steps - 1)
            + w[k, 1] * float(phase == 0)
            + w[k, 2] * float(phase == 1)
            + w[k, 3] * past[0] / 200.0
            + w[k, 4] * delta
            + w[k, 5] * wp.abs(delta)
            + w[k, 6]
        )
        score += wp.max(0.0, h) * w[k, 7]
    value = smooth[0, j] + correction[phase, j]
    if score <= 0.0 and wp.isfinite(value):
        warm[0, j] = value


class GatedStart(ResidualStart):
    def __init__(self, steps):
        assert steps in (4, 10)
        super().__init__(steps)
        self.hist = wp.zeros(87, dtype=wp.vec2)
        with np.load(weights_path(folder(steps) / "gate.npz", steps)) as p:
            self.w, self.b = wp.array(p["weights"]), wp.array(p["bias"])

    def __call__(self, d):
        assert d.qacc_warmstart.shape == (1, 87)
        wp.launch(
            select_start,
            87,
            inputs=[
                d.qacc_warmstart,
                d.qacc_smooth,
                d.nefc,
                d.nacon,
                self.residual,
                self.last,
                self.tick,
                self.rows,
                self.hist,
                self.w,
                self.b,
            ],
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, choices=(4, 10), default=10)
    train(parser.parse_args().steps)
