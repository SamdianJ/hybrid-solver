"""One fused Warp kernel predicts MJWarp initial guesses, retaining its Newton solve."""

from pathlib import Path

import numpy as np
import warp as wp

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results/neural"
FROZEN = ROOT / "realtime/models/neural"


def weights_path(local, steps):
    """Local training outputs take precedence over the checked-in weights."""
    return local if local.is_file() else FROZEN / f"{local.stem}_{steps}.npz"


BASE_MODEL = weights_path(OUT / "teacher_3/model.npz", 10)
ADAPTIVE4_MODEL = weights_path(OUT / "teacher_3_s4_adaptive/model.npz", 4)


@wp.kernel(enable_backward=False)
def predict(
    steps: int,
    groups: wp.array[int],
    weights: wp.array3d[float],
    bias: wp.array[float],
    counts: wp.array[int],
    velocity: wp.array2d[float],
    smooth: wp.array2d[float],
    warm: wp.array2d[float],
    history: wp.array2d[wp.vec2],
    ticks: wp.array[int],
    previous_rows: wp.array[int],
    active: int,
    residual: wp.array2d[float],
):
    j = wp.tid()
    t = ticks[j]
    n = steps + 1
    slot = t % n
    # Each DOF owns its ring, avoiding a second launch for the shared cursor.
    prev = history[(slot + steps) % n, j]
    lag = history[(slot + 1) % n, j]
    lag_prev = history[slot, j]
    previous, current = warm[0, j], smooth[0, j]
    history[slot, j] = wp.vec2(previous, current)
    ticks[j] = t + 1
    rows = counts[0]
    jump = wp.abs(previous_rows[j] - rows)
    previous_rows[j] = rows
    residual[0, j] = previous
    if t < n or jump > wp.max(12, rows // 10) or j >= active:
        return
    a0 = previous
    a1 = prev[0]
    a2 = history[(slot + 2) % n, j][0]
    a3 = lag[0]
    a4 = current + (previous - prev[1])
    a5 = current + (a2 - lag[1])
    a6 = prev[1] + a3 - lag_prev[1]
    residual[0, j] = a5
    scale = wp.max(0.02, wp.max(wp.abs(a0), wp.abs(a1)))
    scale = wp.max(scale, wp.max(wp.abs(a2), wp.abs(a3)))
    scale = wp.max(scale, wp.max(wp.abs(a4), wp.max(wp.abs(a5), wp.abs(a6))))
    speed = wp.clamp(velocity[0, j] * float(steps) * 200.0 / scale, -3.0, 3.0)
    phase = t % steps
    x = float(phase) / float(steps - 1)
    first, second = float(phase == 0), float(phase == 1)
    g = groups[j]
    pred = bias[g]
    for h in range(wp.static(16)):
        a = (
            a0 * weights[g, h, 0]
            + a1 * weights[g, h, 1]
            + a2 * weights[g, h, 2]
            + a3 * weights[g, h, 3]
            + a4 * weights[g, h, 4]
            + a5 * weights[g, h, 5]
            + a6 * weights[g, h, 6]
        ) / scale
        a += (
            speed * weights[g, h, 7]
            + x * weights[g, h, 8]
            + first * weights[g, h, 9]
            + second * weights[g, h, 10]
            + weights[g, h, 11]
        )
        pred += wp.max(a, 0.0) * weights[g, h, 12]
    value = wp.where(j < 57, a5, 0.0) + pred * scale
    if wp.isfinite(value) and wp.abs(value) <= 2.0 * scale:
        warm[0, j] = value


class NeuralStart:
    """Create a fresh instance per trajectory before CUDA graph capture."""

    def __init__(self, steps=10, model=BASE_MODEL):
        assert steps >= 3
        if Path(model) == ADAPTIVE4_MODEL and steps != 4:
            raise ValueError("The adaptive four-step model requires steps=4")
        self.steps = steps
        with np.load(model) as weights:
            self.params = [wp.array(weights[k]) for k in ("groups", "weights", "bias")]
        self.history = wp.zeros((steps + 1, 87), dtype=wp.vec2)
        self.tick = wp.zeros(87, dtype=int)
        self.rows = wp.zeros(87, dtype=int)
        self.residual = wp.zeros((1, 87), dtype=float)

    def __call__(self, d, active=87):
        assert d.qacc_warmstart.shape == (1, 87)
        wp.launch(
            predict,
            87,
            inputs=[
                self.steps,
                *self.params,
                d.nefc,
                d.qvel,
                d.qacc_smooth,
                d.qacc_warmstart,
                self.history,
                self.tick,
                self.rows,
                active,
                self.residual,
            ],
        )


@wp.kernel(enable_backward=False)
def shift_residual(
    counts: wp.array[int],
    smooth: wp.array2d[float],
    warm: wp.array2d[float],
    residual: wp.array2d[float],
    last_smooth: wp.array[float],
    ticks: wp.array[int],
    previous_rows: wp.array[int],
):
    j = wp.tid()
    t = ticks[j]
    steps = residual.shape[0]
    previous = (t + steps - 1) % steps
    residual[previous, j] = warm[0, j] - last_smooth[j]
    current = smooth[0, j]
    last_smooth[j] = current
    rows = counts[0]
    jump = wp.abs(previous_rows[j] - rows)
    previous_rows[j] = rows
    ticks[j] = t + 1
    if t > steps and jump <= wp.max(12, rows // 10):
        guess = current + residual[t % steps, j]
        if wp.isfinite(guess):
            warm[0, j] = guess


class ResidualStart:
    """Analytic baseline. Transport the contact correction across one control interval."""

    def __init__(self, steps=10, nv=87):
        assert steps >= 2
        self.residual = wp.zeros((steps, nv), dtype=float)
        self.last = wp.zeros(nv, dtype=float)
        self.tick = wp.zeros(nv, dtype=int)
        self.rows = wp.zeros(nv, dtype=int)

    def __call__(self, d):
        nv = self.tick.shape[0]
        assert d.qacc_warmstart.shape == (1, nv)
        wp.launch(
            shift_residual,
            nv,
            inputs=[d.nefc, d.qacc_smooth, d.qacc_warmstart, self.residual, self.last, self.tick, self.rows],
        )


@wp.kernel(enable_backward=False)
def alternate_quiet(
    previous: wp.array2d[float],
    velocity: wp.array2d[float],
    guess: wp.array2d[float],
):
    # The free bowls occupy five consecutive six-DoF blocks after the robot.
    i = wp.tid()
    b = 57 + 6 * (i // 6)
    v = wp.vec3(velocity[0, b], velocity[0, b + 1], velocity[0, b + 2])
    w = wp.vec3(velocity[0, b + 3], velocity[0, b + 4], velocity[0, b + 5])
    if wp.length(v) + 0.07 * wp.length(w) < 0.006:
        guess[0, i + 57] = -previous[0, i + 57]


class AlternatingStart(ResidualStart):
    """Keep residual transport for moving bodies, flip the last acceleration on quiet bowls."""

    def __call__(self, d):
        assert self.tick.shape[0] == 87
        previous = wp.clone(d.qacc_warmstart)
        super().__call__(d)
        wp.launch(alternate_quiet, 30, inputs=[previous, d.qvel, d.qacc_warmstart])
