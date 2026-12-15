"""Benchmark alternative warm starts on shared MJWarp state and constraint inputs."""

import argparse
import json
from unittest.mock import patch

import numpy as np
import warp as wp
from mujoco_warp._src import solver

import run_bowls
from check_bowls import assess, scene
from neural_capture import pipeline
from neural_start import ADAPTIVE4_MODEL, BASE_MODEL, OUT, NeuralStart

MODES = ("native", "neural", "robot", "residual", "repeat")


class Probe:
    def __init__(self, adaptive4=False):
        self.period = 4 if adaptive4 else 10
        self.model = NeuralStart(self.period, ADAPTIVE4_MODEL if adaptive4 else BASE_MODEL)
        self.original = solver.solve
        self.sampling = False
        self.events = []
        self.records = []
        self.data = []
        self.tick = 0
        self.steps = []

    def mark(self):
        self.events.append(wp.Event(enable_timing=True))
        wp.record_event(self.events[-1], external=True)

    def solve(self, m, d):
        if not self.sampling:
            self.model(d, active=0)
            self.original(m, d)
            return
        native = wp.clone(d.qacc_warmstart)
        self.mark()
        self.model(d)
        self.mark()
        neural = wp.clone(d.qacc_warmstart)
        for mode in MODES:
            wp.copy(d.qacc_warmstart, native)
            if mode == "neural":
                wp.copy(d.qacc_warmstart, neural)
            elif mode == "robot":
                wp.copy(d.qacc_warmstart, neural, count=57)
            elif mode == "residual":
                wp.copy(d.qacc_warmstart, self.model.residual)
            self.mark()
            self.original(m, d)
            self.mark()
            self.records.append((wp.clone(d.solver_niter), wp.clone(d.qacc)))
        # The final repeat uses the unmodified warm start and advances the baseline only.

    def prepare(self, pipe, engine, contacts, ctrl, s, t):
        self.sampling = True
        with wp.ScopedCapture() as cap:
            for src, dst in ((s, t), (t, s)):
                src.clear_forces()
                pipe.collide(src, contacts)
                engine.step(src, dst, ctrl, contacts, run_bowls.DT)
        self.graph = cap.graph
        self.sampling = False

    def begin(self):
        pass

    def launch(self, graph, events):
        selected = self.tick // 6 % (self.period // 2) if self.tick % 6 == 0 else -1
        wp.record_event(events[0])
        for i in range(self.period // 2):
            if i == selected:
                first = self.tick * self.period + 2 * i
                self.steps.extend([first, first + 1])
            wp.capture_launch(self.graph if i == selected else graph)
        wp.record_event(events[1])

    def end(self):
        if self.tick % 6 == 0:
            times = [
                wp.get_event_elapsed_time(a, b) * 1000 for a, b in zip(self.events[::2], self.events[1::2])
            ]
            iters = [int(n.numpy()[0]) for n, _ in self.records]
            accel = [a.numpy()[0] for _, a in self.records]
            self.data.append((times, iters, accel))
        self.tick += 1


def summarize(path, period=10):
    with np.load(path / "probe.npz") as z:
        keep = z["steps"] >= 30 * period
        phase = z["steps"][keep] % period
        times, iterations, accel = [z[k][keep] for k in ("us", "iterations", "accel")]
        assert np.isfinite(accel).all() and np.isfinite(times).all()
    result = {"samples": len(times), "inference_us": times[:, 0].mean()}
    for i, mode in enumerate(MODES):
        delta = iterations[:, i] - iterations[:, 0]
        diff = accel[:, i] - accel[:, 0]
        result[mode] = {
            "mean_niter": iterations[:, i].mean(),
            "fewer": int((delta < 0).sum()),
            "more": int((delta > 0).sum()),
            "mean_solve_us": times[:, i + 1].mean(),
            "p95_solve_us": np.percentile(times[:, i + 1], 95),
            "accel_rms": float(np.sqrt(np.mean(diff**2))),
            "accel_peak": float(np.abs(diff).max()),
            "per_phase_niter": [iterations[phase == j, i].mean() for j in range(period)],
        }
    result["passed"] = assess(scene(), next(path.glob("hydro*.npz")))["passed"]
    print(result)
    (path / "summary.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=3)
    p.add_argument("--adaptive4", action="store_true")
    args = p.parse_args()
    wp.config.log_level = wp.LOG_WARNING
    wp.init()
    wp.set_device("cuda:0")
    suffix = "_s4_adaptive" if args.adaptive4 else ""
    run_bowls.OUT = OUT / f"probe_{args.seed}{suffix}"
    probe = Probe(args.adaptive4)
    with pipeline(probe.period, args.adaptive4), patch.object(solver, "solve", probe.solve):
        run_bowls.run("hydro", 4, False, args.seed, profile=probe)
    assert (probe.model.tick.numpy() == 4920 * probe.period).all()
    elapsed, iters, accel = map(np.asarray, zip(*probe.data))
    np.savez_compressed(
        run_bowls.OUT / "probe.npz",
        steps=probe.steps,
        modes=MODES,
        us=elapsed.reshape(-1, len(MODES) + 1),
        iterations=iters.reshape(-1, len(MODES)),
        accel=accel.reshape(-1, len(MODES), 87),
    )
    summarize(run_bowls.OUT, probe.period)
