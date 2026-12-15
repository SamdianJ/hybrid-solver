"""Re-anchor every Sharpa variant at the same state and apply the same 5 ms commands."""

import argparse
import json
from contextlib import ExitStack
from unittest.mock import patch

import numpy as np
import warp as wp

import rt_horizon as h
from profile_summary import phases
from rt_horizon import rt


class ThreadProbe(h.Probe):
    def __init__(self, task, baked):
        self.task = task
        self.baked = baked
        self.samples = []
        self.clocks = []

    def capture(self, model, mode, mx):
        ref = (
            "--batch --resident "
            + {
                "hydro": "--capacity 160 --broad explicit --hydro-routes --compact-hydro --grid 32768",
                "convex": "--capacity 192 --broad nxn --swept",
                "sdf": "--capacity 160 --broad explicit --compact",
            }[mode]
        )
        cases = {"reference": ref, "repeat": ref, "keep": "--keep-dt", "terms": "--keep-dt --contact-terms"}
        if rt.parse_args(["preset", self.task, "--mode", mode, "--preset"]).steps != 10:
            cases["balanced"] = "--preset"
        cases["quick"] = "--low-latency"
        if self.baked:
            cases = h.baked_cases(ref, False)
        self.trials = [h.capture(k, model, mode, mx, self.task, v) for k, v in cases.items()]
        return self.trials[0].parts

    def end(self):
        self.clocks.append([t.data.time.numpy()[0] for t in self.trials])
        self.samples.append([np.r_[t.pose.joint_q.numpy(), t.force.numpy()] for t in self.trials])
        if len(self.samples) > 1:
            for t in self.trials:
                if t.guess:
                    np.testing.assert_allclose(t.guess.residual.numpy()[-1], self.incoming, atol=1e-7)


def errors(task, q, force):
    if task == "l1":
        pos = q[:, :, -2:-1] * 1000
        yaw = q[:, :, -1]
        end = 30
    else:
        from check_l2 import measures

        p, angle, _ = zip(*(measures(a[:, None, -7:]) for a in q.transpose(1, 0, 2)), strict=True)
        pos = np.stack(p, axis=1)
        yaw = np.stack(angle, axis=1)
        end = 32
    delta = force - force[:, :1]
    return {
        "center_mm": np.linalg.norm(pos - pos[:, :1], axis=2),
        "yaw_deg": np.abs(np.rad2deg(yaw - yaw[:, :1])),
        "force_n": np.linalg.norm(delta[:, :, 29:end], axis=2),
        "torque_nm": np.linalg.norm(delta[:, :, end:], axis=2),
        "finger_nm": np.sqrt((delta[:, :, 7:29] ** 2).mean(2)),
    }


def run(task, mode, baked=False):
    module, checker = rt.TASKS[task]
    probe = ThreadProbe(task, baked)
    name = f"thread_baked_{task}_{mode}" if baked else f"thread_{task}_{mode}"
    out = rt.ROOT / "results/streams" / name
    out.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        stack.enter_context(patch.object(module, "OUT", out))
        stack.enter_context(patch.object(module, "capture", probe.capture))
        if mode == "convex":
            import convex_support
            import convex_threads
            import meshbench

            stack.enter_context(patch.object(meshbench, "shapes", convex_threads.shapes))
            stack.enter_context(patch.object(module, "robot", convex_support.robot))
        if task == "l1":
            module.run(mode, 14, False, profile=probe)
        else:
            module.run(mode, 14, False, False, profile=probe)
    tr = out / (mode + ".npz")
    n = len(probe.samples)
    info = {"intervals": n, "reference_passed": checker.assess(checker.scene(), tr)["passed"]}
    samples = np.asarray(probe.samples)
    nq = 31 if task == "l1" else 36
    q, force = samples[:, :, :nq], samples[:, :, nq:]
    assert np.isfinite(samples).all() and force.shape[-1] == (31 if task == "l1" else 35)
    with np.load(tr) as a:
        np.testing.assert_array_equal(q[:, 0], a["joint"][1:])
    names = [t.args.trial for t in probe.trials]
    clocks = np.asarray(probe.clocks)
    steps = [t.args.steps for t in probe.trials]
    np.savez_compressed(out / "samples.npz", names=names, steps=steps, q=q, force=force, clocks=clocks)
    metrics = errors(task, q.astype(float), force.astype(float))
    for j, t in enumerate(probe.trials):
        count, raw, used, rows, _, _, overflow, peak = t.counters.numpy()
        assert count == steps[j] * n == int(t.generation.numpy()[0]) - t.initial_generation
        assert max(raw, used) < t.max_contacts and rows < t.data.njmax and not overflow and peak < 30
        if mode == "hydro":
            assert np.all(t.hydro_peaks.numpy() <= t.limits)
        if mode == "sdf":
            assert np.all(t.sdf_peaks.numpy() <= t.sdf_limits)
        if hasattr(t, "certify"):
            assert t.certify.report()["valid"]
        expected = np.r_[np.float32(0), clocks[:-1, 0]]
        for _ in range(steps[j]):
            expected += np.float32(rt.PERIOD / steps[j])
        np.testing.assert_array_equal(expected, clocks[:, j])
        stats = {"steps": int(count), "dt_ms": 5 / steps[j], "peak_iterations": int(peak)}
        for phase, mask in phases(task, np.arange(n)):
            stats[phase] = {k: float(np.mean(v[mask, j] ** 2) ** 0.5) for k, v in metrics.items()}
        stats["peak"] = {k: float(v[:, j].max()) for k, v in metrics.items()}
        info[names[j]] = stats
    (rt.ROOT / f"realtime/{name}.json").write_text(json.dumps(info, indent=2, allow_nan=False) + "\n")
    print(info)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=["l1", "l2"])
    p.add_argument("mode", choices=["sdf", "convex", "hydro"])
    p.add_argument("--baked", action="store_true")
    args = p.parse_args()
    wp.config.log_level = wp.LOG_WARNING
    wp.init()
    wp.set_device("cuda:0")
    run(args.task, args.mode, args.baked)
