"""Compare the one-second placement intervals from matched pre-release states."""

import argparse
import json
from unittest.mock import patch

import numpy as np
import warp as wp
from scipy.spatial.transform import Rotation

import rt_horizon as h

rt = h.rt
NATIVE = rt.preset("bowls", "hydro").replace("--residual", "") + " --steps 10"
CASES = {
    "reference": h.REFERENCE,
    "repeat": h.REFERENCE,
    "repeat2": h.REFERENCE,
    "repeat3": h.REFERENCE,
    "native": NATIVE,
    "reduce": NATIVE + " --reduction adaptive",
    "direct": h.OPTIONS["direct"],
    "gate": h.OPTIONS["gate"],
    "residual": h.OPTIONS["strict"],
    "both": h.OPTIONS["reduce"],
    "terms": "--keep-dt --contact-terms",
    "fold": "--keep-dt --fold-iterations",
    "stable": "--preset",
    "quick": "--low-latency",
}


class Release:
    batch = True

    def capture(self, model, mode, mx):
        self.tick = 0
        self.samples = []
        self.trials = [h.capture(key, model, mode, mx, flags=cfg) for key, cfg in CASES.items()]
        return self.trials[0].parts

    def prepare(self, *args):
        pass

    def begin(self):
        self.active = self.tick < 4800 and self.tick % 1200 >= 1000
        self.trials[0].force.zero_()

    def launch(self, graph, events):
        source = self.trials[0]
        if self.active:
            for other in self.trials[1:]:
                if self.tick % 1200 == 1000:
                    other.pose.assign(source.pose)
                    for name in ("qpos", "qvel", "qacc_warmstart", "time"):
                        wp.copy(getattr(other.data, name), getattr(source.data, name))
                    if other.guess:
                        for name in ("tick", "rows", "residual", "last", "hist", "history"):
                            buf = getattr(other.guess, name, None)
                            if buf is not None:
                                buf.zero_()
                other.force.zero_()
                wp.copy(other.ctrl.joint_target_q, source.ctrl.joint_target_q)
                wp.copy(other.ctrl.joint_f, source.ctrl.joint_f)
                other.launch(other.graph.graph, events)
        wp.record_event(events[0])
        wp.capture_launch(graph)
        wp.record_event(events[1])

    def end(self):
        if self.active:
            self.samples.append([t.pose.body_q.numpy()[-5:].copy() for t in self.trials])
        self.tick += 1


def compare(poses):
    assert poses.shape == (800, len(CASES), 5, 7) and np.isfinite(poses).all()
    base = poses[:, 0].astype(float)
    results = {}
    for i, name in enumerate(CASES):
        p = poses[:, i].astype(float)
        dist = np.linalg.norm(p[:, :, :3] - base[:, :, :3], axis=-1) * 1000
        a, b = (Rotation.from_quat(q[:, :, 3:].reshape(-1, 4)) for q in (base, p))
        diff = a.inv() * b
        angle = np.degrees(diff.magnitude()).reshape(-1, 5)
        tilt = np.degrees(np.arccos(np.clip(diff.apply([0, 0, 1])[:, 2], -1, 1))).reshape(-1, 5)
        curve = {}
        for ms in [5, 50, 250, 500, 750, 1000]:
            data = {}
            for metric, values in (("mm", dist), ("axis_deg", tilt), ("attitude_deg", angle)):
                # Bottom bowl and every bowl already carried, including this placement.
                errors = np.concatenate([values[k * 200 + ms // 5 - 1, : k + 2] for k in range(4)])
                data[metric] = {"rms": np.sqrt(np.mean(errors**2)), "max": errors.max()}
            curve[str(ms)] = data
        results[name] = curve
    return results


def run(seed, group="", replicate=None):
    name = f"release_{group}{seed}"
    if replicate is not None:
        name += f"_r{replicate}"
    out = rt.ROOT / "results/streams" / name
    probe = Release()
    with patch.object(rt.run_bowls, "OUT", out), patch.object(rt.run_bowls, "capture", probe.capture):
        rt.run_bowls.run("hydro", 4, False, seed, profile=probe)
    poses = np.asarray(probe.samples)
    metrics = compare(poses)
    for i, trial in enumerate(probe.trials):
        n, raw, used, rows, _, _, overflow, it = trial.counters.numpy()
        assert int(trial.generation.numpy()[0]) - trial.initial_generation == n
        assert n == trial.args.steps * (4920 if not i else 800)
        assert not overflow and it < 30 and rows < trial.data.njmax and max(raw, used) < trial.max_contacts
        assert np.all(trial.hydro_peaks.numpy() <= trial.limits)
        if trial.guess:
            assert (trial.guess.tick.numpy() == 200 * trial.args.steps).all()
    path = next(out.glob("hydro*.npz"))
    with np.load(path) as trace:
        indexes = np.concatenate([np.arange(1001, 1201) + k * 1200 for k in range(4)])
        np.testing.assert_array_equal(poses[:, 0], trace["body"][indexes, -5:])
    np.savez_compressed(out / "samples.npz", names=list(CASES), poses=poses)
    passed = rt.check_bowls.assess(rt.check_bowls.scene(), path)["passed"]
    report = {"seed": seed, "reference_passed": passed, "settings": CASES, "errors": metrics}
    if replicate is not None:
        report["replicate"] = replicate
    (rt.ROOT / f"realtime/{name}.json").write_text(json.dumps(report, indent=2) + "\n")
    print(name, passed, {k: round(v["1000"]["mm"]["rms"], 4) for k, v in metrics.items()})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=3)
    p.add_argument(
        "--replicate", type=int, help="Save an independent repeat without overwriting the first"
    )
    groups = p.add_mutually_exclusive_group()
    groups.add_argument("--baked", action="store_true")
    groups.add_argument("--cache-patches", action="store_true")
    args = p.parse_args()
    group = ""
    if args.cache_patches:
        group = "patches_"
        options = h.patch_cases()
        CASES = {k: CASES[k] for k in ("reference", "repeat", "repeat2", "repeat3")}
        CASES.update(options)
    if args.baked:
        group = "baked_"
        options = h.baked_cases(h.REFERENCE, True)
        CASES = {k: CASES[k] for k in ("reference", "repeat", "repeat2", "repeat3")}
        CASES.update(
            {
                k: options[k]
                for k in ("terms", "fold", "baked", "gate", "residual", "mix", "eight", "nine", "fast")
            }
        )
    wp.config.log_level = wp.LOG_WARNING
    wp.init()
    wp.set_device("cuda:0")
    run(args.seed, group, args.replicate)
