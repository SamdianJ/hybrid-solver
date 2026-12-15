"""Measure how much analytic free dynamics is already hidden by Hydroelastic collision."""

import argparse
import json
from unittest.mock import patch

import mujoco_warp as mjw
import numpy as np
import warp as wp

import realtime as rt
from flash_native import sync_model
from flash_overlap import flags
from flash_staged import Servo, bowl_constants, free


class Probe(rt.Trial):
    def capture(self, model, mode, mx):
        self.order = [
            "analytic",
            "collision",
            "ideal",
            "proposed",
            "analytic_only",
            "proposed_only",
            "repeat",
        ]
        if self.args.seed != 3:
            self.order[1:-1] = self.order[-2:0:-1]
        self.index = 0
        self.timers = []
        self.records = []
        self.models = [Servo(self.args.steps == 4) for _ in range(2)]
        build = rt.run_sharpa.pipeline
        start, finish = rt.start_dynamics, rt.finish_dynamics

        def pipeline(*args, **kwargs):
            self.parts = build(*args, **kwargs)
            self.constants = bowl_constants(sync_model(self.parts[1]))
            return self.parts

        def event():
            ev = wp.Event(enable_timing=True)
            self.timers.append(ev)
            wp.record_event(ev, external=True)

        def measure(m, d, stream):
            pipe, engine, contacts, _, s, t = self.parts
            state = s if self.index % 2 == 0 else t
            self.index += 1
            for name in self.order:
                event()
                if name == "repeat":
                    # This final analytic branch alone feeds the next solve.
                    start(m, d, stream)
                    return
                if name.startswith("analytic"):
                    start(m, d, stream)
                elif name != "collision":
                    with wp.ScopedStream(stream):
                        rt.forward.fwd_kinematics(m, d)
                        rt.smooth.crb(m, d)
                        if self.early is not None:
                            from tree_inertia import prepare

                            prepare(m, d, self.tree_schedule[0], self.early, free=False)
                        rt.smooth.transmission(m, d)
                        if name.startswith("proposed"):
                            net = self.models[int(name == "proposed_only")]
                            proposal = net.predict(d.qpos, d.qvel, d.ctrl, d.qfrc_applied)
                            wp.launch(
                                free, 62, inputs=[proposal, d.qpos, d.qvel, *self.constants, d.qacc_smooth]
                            )
                            mjw.mul_m(m, d, d.qfrc_smooth, d.qacc_smooth)
                if not name.endswith("_only"):
                    pipe.collide(state, contacts)
                    engine._convert_contacts_to_mjwarp(model, state, contacts)
                if name != "collision":
                    wp.wait_stream(stream)

        def join(m, d, stream, prefactor, paths=None):
            assert not prefactor
            wp.wait_stream(stream)
            event()
            finish(m, d, stream, prefactor, paths)

        with (
            patch.object(rt.run_sharpa, "pipeline", pipeline),
            patch.object(rt, "start_dynamics", measure),
            patch.object(rt, "finish_dynamics", join),
        ):
            return super().capture(model, mode, mx)

    def end(self):
        super().end()
        self.probe_collisions += self.args.steps * 4
        self.records.append(
            [
                1000 * wp.get_event_elapsed_time(a, b)
                for i, (a, b) in enumerate(zip(self.timers, self.timers[1:]))
                if (i + 1) % (len(self.order) + 1)
            ]
        )

    def report(self):
        us = np.array(self.records).reshape(-1, len(self.order))
        steps = self.args.steps
        assert self.index == steps and len(us) == steps * 4920 and np.isfinite(us).all() and us.min() > 0
        for net in self.models:
            assert net.step.numpy()[0] == len(us)
        path = rt.ROOT / "results/streams" / self.args.trial
        np.savez_compressed(path / "samples.npz", us=us, names=self.order)
        us = us[30 * steps :]
        ref = (us[:, 0] + us[:, -1]) * 0.5
        result = {"samples": len(us), "order": self.order, "steps": steps, "seed": self.args.seed}
        for j, key in enumerate(self.order):
            t = us[:, j]
            result[key] = {
                "mean_us": t.mean(),
                "p95_us": np.percentile(t, 95),
                "reference_minus_us": float((ref - t).mean()),
                "paired_speed": np.median(ref / t),
            }
        return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, choices=(4, 10), required=True)
    p.add_argument("--seed", type=int, default=3)
    p.add_argument("--baked", action="store_true")
    cfg = p.parse_args()
    wp.config.log_level = wp.LOG_WARNING
    wp.init()
    wp.set_device("cuda:0")
    tag = "budget_baked" if cfg.baked else "budget"
    label = f"{tag}_{cfg.steps}_{cfg.seed}"
    opts = flags(cfg.steps, True, cfg.baked)
    a = rt.parse_args([label, "bowls", "--seed", str(cfg.seed), *opts.split()])
    probe = Probe(a)
    with patch.object(rt, "Trial", return_value=probe), patch.object(rt, "OUT", rt.ROOT / "results/streams"):
        trial = rt.experiment(a)
    assert trial["valid"] and trial["steps"] == trial["collision_updates"] == cfg.steps * 4920
    stats = probe.report()
    stats.update(passed=trial["passed"], valid=trial["valid"])
    print(stats)
    (rt.ROOT / f"realtime/{label}.json").write_text(json.dumps(stats, indent=2) + "\n")
