"""G1/Wuji FlashNeRD on two shared-state CUDA graphs with fresh contacts on every substep."""

import argparse
import json
from unittest.mock import patch

import mujoco_warp as mjw
import warp as wp

import realtime as rt
from flash_native import sync_model
from flash_run import OUT
from flash_staged import Servo, bowl_constants, detect_risk, free, select_solver


class Overlap(rt.Trial):
    def __init__(self, args):
        super().__init__(args)
        self.servo = Servo(args.steps == 4)
        self.state = wp.zeros(2, dtype=int)
        self.cooldown = self.state[:1]
        self.exact = wp.zeros(1, dtype=int)
        self.skip = self.skipped_last = False
        self.skipped = self.resumes = 0

    def capture(self, model, mode, mx):
        pipeline = rt.run_sharpa.pipeline

        def build(*args, **kwargs):
            parts = pipeline(*args, **kwargs)
            _, engine, self.contacts, _, _, _ = parts
            assert model.shape_count == 58 and model.shape_body.numpy()[52] < 0  # Table after both hands.
            m = sync_model(engine)
            self.constants = bowl_constants(m)
            # Only connect/weld constraints consume cvel/cdof_dot. Reject implicitfast
            # derivative branches reading cvel, ten_velocity, actuator_force or act_dot.
            w = engine.mjw_model
            assert not (m.neq or w.eq_connect_adr.size or w.eq_wld_adr.size or w.nflex)
            assert not (w.na or w.ntendon or w.has_fluid or w.sensor_rne_postconstraint)
            assert not (w.actuator_forcelimited.numpy().any() or w.actuator_dyntype.numpy().any())
            return parts

        with patch.object(rt.run_sharpa, "pipeline", build):
            *parts, cap = super().capture(model, mode, mx)
        self.physics, self.physics_stream = cap.graph, self.side
        self.solve = rt.solver.solve  # Includes the same gated or residual warm start in both graphs.
        with (
            patch.object(self, "prepared", self.early is not None),
            patch.object(rt.run_sharpa, "pipeline", return_value=parts),
            patch.object(rt, "start_dynamics", self.predict),
            patch.object(rt.solver, "solve", self.guarded_solve),
        ):
            return super().capture(model, mode, mx)

    def predict(self, m, d, stream):
        with wp.ScopedStream(stream):
            rt.forward.fwd_kinematics(m, d)
            rt.smooth.crb(m, d)
            if self.early is not None:
                from tree_inertia import prepare

                prepare(m, d, self.tree_schedule[0], self.early, free=False)
            rt.smooth.transmission(m, d)
            self.proposal = self.servo.predict(d.qpos, d.qvel, d.ctrl, d.qfrc_applied)

    def guarded_solve(self, m, d):
        # finish_dynamics has joined both the collision and prefactor streams.
        c = self.contacts
        wp.launch(
            detect_risk,
            c.rigid_contact_max,
            inputs=[
                c.rigid_contact_count,
                c.rigid_contact_shape0,
                c.rigid_contact_shape1,
                self.servo.x,
                self.proposal,
                self.dt,
                self.state,
            ],
        )
        wp.launch(select_solver, 1, inputs=[self.state, self.exact])

        def analytical():
            rt.forward.fwd_velocity(m, d)
            rt.forward.fwd_actuation(m, d)
            rt.forward.fwd_acceleration(m, d, factorize=True)

        def learned():
            wp.launch(free, 62, inputs=[self.proposal, d.qpos, d.qvel, *self.constants, d.qacc_smooth])
            mjw.mul_m(m, d, d.qfrc_smooth, d.qacc_smooth)

        wp.capture_if(self.exact, on_true=analytical, on_false=learned)
        self.solve(m, d)

    def reader(self, *args):
        read = rt.run_sharpa.make_reader(*args)

        def frame(tick):
            result = read(tick)
            self.skip = bool((result[2] < 52).any())  # Sorted lower shape IDs, before secondary reduction.
            return result

        return frame

    def launch(self, graph, events):
        assert self.repeats == 1 and not self.args.fine_release
        wp.record_event(events[0])
        if self.skip:
            wp.capture_launch(self.physics)
            self.skipped += self.args.steps
        else:
            if self.skipped_last:
                # The two attention spans (3, 2) need three genuine preceding inputs.
                # Restart the full risk hold as well, since skipped predictions were unobserved.
                self.cooldown.fill_(round(0.30 / self.dt) + 3)
                self.resumes += 1
            wp.capture_launch(graph)
        self.skipped_last = self.skip
        wp.record_event(events[1])


def flags(steps, preset, baked):
    if baked:
        if steps == 10:
            return "--baked"
        return (
            "--low-latency --early-implicit --bake-jacobian --parallel-export"
            " --branches --cone-threads 384 --fold-iterations"
        )
    if preset:
        return "--preset --steps 10" if steps == 10 else "--low-latency"
    initial = "--steps 10 --residual" if steps == 10 else "--steps 4 --neural gate --reduction adaptive"
    return (
        initial
        + " --batch --capacity 384 --broad explicit --hydro-routes --grid 32768"
        + " --tile32 --overlap --compact --prefactor --split-table --ls-threads 128"
    )


def run(args):
    label = "adaptive4" if args.steps == 4 else "full10"
    opts = flags(args.steps, args.preset, args.baked)
    config = rt.parse_args([label, "bowls", *opts.split(), "--seed", str(args.seed)])
    trial = Overlap(config)
    out = OUT / args.trial / "overlap"
    with (
        patch.object(rt, "Trial", return_value=trial),
        patch.object(rt, "OUT", out),
        patch.object(rt.run_bowls, "make_reader", trial.reader),
    ):
        result = rt.experiment(config, save_metrics=False)
    predicted = int(trial.servo.step.numpy()[0])
    fallback = int(trial.state.numpy()[1])
    steps = result["steps"]
    covered = (
        predicted + trial.skipped == steps == result["collision_updates"]
        and 0 < trial.resumes * 3 <= fallback < predicted
        and trial.skipped > 0
    )
    result.update(
        flash_model="servo4" if args.steps == 4 else "servo",
        inference_steps=predicted,
        skipped_inference_steps=trial.skipped,
        resumes=trial.resumes,
        analytical_steps=fallback + trial.skipped,
        learned_fraction=(predicted - fallback) / steps,
        valid=result["valid"] and covered,
        passed=result["passed"] and covered,
    )
    path = out / config.trial / "bowls" / "hydro" / str(args.seed) / "metrics.json"
    path.write_text(json.dumps(result, indent=2) + "\n")
    if not covered:
        raise RuntimeError("Inconsistent counts or inactive dual-graph branches")
    print("FlashNeRD", path, "learned fraction", result["learned_fraction"], "passed", result["passed"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("trial")
    p.add_argument("--steps", type=int, choices=(4, 10), required=True)
    p.add_argument("--seed", type=int, default=3)
    settings = p.add_mutually_exclusive_group()
    settings.add_argument(
        "--preset", action="store_true", help="Use the current accelerated physics settings"
    )
    settings.add_argument("--baked", action="store_true", help="Use the baked paths at 10 or 4 substeps")
    wp.config.log_level = wp.LOG_WARNING
    wp.init()
    wp.set_device("cuda:0")
    run(p.parse_args())
