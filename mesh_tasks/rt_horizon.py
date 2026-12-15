"""Compare bowl motion and mean constraint force over equal 5 ms control intervals."""

import argparse
import json
from contextlib import ExitStack
from unittest.mock import patch

import numpy as np
import warp as wp

import realtime as rt
from adaptive_contact import reduced_conversion
from flash_overlap import Overlap
from neural_gate import GatedStart
from neural_start import AlternatingStart, NeuralStart, ResidualStart

REFERENCE = (
    "--batch --resident --capacity 384 --broad explicit --hydro-routes --compact --compact-hydro --grid 32768"
)
OPTIONS = {
    "reference": REFERENCE,
    "repeat": REFERENCE,
    "strict": "--preset --steps 10",
    "branches": "--preset --steps 10 --branches",
    "branch_reduce": "--preset --steps 10 --branches --reduction adaptive",
    "branch_quiet": "--preset --steps 10 --branches --alternate-warm",
    "cone": "--preset --steps 10 --branches --cone-threads 384",
    "cone_reduce": "--preset --steps 10 --branches --cone-threads 384 --reduction adaptive",
    "cone_quiet": "--preset --steps 10 --branches --cone-threads 384 --alternate-warm",
    "direct": "--preset --steps 10 --neural base",
    "gate": "--preset --steps 10 --neural gate",
    "flash10": "--preset --steps 10",
    "flash4": "--preset --steps 4 --reduction adaptive --neural gate",
    "seven": "--preset --steps 7",
    "reduce": "--preset --steps 10 --reduction adaptive",
    "alternating": "--preset --steps 10 --alternate-warm",
    "loose": "--preset --steps 10 --tolerance 1e-5",
    "loose_reduce": "--preset --steps 10 --tolerance 1e-5 --reduction adaptive",
    "recommended": "--preset",
    "large": "--preset --steps 4",
    "latency": "--preset --steps 4 --reduction adaptive --neural gate",
    "nine": "--preset --steps 9",
    "eight": "--preset --steps 8",
    "coarse": "--preset --steps 5",
    "scheduled": "--preset --steps 5 --fine-release",
    "motion": "--preset --steps 5 --fine-release motion",
    "motion_reduce": "--preset --steps 5 --fine-release motion --reduction adaptive",
}


def baked_cases(reference, hydro):
    cases = {
        "reference": reference,
        "repeat": reference,
        "terms": "--keep-dt --contact-terms",
        "baked": "--baked",
    }
    if hydro:
        fold = "--keep-dt --fold-iterations"
        flags = "--early-implicit --parallel-export --bake-jacobian --branches --cone-threads 384 --fold-iterations"
        base = rt.preset("bowls", "hydro").replace("--residual", "") + " --steps 10 " + flags
        fast = "--low-latency " + flags
        cases.update(
            fold=fold,
            jac=fold + " --bake-jacobian",
            early=fold + " --early-implicit",
            export=fold + " --parallel-export",
            native=base,
            reduce=base + " --reduction adaptive",
            direct=base + " --neural base",
            gate=base + " --neural gate",
            residual=base + " --residual",
            mix=base + " --reduction adaptive --alternate-warm",
            eight="--preset --steps 8 --alternate-warm " + flags,
            nine="--preset --steps 9 --alternate-warm " + flags,
            fast=fast,
            flash10="--baked",
            flash4=fast,
        )
    return cases


def patch_cases():
    baked = baked_cases(REFERENCE, True)
    cases = {k: baked[k] for k in ("reference", "repeat", "baked", "mix")}
    cases["patch"] = baked["baked"] + " --cache-patches"
    cases["patch_mix"] = baked["mix"] + " --cache-patches"
    for k in ("nine", "eight"):
        cases[k] = baked[k]
        cases["patch_" + k] = baked[k] + " --cache-patches"
    return cases


@wp.kernel
def add_force(qfrc: wp.array2d[float], n: int, force: wp.array[float]):
    j = wp.tid()
    force[j] += qfrc[0, j] / float(n)


@wp.kernel
def align_history(history: wp.array2d[wp.vec2], slot: int, smooth: wp.array2d[float]):
    j = wp.tid()
    history[slot, j] = wp.vec2(history[slot, j][0], smooth[0, j])


def capture(name, model, mode, mx, task="bowls", flags=None):
    nv = model.joint_dof_count
    opts = OPTIONS[name] if flags is None else flags
    a = rt.parse_args([name, task, "--mode", mode, *opts.split()])
    if name == "coarse":
        a.residual = False  # Same native warm start as the two variable-step branches.
    trial = Overlap(a) if name.startswith("flash") else rt.Trial(a)
    trial.force = wp.zeros(nv, dtype=float)
    trial.guess = None
    if a.neural:
        trial.guess = (GatedStart if a.neural == "gate" else NeuralStart)(a.steps)
    elif a.residual:
        trial.guess = AlternatingStart(a.steps) if a.alternate_warm else ResidualStart(a.steps, nv)
    original = rt.solver.solve

    def solve(m, d):
        if trial.guess:
            trial.guess(d)
        original(m, d)
        wp.launch(add_force, nv, inputs=[d.qfrc_constraint, a.steps, trial.force])

    with ExitStack() as stack:
        stack.enter_context(patch.object(rt.solver, "solve", solve))
        if a.reduction == "adaptive":
            cls = rt.nt.solvers.SolverMuJoCo
            trial.reducer = reduced_conversion(cls._convert_contacts_to_mjwarp)
            stack.enter_context(patch.object(cls, "_convert_contacts_to_mjwarp", trial.reducer))
        trial.parts = trial.capture(model, mode, mx)
    assert trial.repeats == 1 and a.resident
    _, engine, _, trial.ctrl, trial.pose, _, trial.graph = trial.parts
    np.testing.assert_array_equal(engine.mjc_dof_to_newton_dof.numpy()[0], np.arange(nv))
    np.testing.assert_allclose(trial.timestep.numpy(), trial.dt)
    return trial


class Probe:
    batch = True

    def capture(self, model, mode, mx):
        self.samples = []
        self.clocks = []
        self.joints = []
        self.mass = model.body_mass.numpy()[-5:].copy()
        self.trials = [capture(name, model, mode, mx) for name in OPTIONS]
        self.observe_bowls = rt.Impact()
        for trial in self.trials:
            if trial.observe_bowls is not None:
                trial.observe_bowls = self.observe_bowls
        return self.trials[0].parts

    def prepare(self, *args):
        pass

    def begin(self):
        for trial in self.trials:
            trial.force.zero_()

    def launch(self, graph, events):
        source = self.trials[0]
        if self.samples:
            warm = source.data.qacc_warmstart.numpy()[0]
            self.incoming_smooth = source.data.qacc_smooth.numpy()[0]
            self.incoming = warm - self.incoming_smooth
        for other in self.trials[1:]:
            # Re-anchor all mechanical states and the incoming native warm start.
            # The final incoming residual must use the same branch for both terms.
            other.pose.assign(source.pose)
            for name in ("qpos", "qvel", "qacc_warmstart", "time"):
                wp.copy(getattr(other.data, name), getattr(source.data, name))
            if isinstance(other.guess, NeuralStart):
                self.slot = (len(self.samples) * other.args.steps - 1) % (other.args.steps + 1)
                wp.launch(align_history, 87, inputs=[other.guess.history, self.slot, source.data.qacc_smooth])
            elif other.guess:
                wp.copy(other.guess.last, source.data.qacc_smooth.flatten())
            wp.copy(other.ctrl.joint_target_q, source.ctrl.joint_target_q)
            wp.copy(other.ctrl.joint_f, source.ctrl.joint_f)
            other.ticks = len(self.samples)
            other.launch(other.graph.graph, events)
        wp.record_event(events[0])
        wp.capture_launch(graph)
        wp.record_event(events[1])

    def end(self):
        self.clocks.append([t.data.time.numpy()[0] for t in self.trials])
        bodies, joints = [], []
        for trial in self.trials:
            if self.samples and isinstance(trial.guess, NeuralStart):
                np.testing.assert_array_equal(
                    trial.guess.history.numpy()[self.slot, :, 1], self.incoming_smooth
                )
            elif self.samples and trial.guess:
                np.testing.assert_allclose(trial.guess.residual.numpy()[-1], self.incoming, atol=1e-7)
            if isinstance(trial, Overlap):
                c = trial.contacts
                count = c.rigid_contact_count.numpy()[0]
                left, right = c.rigid_contact_shape0.numpy()[:count], c.rigid_contact_shape1.numpy()[:count]
                trial.skip = bool((np.minimum(left, right) < 52).any())
            forces = trial.force.numpy() / trial.rate
            pos = trial.pose.body_q.numpy()[-5:, :3]
            vel = trial.pose.body_qd.numpy()[-5:]
            bodies.append(np.column_stack((pos, vel, forces[57:].reshape(5, 6)[:, :3])))
            joints.append(np.stack((trial.data.qpos.numpy()[0, :57], forces[:57])))
        self.samples.append(bodies)
        self.joints.append(joints)


def report(probe, out):
    values = np.array(probe.samples)
    assert values.shape == (4920, len(OPTIONS), 5, 12) and np.isfinite(values).all()
    joints = np.asarray(probe.joints)
    assert joints.shape == (len(values), len(OPTIONS), 2, 57) and np.isfinite(joints).all()
    fingers = np.r_[10:30, 37:57]
    steps = np.arange(len(values))
    release = (steps % 1200 >= 1060) & (steps % 1200 < 1160)
    substeps = np.stack([np.full(len(values), t.args.steps) * (t.rates or 1) for t in probe.trials], axis=1)
    clocks = np.asarray(probe.clocks)
    start = np.r_[np.float32(0), clocks[:-1, 0]]
    expected = np.broadcast_to(start[:, None], clocks.shape).copy()
    dt = (rt.PERIOD / substeps).astype("f")
    for j in range(substeps.max()):
        expected += np.where(j < substeps, dt, np.float32(0))
    np.testing.assert_array_equal(clocks, expected)
    np.savez_compressed(
        out / "samples.npz",
        names=list(OPTIONS),
        values=values,
        joints=joints,
        release=release,
        substeps=substeps,
        clocks=clocks,
    )
    summary = {"intervals": len(values), "release": int(release.sum()), "mass_kg": probe.mass.tolist()}
    delta = (values.astype(float) - values[:, :1]).reshape(len(values), len(OPTIONS), 5, 4, 3)
    norms = np.linalg.norm(delta, axis=-1) * [1000, 1000, 1, 1]
    for i, trial in enumerate(probe.trials):
        n, raw, used, rows, _, _, overflow, peak_iter = trial.counters.numpy()
        assert n == substeps[:, i].sum() == int(trial.generation.numpy()[0]) - trial.initial_generation
        assert overflow == 0 and max(raw, used) < trial.max_contacts and rows < trial.data.njmax
        assert peak_iter < 30
        if trial.args.mode == "hydro":
            assert np.all(trial.hydro_peaks.numpy() <= trial.limits)
        elif trial.args.mode == "sdf":
            assert np.all(trial.sdf_peaks.numpy() <= trial.sdf_limits)
        elif hasattr(trial, "certify"):
            audit = trial.certify.report()
            assert audit["valid"] and audit["refreshes"] == n
        if trial.guess:
            assert np.all(trial.guess.tick.numpy() == n)
        # Gravity cancels across branches. Compare the reaction impulse with the change
        # in COM momentum, including any difference from incomplete Newton convergence.
        momentum = probe.mass[:, None] * delta[:, i, :, 1] - rt.PERIOD * delta[:, i, :, 3]
        result = {
            "dt_ms": 1000 * rt.PERIOD * len(values) / int(n),
            "steps": int(n),
            "max_contacts": int(raw),
            "peak_niter": int(peak_iter),
            "impulse_residual_rms_ns": np.sqrt(np.mean((momentum**2).sum(-1))),
        }
        if isinstance(trial, Overlap):
            inferred = int(trial.servo.step.numpy()[0])
            fallback = int(trial.state.numpy()[1])
            assert inferred + trial.skipped == n and 0 < fallback < inferred
            result.update(learned_steps=inferred - fallback, learned_fraction=(inferred - fallback) / int(n))
        dj = joints[:, i].astype(float) - joints[:, 0]
        result.update(
            joint_rms_deg=np.rad2deg(np.sqrt(np.mean(dj[:, 0] ** 2))),
            finger_rms_nm=np.sqrt(np.mean(dj[:, 1, fingers] ** 2)),
        )
        if trial.rates:
            fine = np.array(trial.rates) == 2
            result.update(
                base_dt_ms=1000 * trial.dt, fine=int(fine.sum()), fine_release=int(fine[release].sum())
            )
        for j, key in enumerate(("center_mm", "linear_mm_s", "angular_rad_s", "mean_force_n")):
            diff = norms[:, i, :, j]
            result[key] = {
                "rms": np.sqrt(np.mean(diff**2)),
                "peak": diff.max(),
                "release_rms": np.sqrt(np.mean(diff[release] ** 2)),
            }
        if isinstance(trial, Overlap) or trial.args.cache_patches:
            if trial.args.trial == "pipeline_mix":
                key = "pipeline"
            elif trial.args.trial in ("pipeline", "repeat_patch"):
                key = "patch"
            elif trial.args.cache_patches:
                key = (
                    "mix"
                    if trial.args.reduction == "adaptive"
                    else {10: "baked", 9: "nine", 8: "eight", 6: "preset_six"}[trial.args.steps]
                )
            elif trial.args.early_implicit:
                key = "baked" if trial.args.steps == 10 else "fast"
            else:
                key = "strict" if trial.args.steps == 10 else "latency"
            j = list(OPTIONS).index(key)
            pair = joints[:, i].astype(float) - joints[:, j]
            pair_delta = values[:, i].astype(float) - values[:, j]
            forces = pair_delta[:, :, 9:]
            result.update(
                paired_control=key,
                paired_joint_rms_deg=np.rad2deg(np.sqrt(np.mean(pair[:, 0] ** 2))),
                paired_finger_rms_nm=np.sqrt(np.mean(pair[:, 1, fingers] ** 2)),
                paired_force_rms_n=np.sqrt(np.mean((forces**2).sum(-1))),
                paired_release_force_rms_n=np.sqrt(np.mean((forces[release] ** 2).sum(-1))),
                paired_center_rms_mm=1000 * np.sqrt(np.mean((pair_delta[:, :, :3] ** 2).sum(-1))),
            )
        summary[trial.args.trial] = result
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=3)
    parser.add_argument(
        "--replicate", type=int, help="Save an independent repeat without overwriting the first"
    )
    parser.add_argument("--mode", choices=["hydro", "sdf", "convex"], default="hydro")
    groups = parser.add_mutually_exclusive_group()
    groups.add_argument("--assembly", action="store_true", help="Compare contact-wise force and curvature")
    groups.add_argument(
        "--baked", action="store_true", help="Compare baked paths and the same-step reference"
    )
    groups.add_argument("--cache-patches", action="store_true")
    groups.add_argument("--pipeline-dynamics", action="store_true")
    args = parser.parse_args()
    seed = args.seed
    mode = args.mode
    suffix = f"_{seed}" if seed != 3 else ""
    name = "horizon" + suffix
    if mode != "hydro":
        if args.assembly:
            parser.error("The extended --assembly comparison is specific to hydroelastic bowls")
        name = f"local_bowls_{mode}_{seed}"
        ref = "--batch --resident --broad explicit "
        ref += "--capacity 256 --compact" if mode == "sdf" else "--capacity 384 --rings"
        OPTIONS = {
            "reference": ref,
            "repeat": ref,
            "keep": "--keep-dt",
            "terms": "--keep-dt --contact-terms",
            "fold": "--keep-dt --branches --cone-threads 384 --fold-iterations",
            "recommended": "--preset",
            "latency": "--low-latency",
        }
    elif args.assembly:
        name = f"assembly_{seed}"
        common = "--branches --cone-threads 384 --contact-terms"
        OPTIONS = {
            "reference": REFERENCE,
            "repeat": REFERENCE,
            "keep": "--keep-dt",
            "terms": "--keep-dt --contact-terms",
            "fold": "--keep-dt --fold-iterations",
            "swift": "--preset --branches --cone-threads 384 --fold-iterations",
            "fold_reduce": "--preset --steps 10 --reduction adaptive --fold-iterations " + common,
            "fold_both": "--preset --steps 10 --reduction adaptive --alternate-warm --fold-iterations "
            + common,
            "terms_native": rt.preset("bowls", "hydro").replace("--residual", "") + " --steps 10 " + common,
            "terms_residual": "--preset --steps 10 " + common,
            "terms_reduce": "--preset --steps 10 --reduction adaptive " + common,
            "terms_balanced": "--preset " + common,
            "terms_fast": "--low-latency " + common,
        }
    if args.baked:
        name = f"local_bowls_{mode}_{seed}_baked"
        OPTIONS = baked_cases(OPTIONS["reference"], mode == "hydro")
    if args.cache_patches or args.pipeline_dynamics:
        if mode != "hydro":
            parser.error("The cached masks require hydroelastic contacts")
        name = f"local_bowls_{mode}_{seed}_patches"
        OPTIONS = patch_cases()
        if args.pipeline_dynamics:
            name = f"local_bowls_{mode}_{seed}_pipeline"
            OPTIONS = {k: OPTIONS[k] for k in ("reference", "repeat", "baked", "patch")}
            OPTIONS["repeat_patch"] = OPTIONS["patch"]
            OPTIONS["pipeline"] = OPTIONS["patch"] + " --pipeline-dynamics"
            OPTIONS["pipeline_mix"] = OPTIONS["pipeline"] + " --reduction adaptive"
            OPTIONS["preset_six"] = "--preset"
            OPTIONS["patch_six"] = "--baked --cache-patches --steps 6 --pipeline-dynamics"
    if args.replicate is not None:
        name += f"_r{args.replicate}"
    out = rt.ROOT / "results/streams" / name
    wp.config.log_level = wp.LOG_WARNING
    wp.init()
    wp.set_device("cuda:0")
    probe = Probe()
    with ExitStack() as stack:
        stack.enter_context(patch.object(rt.run_bowls, "OUT", out))
        stack.enter_context(patch.object(rt.run_bowls, "capture", probe.capture))
        if mode == "convex":
            import convex_bowl
            import convex_support
            import meshbench

            stack.enter_context(patch.object(meshbench, "shapes", convex_bowl.shapes))
            stack.enter_context(patch.object(rt.run_bowls, "build", convex_support.bowls))
        rt.run_bowls.run(mode, 4, False, seed, profile=probe)
    summary = report(probe, out)
    summary["seed"] = seed
    if args.replicate is not None:
        summary["replicate"] = args.replicate
    summary["mode"] = mode
    path = out / f"{mode}{suffix}.npz"
    summary["reference_passed"] = rt.check_bowls.assess(rt.check_bowls.scene(), path)["passed"]
    (rt.ROOT / f"realtime/{name}.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(summary)
