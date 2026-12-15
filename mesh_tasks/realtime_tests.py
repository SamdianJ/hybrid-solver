"""CPU checks for the real-time runner and its offline evidence."""

import contextlib
import io
import shlex
import unittest

import mujoco as mj
import numpy as np
import warp as wp

import realtime
import sharpa
from rt_summary import command, gpu_load


class TestRealtime(unittest.TestCase):
    def test_paced_errors_require_a_passing_same_geometry_reference(self):
        import json
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch

        from rt_summary import compare_reference

        args = {"task": "l1", "mode": "convex", "seed": 3, "swept": True, "trial": "quick"}
        with TemporaryDirectory() as tmp, patch("rt_summary.RUNS", Path(tmp) / "rt"):
            trial = Path(tmp) / "pace"
            trial.mkdir()
            row = {"passed": True}
            joint = np.zeros((2, 31))
            joint[1, -2] = 0.004
            np.savez(trial / "convex.npz", joint=joint)
            for label in ("ref", "shape"):
                root = Path(tmp) / "rt" / label / "l1/convex/3"
                root.mkdir(parents=True)
                baseline = {"passed": True, "args": {"steps": 10, "swept": label == "shape"}}
                (root / "metrics.json").write_text(json.dumps(baseline))
                np.savez(root / "convex.npz", joint=joint * 0)
                compare_reference(row, args, trial)
                if label == "ref":
                    self.assertNotIn("reference", row)
            self.assertEqual(row["reference"], "shape")
            self.assertAlmostEqual(row["nut_rms_mm"], np.sqrt(8))
            self.assertAlmostEqual(row["nut_max_mm"], 4)
            for a, b in [(False, True), (True, False)]:
                row = {"passed": a}
                (root / "metrics.json").write_text(json.dumps(dict(baseline, passed=b)))
                compare_reference(row, args, trial)
                self.assertNotIn("nut_rms_mm", row)

    def test_bottom_height_separates_tilt_from_lift(self):
        from scipy.spatial.transform import Rotation

        from meshbench import load
        from rt_summary import placement_heights

        body = np.zeros((4801, 5, 7))
        body[:, :, 6] = 1
        rot = Rotation.from_euler("x", 6, degrees=True)
        height = -rot.apply(load("bowl").vertices)[:, 2].min()
        body[:, 0, 2] = height
        body[2400, 0, 3:] = rot.as_quat()
        stats = placement_heights({"body": body, "touch": np.zeros((4800, 2, 5))})
        self.assertEqual(stats["bottom_6s_mm"], stats["bottom_12s_mm"])
        self.assertGreater(stats["bottom_low_6s_mm"], 2.0)
        self.assertAlmostEqual(stats["bottom_low_12s_mm"], 0.0)
        self.assertAlmostEqual(stats["bottom_tilt_12s_deg"], 6.0)

    def test_real_clock_keeps_all_ticks(self):
        from unittest.mock import patch

        from rt_pace import Paced, timing

        trial = Paced.__new__(Paced)
        trial.ticks, trial.samples, trial.period_ms, trial.budget = 0, [], [], 5_000_000
        times = np.array([0, 2, 2, 5, 12, 12, 12, 13, 13]) * 1_000_000
        with patch("rt_pace.perf_counter_ns", side_effect=times), patch("rt_pace.sleep") as wait:
            for _ in range(3):
                trial.begin()
                trial.end()
        self.assertEqual(trial.ticks, 3)
        np.testing.assert_allclose([c.args[0] for c in wait.call_args_list], [0.003, 0.002])
        data = np.asarray(trial.samples)
        result = timing(data, trial.budget)
        self.assertEqual(result["misses"], 1)
        self.assertEqual(result["max_late_ms"], 2)
        self.assertEqual(result["end_late_ms"], 0)
        data[1, 0] -= 1
        with self.assertRaises(AssertionError):
            timing(data, trial.budget)

    def test_presets_replay(self):
        for task in realtime.TASKS:
            for mode in ("convex", "sdf", "hydro"):
                args = realtime.parse_args(["check", task, "--mode", mode, "--preset"])
                self.assertEqual(args.refresh, 1)
                self.assertIsNone(args.tolerance)
                self.assertTrue(args.tree and args.fuse_solver and args.overlap and args.resident)
                self.assertEqual(args.refine, "native" if mode == "hydro" else None)
                self.assertEqual(args.reduction, "off")
                if task == "l1":
                    self.assertEqual(args.jacobian, "sparse")
                replay = realtime.parse_args(shlex.split(command(vars(args)))[2:])
                args.preset = False
                self.assertEqual(args, replay)
                raw = realtime.parse_args(["ref", task, "--mode", mode])
                self.assertEqual(raw.steps, 10)
                self.assertFalse(raw.resident or raw.neural or raw.swept)

    def test_region_masks(self):
        args = realtime.parse_args(["test", "bowls", "--baked", "--cache-patches"])
        self.assertTrue(args.cache_patches and args.parallel_export)
        self.assertEqual((args.steps, args.refresh, args.reduction), (10, 1, "off"))
        args.preset = False
        self.assertEqual(args, realtime.parse_args(shlex.split(command(vars(args)))[2:]))

    def test_fixed_rt(self):
        for task in realtime.TASKS:
            for mode in ("convex", "sdf", "hydro"):
                cmd = ["test", task, "--mode", mode]
                flags = {
                    ("bowls", "hydro"): "--baked --cache-patches --pipeline-dynamics",
                    ("bowls", "convex"): "--keep-dt --contact-terms",
                }.get((task, mode), "--baked")
                args = realtime.parse_args([*cmd, "--fixed-rt"])
                self.assertEqual(args, realtime.parse_args([*cmd, *flags.split()]))
                self.assertEqual((args.steps, args.refresh, args.reduction), (10, 1, "off"))
        for extra in (["--steps", "8"], ["--reduction", "adaptive"], ["--refresh", "2"]):
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                realtime.parse_args(["test", "bowls", "--fixed-rt", "--cache-patches", *extra])

    def test_pipeline_dynamics(self):
        for task in realtime.TASKS:
            args = realtime.parse_args(["test", task, "--baked", "--pipeline-dynamics"])
            self.assertTrue(args.pipeline_dynamics and args.overlap and args.batch and args.resident)
            args.preset = False
            self.assertEqual(args, realtime.parse_args(shlex.split(command(vars(args)))[2:]))
        for extra in ([], ["--batch"], ["--batch", "--overlap", "--steps", "1"]):
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                realtime.parse_args(["test", "bowls", "--pipeline-dynamics", *extra])

    def test_keep_original_step(self):
        for task in realtime.TASKS:
            for mode in ("convex", "sdf", "hydro"):
                args = ["test", task, "--mode", mode]
                flags = ["--preset", "--steps", "10"]
                if task == "bowls" and mode == "hydro":
                    flags += ["--branches", "--cone-threads", "384", "--alternate-warm"]
                self.assertEqual(
                    realtime.parse_args([*args, "--keep-dt"]),
                    realtime.parse_args([*args, *flags]),
                )

    def test_contact_terms_replay(self):
        for task in realtime.TASKS:
            for mode in ("convex", "sdf", "hydro"):
                args = realtime.parse_args(["test", task, "--mode", mode, "--keep-dt", "--contact-terms"])
                self.assertTrue(args.contact_terms and args.fuse_solver)
                self.assertEqual((args.steps, args.refresh, args.reduction), (10, 1, "off"))
                args.preset = False
                self.assertEqual(args, realtime.parse_args(shlex.split(command(vars(args)))[2:]))

    def test_folded_replay(self):
        for mode in ("hydro", "convex", "sdf"):
            flags = ["test", "bowls", "--mode", mode, "--keep-dt", "--no-progress", "--fold-iterations"]
            if mode != "hydro":
                flags.extend(["--branches", "--cone-threads", "384"])
            args = realtime.parse_args(flags)
            self.assertTrue(args.fold_iterations and args.contact_terms and args.no_progress)
            self.assertEqual((args.branches, args.cone_threads, args.steps), (1024, 384, 10))
            args.preset = False
            self.assertEqual(args, realtime.parse_args(shlex.split(command(vars(args)))[2:]))

    def test_low_latency_settings(self):
        settings = {"bowls": (5, 5, 4), "l1": (6, 6, 5), "l2": (6, 6, 6)}
        for task, counts in settings.items():
            for mode, count in zip(("convex", "sdf", "hydro"), counts, strict=True):
                args = ["test", task, "--mode", mode]
                flags = ["--preset", "--steps", str(count)]
                if count == 4:
                    flags += ["--reduction", "adaptive", "--neural", "gate"]
                if task == "l2" and mode == "hydro":
                    flags += ["--cone-threads", "128"]
                self.assertEqual(
                    realtime.parse_args([*args, "--low-latency"]),
                    realtime.parse_args([*args, *flags]),
                )

    def test_explicit_warm_start_overrides_preset(self):
        flags = "check bowls --preset --steps 4 --neural gate --reduction adaptive"
        args = realtime.parse_args(flags.split())
        self.assertTrue(args.neural == "gate" and args.steps == 4 and args.refresh == 1)
        self.assertFalse(args.residual)

    def test_alternating_bowls(self):
        from types import SimpleNamespace

        from neural_start import AlternatingStart

        args = realtime.parse_args(["test", "bowls", "--preset", "--steps", "10", "--alternate-warm"])
        self.assertTrue(args.residual and args.alternate_warm)
        with wp.ScopedDevice("cpu"):
            v = np.zeros((1, 87), dtype="f")
            v[0, 63] = 0.007
            v[0, 74] = 0.11
            d = SimpleNamespace(
                qvel=wp.array(v),
                nefc=wp.zeros(1, dtype=int),
                qacc_warmstart=wp.ones((1, 87)),
                qacc_smooth=wp.zeros((1, 87)),
            )
            guess = AlternatingStart(10)
            guess(d)
            expected = np.ones((1, 87))
            expected[0, 57:63] = expected[0, 75:] = -1
            np.testing.assert_array_equal(d.qacc_warmstart.numpy(), expected)
            np.testing.assert_array_equal(guess.residual.numpy()[-1], np.ones(87))

    def test_branch_solver_overrides_tile32(self):
        args = realtime.parse_args(["test", "bowls", "--preset", "--steps", "10", "--branches"])
        self.assertEqual(args.branches, 1024)
        self.assertTrue(args.fuse_solver and not args.tile32)
        replay = realtime.parse_args(shlex.split(command(vars(args)))[2:])
        args.preset = False
        self.assertEqual(args, replay)

    def test_contact_line_search(self):
        a = realtime.parse_args(["test", "bowls", "--preset", "--branches", "--cone-threads", "384"])
        self.assertEqual(a.cone_threads, 384)
        self.assertEqual(a.branches, 1024)
        a.preset = False
        self.assertEqual(a, realtime.parse_args(shlex.split(command(vars(a)))[2:]))

    def test_prefactor_overrides_preset(self):
        args = realtime.parse_args(["check", "l1", "--preset", "--prefactor", "--steps", "10"])
        self.assertTrue(args.prefactor and args.overlap and args.resident)
        self.assertFalse(args.tree)
        self.assertEqual(args.steps, 10)

    def test_baked_elimination(self):
        import tree_inertia as tree

        # Three links share the same root, the last two also share their parent.
        matrix = np.array([[5, 1, 1, 2], [1, 3, 0, 0], [1, 0, 4, 1], [2, 0, 1, 4]], dtype="f")
        damping, rhs = np.array([0, 7, 5, 1], dtype="f"), np.array([2, -4, 1, 0], dtype="f")
        rows, cols = np.nonzero(np.tril(matrix))
        adr = np.unique(rows, return_index=True)[1]
        with wp.ScopedDevice("cpu"):
            with self.assertRaises(ValueError):
                tree.plan(np.arange(97), np.arange(97), np.zeros(97), "cpu")
            with self.assertRaises(ValueError):
                tree.plan(np.arange(3), np.arange(769), np.zeros(3), "cpu")
            with self.assertRaises(AssertionError):
                tree.plan(adr, cols[::-1], damping, "cpu")
            schedule = tree.plan(adr, cols, damping, "cpu")
            mass = wp.array(matrix[rows, cols][None, :])
            out = wp.empty((1, 4), dtype=float)
            for implicit in (False, True):
                data = [
                    mass,
                    wp.array(rhs[None, :]),
                    out,
                    *schedule,
                    wp.array([0.005], dtype=float),
                    implicit,
                ]
                wp.launch_tiled(tree._inverse, dim=1, inputs=data, block_dim=128)
                solution = np.linalg.solve(matrix + implicit * 0.005 * np.diag(damping), rhs)
                np.testing.assert_allclose(out.numpy()[0], solution, atol=1e-6)

            cache = tree.workspace(schedule)
            y = wp.array(rhs[None, :])
            step = wp.array([0.005], dtype=float)
            implicit = wp.empty_like(out)
            for free in (1, 0):
                out.zero_()
                cache[1].zero_()
                wp.launch_tiled(
                    tree._prepare,
                    dim=4 + free,
                    inputs=[mass, y, out, *schedule, step, *cache, free],
                    block_dim=128,
                )
                wp.launch_tiled(tree._project, dim=4, inputs=[cache[1], y, implicit], block_dim=128)
                np.testing.assert_allclose(out.numpy()[0], free * np.linalg.solve(matrix, rhs), atol=1e-6)
                np.testing.assert_allclose(implicit.numpy()[0], solution, atol=1e-6)

    def test_overlap_replay(self):
        for task in realtime.TASKS:
            for mode in ("hydro", "convex", "sdf"):
                args = realtime.parse_args(["check", task, "--baked", "--mode", mode])
                self.assertTrue(args.tree and args.early_implicit and args.overlap and args.bake_jacobian)
                self.assertTrue(args.contact_terms and args.fuse_solver)
                self.assertEqual(args.parallel_export, mode == "hydro")
                self.assertEqual(args.fold_iterations, mode == "hydro" and task == "bowls")
                self.assertEqual(
                    (args.steps, args.refresh, args.reduction, args.tolerance), (10, 1, "off", None)
                )
                args.preset = False
                self.assertEqual(args, realtime.parse_args(shlex.split(command(vars(args)))[2:]))

    def test_cached_bowl_settings(self):
        expanded = (
            "--preset --alternate-warm --early-implicit --bake-jacobian --parallel-export "
            "--branches --cone-threads 384 --fold-iterations"
        )
        for extra in (
            "--steps 9",
            "--steps 8",
            "--steps 6 --pipeline-dynamics",
            "--steps 10 --reduction adaptive --pipeline-dynamics",
            "--steps 10 --reduction adaptive",
        ):
            args = ["test", "bowls", "--cache-patches", *extra.split()]
            short = realtime.parse_args([*args, "--baked"])
            self.assertEqual(short, realtime.parse_args([*args, *expanded.split()]))

    def test_baked_starts(self):
        for name in ("gate", "base", None):
            start = ["--neural", name] if name else ["--residual"]
            a = realtime.parse_args(["run", "bowls", "--baked", *start])
            self.assertFalse(a.alternate_warm)
            self.assertEqual(a.neural, name)
            self.assertEqual(a.residual, name is None)

    def test_incompatible_models(self):
        for flags in [
            "l2 --neural gate",
            "l2 --baked --steps 8",
            "bowls --mode sdf --preset --parallel-export",
            "bowls --baked --reduction adaptive",
            "bowls --baked --cache-patches --steps 7",
            "bowls --baked --cache-patches --steps 8 --reduction adaptive",
            "bowls --keep-dt --cache-patches --steps 9",
            "l1 --bake-jacobian --tree",
            "l2 --bake-jacobian --fuse-solver",
            "bowls --early-implicit",
            "bowls --parallel-export",
            "bowls --keep-dt --early-implicit --prefactor",
            "bowls --contact-terms",
            "l2 --keep-dt --fold-iterations",
            "l1 --keep-dt --fold-iterations",
            "bowls --fold-iterations",
            "bowls --keep-dt --fold-iterations --branches 512",
            "bowls --keep-dt --fold-iterations --cone-threads 128",
            "l1 --fuse-solver --contact-terms",
            "l1 --alternate-warm",
            "l2 --baked --cache-patches",
            "bowls --cache-patches",
            "bowls --mode convex --baked --cache-patches",
            "bowls --refine native --refresh 2 --cache-patches",
            "bowls --mode sdf --alternate-warm",
            "bowls --alternate-warm --neural gate",
            "bowls --tree --prefactor",
            "l1 --refine ordered --mode sdf",
            "l2 --compact-hydro --mode convex",
            "l1 --tile32",
            "bowls --cone-threads 384",
            "l2 --preset --low-latency",
            "bowls --keep-dt --steps 5",
            "bowls --keep-dt --reduction adaptive",
            "bowls --keep-dt --fine-release",
            "bowls --keep-dt --refresh 2",
            "bowls --branches",
            "l2 --preset --branches",
            "bowls --preset --branches 128",
            "bowls --fuse-solver --jacobian dense",
            "l1 --fuse-solver",
            "l1 --preset --jacobian dense",
            "l1 --split-table --hydro-routes",
            "bowls --split-table",
            "l1 --compact --hydro-routes",
            "l2 --fine-release",
            "bowls --fine-release --residual",
            "bowls --fine-release motion --refresh 2",
            "bowls --fine-release invalid",
            "bowls --ls-threads 0",
            "bowls --steps 5 --neural adaptive4 --reduction adaptive",
            "bowls --steps 5 --refresh 2",
            "bowls --mode convex --swept",
            "bowls --mode sdf --rings",
            "l1 --mode convex --rings",
            "bowls --mode sdf --reduction fixed",
            "l1 --mode convex --swept --certify --broad explicit",
        ]:
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                realtime.parse_args(["invalid", *flags.split()])

    def test_fine_release_keeps_control_period(self):
        cfg = realtime.parse_args(["check", "bowls", "--steps", "5", "--fine-release"])
        self.assertTrue(cfg.resident)
        rates = np.array([realtime.release_multiplier(t) for t in range(4920)])
        self.assertEqual(cfg.steps * rates.sum(), 27800)
        for start in range(0, 4800, 1200):
            np.testing.assert_array_equal(rates[start : start + 1040], 1)
            np.testing.assert_array_equal(rates[start + 1040 : start + 1200], 2)
        np.testing.assert_array_equal(rates[4800:], 1)

    def test_motion_refinement(self):
        cfg = realtime.parse_args(["check", "bowls", "--preset", "--steps", "5", "--fine-release", "motion"])
        self.assertTrue(cfg.resident and not cfg.residual)
        replay = realtime.parse_args(shlex.split(command(vars(cfg)))[2:])
        self.assertEqual(replay.fine_release, "motion")
        watch = realtime.Impact()
        pose, touch = np.zeros((74, 7)), np.zeros((2, 5), dtype=int)
        pose[-5:, 2] = 0.08
        for _ in range(30):
            watch(pose, touch)
        self.assertEqual(watch.left, 0)
        pose[-1, 2] -= 0.0003
        watch(pose, touch)
        self.assertEqual(watch.left, 30)
        pose[-1, 2] += 0.0003
        touch[0, -1] = 1
        pose[-2, 2] = 0.038
        for _ in range(31):
            watch(pose, touch)
        self.assertEqual(watch.left, 0)  # Hand touches only the high bowl.
        touch[1, -2] = 1
        watch(pose, touch)
        self.assertEqual(watch.left, 30)

    def test_bias_only_matches_controller_forward(self):
        model = sharpa.scene()
        ref, fast = mj.MjData(model), mj.MjData(model)
        rng = np.random.default_rng(3)
        for _ in range(32):
            ref.qpos[sharpa.ACTIVE] = rng.uniform(*model.jnt_range[sharpa.ACTIVE].T)
            fast.qpos[:] = ref.qpos
            mj.mj_forward(model, ref)
            sharpa.update_bias(model, fast)
            np.testing.assert_array_equal(ref.qfrc_bias, fast.qfrc_bias)

    def test_sparse_products(self):
        from sparse_fused import _products

        with wp.ScopedDevice("cpu"):
            # M = [[2, 1], [1, 3]], J = [[0, 4], [-1, 2]], two active rows.
            mass = [wp.array(x, dtype=int) for x in ([0, 2, 4], [0, 1, 0, 1], [0, 1, 1, 2])]
            jac = [wp.array(x, dtype=int) for x in ([2], [[1, 2, 0]], [[0, 1, 3]], [[[1, 0, 1]]])]
            vals = [wp.array(x, dtype=float) for x in ([[2, 1, 3]], [[[4, -1, 2]]], [[1, -3, 0]], [[2, 5]])]
            mv, jv = wp.empty((1, 2), dtype=float), wp.full((1, 3), 17.0)
            for initial in (True, False):
                args = [2, *mass, vals[0], *jac, *vals[1:3], initial, vals[3], mv, jv]
                wp.launch(_products, 99, inputs=args)
                np.testing.assert_array_equal(mv.numpy(), [[9, 17]])
                np.testing.assert_array_equal(jv.numpy(), [[19, 11, 17] if initial else [20, 8, 17]])

    def test_vertex_penetration(self):
        from rt_depth import check_box

        with wp.ScopedDevice("cpu"):
            check_box()

    def test_mid_period_overflow_is_not_lost(self):
        with wp.ScopedDevice("cpu"):
            counters = wp.zeros(8, dtype=int)
            for row in ((4, 3, 9, 2, 0), (8, 7, 21, 30, 4), (2, 2, 6, 1, 0)):
                inputs = [wp.array([n], dtype=int) for n in row]
                wp.launch(realtime.monitor, 1, inputs=[*inputs, counters])
            np.testing.assert_array_equal(counters.numpy(), [3, 8, 7, 21, 33, 12, 4, 30])

    def test_monitor_excludes_samples_outside_run(self):
        trace = np.rec.fromrecords(
            [(0, 2, 200, 70), (4, 1, 2600, 71), (8, 2, 2700, 72)], names="epoch,contexts,sm_mhz,temp_c"
        )
        run = {"wall_start_unix": 4, "wall_s": 4}
        self.assertFalse(gpu_load(run, trace)["shared_gpu"])
        self.assertEqual(gpu_load(run, trace)["gpu_mhz"], 2600)
        run["wall_s"] = 5
        self.assertEqual(gpu_load(run, trace)["multi_context_samples"], 1)
        self.assertEqual(gpu_load(run, trace[:1]), {})


if __name__ == "__main__":
    unittest.main()
