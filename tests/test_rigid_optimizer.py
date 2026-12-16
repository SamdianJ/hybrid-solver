"""CPU regression checks. No simulator imports, checkout data only for catalog reproduction."""

import json
import sys
import unittest
import zipfile
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "skills/rigid-scene-optimize/scripts"))
from rigid_optimizer import Candidate, Objective, Optimizer
from rigid_optimizer.__main__ import main
from rigid_optimizer.g1 import catalog


class ArchiveTest(unittest.TestCase):
    def test_website_download_matches_source(self):
        from tools.build_rigid_skill import DOWNLOAD, SKILL

        files = {
            p.relative_to(SKILL.parent).as_posix(): p.read_bytes()
            for p in SKILL.rglob("*")
            if p.is_file()
            and not any(
                part.startswith(".") or part in ("build", "dist", "__pycache__") or part.endswith(".egg-info")
                for part in p.relative_to(SKILL).parts
            )
        }
        with zipfile.ZipFile(DOWNLOAD) as archive:
            self.assertCountEqual(archive.namelist(), files.keys())
            for name, data in files.items():
                self.assertEqual(archive.read(name), data, name)

    def test_output_edits_do_not_change_future_recommendations(self):
        opt = Optimizer("bowls")
        result = opt.recommend(only="fixed")
        result.data["candidates"][0]["runs"][0]["passed"] = False
        self.assertEqual(opt.recommend(only="fixed").selected, "fixed")

    def test_snapshot_matches_source_records(self):
        from tools.build_rigid_skill import catalog as rebuild

        self.assertEqual(catalog(), rebuild())
        self.assertEqual(len(catalog()["scenes"]), 9)

    def test_fixed_confirmation(self):
        rows = []
        for name in catalog()["scenes"]:
            opt = Optimizer(*name.split("/"))
            result = opt.recommend(only="fixed")
            self.assertEqual(result.selected, "fixed")
            item = result.data["candidates"][0]
            self.assertEqual(item["passed"], 3)
            self.assertGreater(item["speedup"], 1)
            rows.extend(item["runs"])
        self.assertEqual(len(rows), 27)
        self.assertEqual(sum(r["rtf"] >= 1 for r in rows), 21)
        self.assertEqual(sum(r["slowest_second_rtf"] >= 0.8 for r in rows), 21)
        self.assertEqual(sum(r["p95_period_ms"] <= 6.25 for r in rows), 12)

    def test_pressure_cohort_and_distinct_error_metrics(self):
        opt = Optimizer("bowls")
        goal = Objective(metric="window", max_carry_rms_mm=0.4, allow_contact_reduction=True)
        result = opt.recommend(goal, scope="stress")
        self.assertEqual(result.selected, "adaptive-pipe")
        rows = {c["name"]: c for c in result.data["candidates"]}
        best = rows["adaptive-pipe"]
        self.assertEqual(best["passed"], 40)
        self.assertAlmostEqual(best["score"], 0.8297811666998682)
        self.assertAlmostEqual(best["max_carry_rms_mm"], 0.3759920684559162)
        self.assertGreater(best["max_position_rms_mm"], 2.25)
        self.assertIsNone(best["speedup"])
        self.assertEqual(rows["six"]["passed"], 38)
        self.assertFalse(rows["six"]["accepted"])
        for other in (
            Objective(metric="window"),
            Objective(metric="window", max_position_rms_mm=0.4, allow_contact_reduction=True),
            Objective(metric="window", min_on_time_pct=90, allow_contact_reduction=True),
        ):
            self.assertIsNone(opt.recommend(other, scope="stress").selected)
        self.assertIsNone(Optimizer("l1").recommend(scope="layouts").selected)

    def test_clocks_are_real_and_separate(self):
        opt = Optimizer("bowls")
        self.assertEqual(opt.recommend(Objective(target_rtf=1), only="fixed").selected, "fixed")
        result = opt.recommend(Objective(target_rtf=1, min_on_time_pct=99), only="fixed")
        self.assertIsNone(result.selected)
        row = result.data["candidates"][0]
        self.assertEqual({r["trial"] for r in row["paced"]}, {"fixedRt", "pipeline"})
        self.assertAlmostEqual(row["min_on_time_pct"], 33.39430894308943)
        self.assertAlmostEqual(row["max_late_ms"], 258.757088)
        self.assertIsNone(opt.recommend(Objective(target_rtf=0.9, min_on_time_pct=1)).selected)

    def test_profile_is_separate_from_corrected_geometry(self):
        data = Optimizer("bowls").profile().data
        self.assertEqual(data["budget_us"], 625)
        self.assertAlmostEqual(sum(data["stages_pct"].values()), 100, places=3)
        self.assertGreater(data["estimated_loop_us_without_top_stage"], 850)
        assembly = Optimizer("l2", "convex")
        self.assertFalse(assembly.profile().data["passed"])
        self.assertEqual(assembly.recommend().data["geometry"], "swept")

    def test_exit_codes_and_safe_exports(self):
        with TemporaryDirectory() as tmp, redirect_stdout(StringIO()), redirect_stderr(StringIO()):
            out = Path(tmp) / "decision"
            args = ["recommend", "bowls", "--only", "fixed", "--out", str(out)]
            self.assertEqual(main(args + ["--target-rtf", "5"]), 1)
            self.assertTrue((out / "report.html").is_file())
            self.assertIsNone(json.loads((out / "report.json").read_text())["selected"])
            self.assertFalse((out / "preset.json").exists())
            with self.assertRaises(SystemExit) as ctx:
                main(args)
            self.assertEqual(ctx.exception.code, 2)
            self.assertEqual(main(["recommend", "l1", "--only", "fixed", "--out", tmp + "/other"]), 0)
            self.assertEqual(json.loads(Path(tmp, "other/preset.json").read_text())["name"], "fixed")

    def test_invalid_inputs(self):
        for kwargs in (
            {"target_rtf": float("nan")},
            {"target_rtf": 0},
            {"metric": "xyz"},
            {"min_on_time_pct": 101},
            {"max_carry_rms_mm": -1},
            {"allow_contact_reduction": "false"},
        ):
            with self.assertRaises(ValueError):
                Objective(**kwargs)
        with self.assertRaises(ValueError):
            Optimizer("l1").recommend(Objective(max_carry_rms_mm=0.1))
        with self.assertRaises(ValueError):
            Optimizer("l1").optimize(seeds=(2,))
        with self.assertRaises(ValueError):
            Optimizer("bowls").optimize(only="adaptive-pipe")


class Fixture:
    scene, mode, geometry, control_hz = "fixture", "test", "same", 100
    baseline = Candidate("ref", 1)
    candidates = (Candidate("native", 1), Candidate("reduced", 1, "adaptive"), Candidate("fast", 2))

    def __init__(self, **changes):
        self.calls = []
        self.changes = changes

    def run(self, candidate, seed, folder, reference, target):
        self.calls.append((candidate.name, seed, target))
        if reference:
            assert int((reference / "seed").read_text()) == seed
        else:
            (folder / "seed").write_text(str(seed))
        speed = target or {"ref": 0.5, "native": 1.0, "reduced": 2.0, "fast": 3.0}[candidate.name]
        steps = int(1000 / candidate.dt_ms)
        row = {
            "passed": True,
            "valid": True,
            "overflow": 0,
            "steps": steps,
            "collision_updates": steps,
            "dt_ms": candidate.dt_ms,
            "reduction": candidate.reduction,
            "rtf": speed,
            "sim_s": 1,
            "wall_s": 1 / speed,
            "p95_period_ms": 10.0,
            "monitor_samples": 1,
            "shared_gpu": False,
            "position_rms_mm": 0.25,
            "on_time_pct": 99.8,
        }
        if reference:
            row.update(self.changes)
        return row


class AdapterTest(unittest.TestCase):
    def run_search(self, adapter, *, options=None, **kwargs):
        with TemporaryDirectory() as tmp:
            return Optimizer(adapter).optimize(
                Objective(control_hz=100, **(options or {})), workdir=Path(tmp) / "raw", **kwargs
            )

    def test_matched_repeats_and_physics_priority(self):
        adapter = Fixture()
        result = self.run_search(
            adapter,
            seeds=(2, 5),
            repeats=2,
            options={
                "metric": "p95",
                "allow_contact_reduction": True,
                "preserve_timestep": False,
                "min_on_time_pct": 99,
            },
        )
        self.assertEqual(result.selected, "native")
        self.assertEqual(result.data["candidates"][0]["score"], 1)
        self.assertEqual(result.data["candidates"][0]["speedup"], 2)
        self.assertEqual(len(adapter.calls), 4 + 3 * 4 * 2)
        adapter = Fixture()
        self.run_search(adapter, trials=1)
        self.assertEqual([x[0] for x in adapter.calls], ["ref", "native"])

    def test_missing_or_invalid_measurements_never_pass(self):
        for change in (
            {"passed": False},
            {"valid": False},
            {"overflow": 1},
            {"steps": 0},
            {"collision_updates": 999},
            {"shared_gpu": True},
            {"monitor_samples": 0},
            {"dt_ms": 1.1},
            {"reduction": "adaptive"},
            {"position_rms_mm": None},
            {"position_rms_mm": 0.51},
            {"wall_s": 4},
            {"rtf": 0},
            {"rtf": float("nan")},
        ):
            with self.subTest(change=change):
                result = self.run_search(Fixture(**change), options={"max_position_rms_mm": 0.5})
                self.assertIsNone(result.selected)
                self.assertIsNone(json.loads(result.to_json())["selected"])
        self.assertIsNone(self.run_search(Fixture(), options={"min_on_time_pct": 100}).selected)
        self.assertIsNone(self.run_search(Fixture(), options={"metric": "window"}).selected)

    def test_failed_baseline_prevents_ranking(self):
        class Failed(Fixture):
            def run(self, *args):
                return dict(super().run(*args), passed=False)

        adapter = Failed()
        result = self.run_search(adapter)
        self.assertIsNone(result.selected)
        self.assertEqual(len(adapter.calls), 1)
        self.assertEqual(len(result.data["baseline"]), 1)
        self.assertTrue(result.data["baseline_errors"])
        with TemporaryDirectory() as tmp:
            result.export(tmp)
            self.assertTrue(Path(tmp, "report.html").is_file())
            self.assertFalse(Path(tmp, "preset.json").exists())


if __name__ == "__main__":
    unittest.main()
