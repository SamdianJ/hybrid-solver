"""Run one hybrid-solver rollout in its own interpreter, inside mesh_tasks/."""

import json
import sys
from importlib.metadata import version
from pathlib import Path

import numpy as np
import warp as wp


def profile(scene, mode, seed, root):
    import meshbench
    import profile_summary as summary
    import profile_tasks as tasks

    name, params = {
        "bowls": ("table_bowls", (4, False, seed)),
        "l1": ("sharpa", (14, False)),
        "l2": ("l2", (14, False, False)),
    }[scene]
    if mode == "convex":
        import convex_bowl
        import convex_threads

        meshbench.shapes = (convex_bowl if scene == "bowls" else convex_threads).shapes
    task = tasks.TASKS[name]
    task.OUT = root
    profiler = tasks.Profiler()
    profiler.no_progress = True
    task.run(mode, *params, profile=profiler)
    path = next(root.glob("*.npz"))
    profiler.save(root / (mode + "_timing.npz"))
    checker = summary.CHECKS[name]
    audit = checker.assess(checker.scene(), path)
    phases = [row for row, _ in summary.analyze(name, mode, path)]
    return {"passed": audit["passed"], "phases": phases, "audit": audit}


def measure(scene, mode, seed, root, kind, ref, flags):
    import realtime as rt
    import rt_pace
    import rt_summary

    args = rt.parse_args(["run", scene, "--mode", mode, "--seed", str(seed), "--no-progress", *flags])
    rt.ROOT = rt.OUT = root
    if kind == "run":
        rt.experiment(args)
    else:
        rt_pace.run(args, float(kind))
    metrics = next(root.rglob("metrics.json"))
    data = json.loads(metrics.read_text())
    path = next(metrics.parent.glob("*.npz"))
    periods = np.load(metrics.with_name("period_ms.npy"))
    if len(periods) != round(data["sim_s"] / rt.PERIOD) or not np.all(np.isfinite(periods) & (periods > 0)):
        raise ValueError("Invalid or incomplete controller timing")
    window = round(1 / rt.PERIOD)
    data["slowest_second_rtf"] = 1000 / np.convolve(periods, np.ones(window), mode="valid").max()
    if ref != "-" and data["passed"]:
        # Assembly uses feedback. Only the bowls have identical per-tick targets.
        data.update(rt_summary.compare(scene, Path(ref), path))
    data["trace"] = str(path.relative_to(root))
    data["command"] = rt_summary.command(vars(args))
    return data


def main():
    if not __debug__:
        raise RuntimeError("Python assertions must be enabled for physics checks.")
    output, kind, scene, mode, seed, ref, *flags = sys.argv[1:]
    root = Path(output)
    sys.path.insert(0, str(Path.cwd()))
    wp.config.log_level = wp.LOG_WARNING
    wp.init()
    wp.set_device("cuda:0")
    if kind == "profile":
        result = profile(scene, mode, int(seed), root)
    else:
        result = measure(scene, mode, int(seed), root, kind, ref, flags)
    result["gpu"] = wp.get_device().name
    result["versions"] = {k: version(k) for k in ("newton", "warp-lang", "mujoco", "mujoco-warp")}
    (root / "result.json").write_text(json.dumps(result, allow_nan=False, default=float) + "\n")


if __name__ == "__main__":
    main()
