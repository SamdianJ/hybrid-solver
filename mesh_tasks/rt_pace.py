"""Run a real controller clock. Keep intentionally paced runs separate from throughput measurements."""

import argparse
import json
from time import perf_counter_ns, sleep
from unittest.mock import patch

import numpy as np
import warp as wp

import realtime as rt


class Paced(rt.Trial):
    def __init__(self, args, target):
        super().__init__(args)
        self.budget = round(rt.PERIOD * 1e9 / target)
        self.samples = []

    def begin(self):
        self.released = perf_counter_ns()
        if self.ticks == 0:
            self.epoch = self.released
        super().begin()

    def end(self):
        super().end()
        ready = perf_counter_ns()
        self.samples.append((self.released - self.epoch, ready - self.epoch))
        # Keep absolute deadlines. Never drop a control update or a physical step.
        remaining = self.epoch + self.ticks * self.budget - perf_counter_ns()
        if remaining > 0:
            sleep(remaining * 1e-9)


def timing(samples, budget):
    starts, finishes = samples.T
    assert len(starts) > 0 and starts[0] == 0
    assert np.all(starts < finishes) and np.all(finishes[:-1] <= starts[1:])
    due = (1 + np.arange(len(starts))) * budget
    assert (starts >= due - budget).all()
    late = np.maximum(0, finishes - due) * 1e-6
    return {
        "ticks": len(late),
        "budget_ms": budget * 1e-6,
        "misses": int((late > 0).sum()),
        "on_time_pct": 100 * float((late == 0).mean()),
        "p99_late_ms": float(np.percentile(late, 99)),
        "max_late_ms": float(late.max()),
        "end_late_ms": float(late[-1]),
        "p95_work_ms": float(np.percentile(finishes - starts, 95)) * 1e-6,
    }


def run(args, target):
    trial = Paced(args, target)
    root = rt.ROOT / "results/pace" / str(target)
    with patch.object(rt, "OUT", root), patch.object(rt, "Trial", return_value=trial):
        report = rt.experiment(args, save_metrics=False)
    out = root / args.trial / args.task / args.mode / str(args.seed)
    data = np.asarray(trial.samples, dtype=np.int64)
    report.update(target=target, timing=timing(data, trial.budget))
    np.save(out / "clock_ns.npy", data)
    (out / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print("RTF", round(report["rtf"], 6), "passed", report["passed"], report["timing"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(
        description="Use the arguments of realtime.py plus a wall-clock target.", allow_abbrev=False
    )
    p.add_argument("--target", type=float, required=True, choices=[0.8, 1.0])
    cfg, extra = p.parse_known_args()
    a = rt.parse_args(extra)
    wp.config.log_level = wp.LOG_WARNING
    wp.init()
    wp.set_device("cuda:0")
    run(a, cfg.target)
