"""Time one ordinary Newton iteration and later iterations on the same real-time graph."""

import itertools
import json
from contextlib import ExitStack
from unittest.mock import patch

import numpy as np
import warp as wp
from mujoco_warp._src import solver

import realtime as rt


class Bench(rt.Trial):
    def capture(self, model, mode, mx):
        # Only instrument the last physical step of each 5 ms graph.
        self.times = {}
        self.active = False
        self.measure = False
        self.samples = []
        self.idx = -1

        def record(name):
            if not self.active or not self.measure:
                return
            assert name not in self.times
            event = wp.Event(enable_timing=True)
            self.times[name] = event
            wp.record_event(event, external=True)

        def mark(obj, method, name, first=None):
            orig = getattr(obj, method)

            def tagged(*args, **kwargs):
                if first:
                    record(first)
                orig(*args, **kwargs)
                record(name)

            stack.enter_context(patch.object(obj, method, tagged))

        original = rt.start_dynamics

        def start(m, d, stream):
            self.idx += 1
            self.active = self.measure = self.idx == self.args.steps - 1
            record("0")
            original(m, d, stream)

        capture = wp.capture_while

        def unroll(condition, while_body, **kw):
            if self.active:
                record("init")
                self.phase = "iter"
                # Every new solve starts with nsolving=1. Keep its convergence check
                # in the unrolled iteration, then continue with the same condition.
                while_body(**kw)
                record("first")
                self.measure = False
            capture(condition, while_body=while_body, **kw)
            if self.active:
                self.measure = True
                record("tail")

        chol = solver._cholesky_factorize_solve

        def cholesky(*args, **kwargs):
            record(self.phase + "_matrix")
            chol(*args, **kwargs)
            record(self.phase + "_solve")

        update = solver._update_constraint

        def force(*args, **kwargs):
            update(*args, **kwargs)
            record(self.phase + "_force")

        self.phase = "init"
        with ExitStack() as stack:
            stack.enter_context(patch.object(rt, "start_dynamics", start))
            stack.enter_context(patch.object(wp, "capture_while", unroll))
            stack.enter_context(patch.object(solver, "_update_constraint", force))
            stack.enter_context(patch.object(solver, "_cholesky_factorize_solve", cholesky))
            mark(rt.constraint, "make_constraint", "constraints", "collide")
            mark(solver, "_solve", "newton", "pre")
            mark(solver, "init_context", "context", "setup")
            mark(solver, "_linesearch_iterative", "search", "mvjv")
            mark(rt, "finish_dynamics", "implicit")
            result = super().capture(model, mode, mx)
        assert "first" in self.times, self.times
        return result

    def end(self):
        super().end()
        if self.ticks % 4 == 0 and self.ticks >= 30:
            events = list(self.times.values())
            us = [wp.get_event_elapsed_time(x, y) * 1000 for x, y in itertools.pairwise(events)]
            self.samples.append([*us, int(self.data.solver_niter.numpy()[0]), int(self.data.nefc.numpy()[0])])


if __name__ == "__main__":
    wp.config.log_level = wp.LOG_WARNING
    wp.init()
    wp.set_device("cuda:0")
    flags = (
        "timing bowls --capacity 384 --batch --broad explicit --hydro-routes --grid 32768 "
        "--tile32 --overlap --compact --tree --split-table --ls-threads 128 --compact-hydro --residual"
    )
    a = rt.parse_args(flags.split())
    probe = Bench(a)
    with patch.object(rt, "Trial", return_value=probe), patch.object(rt, "OUT", rt.ROOT / "results/streams"):
        out = rt.experiment(a)
    v = np.array(probe.samples)
    names = [*list(probe.times)[1:], "niter", "rows"]
    result = {"passed": out["passed"], "samples": len(v), "settings": vars(a)}
    for key, mask in [("all", v[:, -1] >= 0), ("few", v[:, -1] < 200), ("many", v[:, -1] >= 400)]:
        if not mask.any():
            continue
        result[key] = {"n": int(mask.sum())} | {
            k: [round(float(x), 3) for x in [values.mean(), np.median(values)]]
            for k, values in zip(names, v[mask].T, strict=True)
        }
    print(result)
    (rt.ROOT / f"realtime/{a.trial}.json").write_text(json.dumps(result, indent=2) + "\n")
