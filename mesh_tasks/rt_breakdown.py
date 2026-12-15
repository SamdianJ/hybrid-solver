"""Time one ordinary Newton iteration and later iterations on the same real-time graph."""

import argparse
import itertools
import json
from contextlib import ExitStack
from unittest.mock import patch

import numpy as np
import warp as wp

import folded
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
                result = orig(*args, **kwargs)
                record(name)
                return result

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

        line, update, step = folded.grouped, folded.update, folded.step

        def search(*args, **kwargs):
            record("products")
            line(*args, **kwargs)
            record("search")

        def force(*args, **kwargs):
            record(self.phase + "_assemble")
            update(*args, **kwargs)
            record(self.phase + "_force")

        def advance(*args, **kwargs):
            step(*args, **kwargs)
            record(self.phase + "_direction")

        self.phase = "init"
        with ExitStack() as stack:
            stack.enter_context(patch.object(rt, "start_dynamics", start))
            stack.enter_context(patch.object(wp, "capture_while", unroll))
            stack.enter_context(patch.object(folded, "update", force))
            stack.enter_context(patch.object(folded, "step", advance))
            if mode == "hydro":
                from newton._src.geometry.contact_reduction_hydroelastic import (
                    HydroelasticContactReduction,
                )
                from newton._src.geometry.sdf_hydroelastic import HydroelasticSDF

                mark(HydroelasticContactReduction, "reduce", "reduce")
                mark(HydroelasticSDF, "launch", "hydro_end", "broad")
                mark(HydroelasticSDF, "_generate_contacts", "surface", "refine")
                mark(HydroelasticSDF, "_reduce_decode_contacts", "export")
            mark(rt.constraint, "make_constraint", "constraints", "collide")
            mark(folded, "solve", "newton", "pre")
            stack.enter_context(patch.object(folded, "grouped", search))
            mark(rt.forward, "_advance", "advance", "inverse")
            mark(rt.run_sharpa.nt.solvers.SolverMuJoCo, "_update_newton_state", "bodies")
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
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=3)
    p.add_argument("--mode", choices=("hydro", "sdf", "convex"), default="hydro")
    p.add_argument("--baked", action="store_true")
    p.add_argument("--cache-patches", action="store_true")
    cfg = p.parse_args()
    if cfg.cache_patches and not cfg.baked:
        p.error("--cache-patches requires --baked for this probe")
    if cfg.baked and cfg.mode != "hydro":
        p.error("This probe instruments the folded Newton loop used for baked hydroelastic bowls")
    wp.config.log_level = wp.LOG_WARNING
    wp.init()
    wp.set_device("cuda:0")
    label = f"breakdown_{cfg.mode}_{cfg.seed}"
    flags = "--keep-dt --branches --cone-threads 384 --fold-iterations"
    if cfg.baked:
        label = f"breakdown_baked_{cfg.seed}"
        flags = "--baked"
        if cfg.cache_patches:
            label = f"breakdown_patches_{cfg.seed}"
            flags += " --cache-patches"
    a = rt.parse_args([label, "bowls", "--mode", cfg.mode, "--seed", str(cfg.seed), *flags.split()])
    probe = Bench(a)
    folder = rt.ROOT / "results/streams"
    with patch.object(rt, "Trial", return_value=probe), patch.object(rt, "OUT", folder):
        out = rt.experiment(a)
    v = np.array(probe.samples)
    names = [*list(probe.times)[1:], "niter", "rows"]
    result = {"passed": out["passed"], "valid": out["valid"], "samples": len(v), "settings": vars(a)}
    assert out["valid"] and out["steps"] == 49200
    assert len(v) == 1223 and np.isfinite(v).all() and v.min() >= 0
    np.savez_compressed(folder / label / "samples.npz", values=v, names=names)
    for key, mask in [("all", v[:, -1] >= 0), ("few", v[:, -1] < 200), ("many", v[:, -1] >= 400)]:
        if not mask.any():
            continue
        result[key] = {"n": int(mask.sum())} | {
            k: [round(float(x), 3) for x in [values.mean(), np.median(values)]]
            for k, values in zip(names, v[mask].T, strict=True)
        }
    print(result)
    (rt.ROOT / f"realtime/{label}.json").write_text(json.dumps(result, indent=2) + "\n")
