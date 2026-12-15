"""Sample a rotating pair of physical steps of every third control interval on CUDA."""

import argparse
import time
from contextlib import ExitStack
from unittest.mock import patch

import numpy as np
import warp as wp
from mujoco_warp._src import constraint, forward, smooth, solver

import l2
import run_bowls
import run_sharpa
from sharpa import DT, PERIOD, ROOT

OUT = ROOT / "results/profile"
TASKS = {"sharpa": run_sharpa, "l2": l2, "table_bowls": run_bowls}


class Profiler:
    def __init__(self):
        self.events = []
        self.labels = []
        self.samples = []
        self.host = []

    def mark(self, name):
        self.labels.append(name)
        self.events.append(wp.Event(enable_timing=True))
        wp.record_event(self.events[-1], external=True)

    def prepare(self, pipe, engine, contacts, ctrl, s, t):
        # Only patch during capture. Replays use the same buffers and never take extra steps.
        with ExitStack() as context:

            def before(obj, method, label):
                original = getattr(obj, method)

                def wrapped(*args, **kwargs):
                    self.mark(label)
                    return original(*args, **kwargs)

                context.enter_context(patch.object(obj, method, wrapped))

            before(pipe.narrow_phase, "launch_custom_write", "narrow")
            if pipe.narrow_phase.hydroelastic_sdf is not None:
                before(pipe.narrow_phase.hydroelastic_sdf, "launch", "hydro")
                before(pipe.narrow_phase.hydroelastic_sdf, "_generate_contacts", "surface")
                before(pipe.narrow_phase.hydroelastic_sdf, "_reduce_decode_contacts", "reduce")
            narrow = pipe.narrow_phase
            if not narrow.has_meshes and narrow.has_generic_convex_pairs:
                launch = wp.launch

                def convex_launch(*args, **kwargs):
                    kernel = kwargs.get("kernel")
                    if kernel is not None:
                        if kernel is narrow.narrow_phase_kernel:
                            self.mark("gjk_mpr")
                        elif kernel is narrow.narrow_phase_mpr_kernel:
                            self.mark("mpr")
                        elif kernel is narrow.narrow_phase_gjk_kernel:
                            self.mark("gjk")
                        elif kernel is narrow.narrow_phase_manifold_kernel:
                            self.mark("manifold")
                    return launch(*args, **kwargs)

                context.enter_context(patch.object(wp, "launch", convex_launch))
            before(engine, "_convert_contacts_to_mjwarp", "convert")
            before(engine, "_mujoco_warp_step", "position")
            before(constraint, "make_constraint", "constraint")
            before(smooth, "transmission", "dynamics")
            before(solver, "solve", "solve_init")
            before(wp, "capture_while", "iterations")
            before(forward, "implicit", "integrate")
            before(engine, "_update_newton_state", "output")
            with wp.ScopedCapture() as cap:
                for src, dst in ((s, t), (t, s)):
                    self.mark("empty")
                    self.mark("broad")
                    src.clear_forces()
                    pipe.collide(src, contacts)
                    self.mark("input")
                    engine.step(src, dst, ctrl, contacts, DT)
                self.mark("end")
        self.graph = cap.graph
        n = len(self.labels) // 2
        assert self.labels[:n] == self.labels[n:-1] and self.labels.count("iterations") == 2, self.labels
        self.labels = self.labels[:n]
        print("Trace", self.labels, flush=True)

    def begin(self):
        self.start = time.perf_counter()

    def launch(self, graph, events):
        self.control = time.perf_counter() - self.start
        wp.record_event(events[0])
        count = round(PERIOD / DT / 2)
        sample = len(self.samples) % count if len(self.host) % 3 == 0 else -1
        for i in range(count):
            wp.capture_launch(self.graph if i == sample else graph)
        wp.record_event(events[1])

    def end(self):
        elapsed = time.perf_counter() - self.start
        if len(self.host) % 3 == 0:
            row = [wp.get_event_elapsed_time(a, b) for a, b in zip(self.events, self.events[1:])]
            self.samples.append(np.reshape(row, (2, -1)))
        self.host.append((self.control, elapsed))

    def save(self, path):
        np.savez_compressed(
            path, labels=self.labels, gpu_ms=self.samples, host_s=self.host, pairs=np.arange(len(self.samples)) % 5
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=TASKS)
    p.add_argument("mode", choices=("sdf", "convex", "hydro"))
    args = p.parse_args()
    wp.config.log_level = wp.LOG_WARNING
    wp.init()
    wp.set_device("cuda:0")
    task = TASKS[args.task]
    task.OUT = OUT / args.task
    profile = Profiler()
    params = {"sharpa": (14, False), "l2": (14, False, False), "table_bowls": (4, False, 3)}
    task.run(args.mode, *params[args.task], profile=profile)
    profile.save(task.OUT / (args.mode + "_timing.npz"))
