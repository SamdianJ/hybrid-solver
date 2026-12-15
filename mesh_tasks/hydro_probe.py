"""Test ordered SDF compaction against Newton on identical live shape pairs."""

import json
import sys
from unittest.mock import patch

import numpy as np
import warp as wp

import hydro_cull
import realtime as rt


@wp.kernel(enable_backward=False)
def check_level(
    level: int,
    n: wp.array[int],
    src: wp.array[wp.vec3ui],
    m: wp.array[int],
    dst: wp.array[wp.vec3ui],
    stats: wp.array2d[int],
):
    i = wp.tid()
    if i == 0:
        stats[level, 0] += n[0]
        stats[level, 1] = wp.max(stats[level, 1], n[0])
        if n[0] != m[0] or n[0] > src.shape[0]:
            stats[level, 2] += 1
    if i < wp.min(n[0], m[0]):
        a, b = src[i], dst[i]
        if a[0] != b[0] or a[1] != b[1] or a[2] != b[2]:
            wp.atomic_add(stats, level, 3, 1)


class Probe(rt.Trial):
    def prepare(self, pipe, engine, contacts, ctrl, s, t):
        h = pipe.narrow_phase.hydroelastic_sdf
        self.stats = wp.zeros((5, 4), dtype=int)
        self.samples = []
        self.events = [wp.Event(enable_timing=True) for _ in range(6)]
        broad, refine = h._broadphase_sdfs, h._find_iso_voxels
        hydro_cull.install(pipe, bake=self.bake, native=self.native)
        fast_broad, fast_refine = h._broadphase_sdfs, h._find_iso_voxels
        self.fast_refine = fast_refine  # Own the scratch arrays after restoring the original pipeline.

        def remember(*args):
            self.broad_args = args

        def compare(*args):
            for j in range(3):
                wp.record_event(self.events[2 * j], external=True)
                (fast_broad if j == 1 else broad)(*self.broad_args)
                (fast_refine if j == 1 else refine)(*args)
                wp.record_event(self.events[2 * j + 1], external=True)
                buffers = zip(h.iso_buffer_counts, h.iso_buffer_records, strict=True)
                if j == 0:
                    self.base = [(wp.clone(n), wp.clone(x[: min(len(x), 262144)])) for n, x in buffers]
                if j == 1:
                    for i, (n, x) in enumerate(buffers):
                        m, y = self.base[i]
                        wp.launch(check_level, len(y), inputs=[i, m, y, n, x, self.stats])

        h._broadphase_sdfs, h._find_iso_voxels = remember, compare
        with wp.ScopedCapture() as cap:
            pipe.collide(s, contacts)
        self.probe = cap.graph
        h._broadphase_sdfs, h._find_iso_voxels = broad, refine

    def launch(self, graph, events):
        if self.ticks % 10 == 0:
            wp.capture_launch(self.probe)
            wp.synchronize_stream()
            self.probe_collisions += 1
            self.samples.append(
                [1000 * wp.get_event_elapsed_time(a, b) for a, b in zip(self.events[::2], self.events[1::2])]
            )
        super().launch(graph, events)


if __name__ == "__main__":
    wp.config.log_level = wp.LOG_WARNING
    wp.init()
    wp.set_device("cuda:0")
    task = sys.argv[1]
    flags = "--batch --capacity 384 --broad explicit --hydro-routes --grid 32768"
    args = rt.parse_args(["ordered", task, "--steps", "4" if task == "bowls" else "7", *flags.split()])
    probe = Probe(args)
    probe.bake = "--bake" in sys.argv[2:]
    probe.native = "--native" in sys.argv[2:]
    assert not (probe.bake and probe.native)
    with patch.object(rt, "Trial", return_value=probe), patch.object(rt, "OUT", rt.ROOT / "results/streams"):
        result = rt.experiment(args)
    times = np.array(probe.samples)[3:]
    values = probe.stats.numpy().T
    report = {
        "samples": len(probe.samples),
        "records": values[0].tolist(),
        "peaks": values[1].tolist(),
        "count_errors": values[2].tolist(),
        "order_errors": values[3].tolist(),
        "mean_us": times.mean(axis=0).tolist(),
        "median_us": np.median(times, axis=0).tolist(),
        "passed": result["passed"],
    }
    print(report)
    label = "native" if probe.native else "baked" if probe.bake else "ordered"
    (rt.ROOT / f"realtime/{label}_{task}.json").write_text(json.dumps(report, indent=2) + "\n")
    assert not values[2:].any() and result["passed"]
