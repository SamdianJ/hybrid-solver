"""Compare serial and overlapped hydroelastic/table contact sets at the same poses."""

import json
import sys
from contextlib import nullcontext
from unittest.mock import patch

import numpy as np
import warp as wp

import realtime as rt


class CollisionProbe(rt.Trial):
    def prepare(self, pipe, engine, contacts, ctrl, s, t):
        self.samples = []
        self.records = []
        with wp.ScopedCapture() as cap:
            for split in (False, True, False):
                with rt.split_table(pipe.narrow_phase) if split else nullcontext():
                    pipe.collide(s, contacts)
                self.records.append(
                    [
                        wp.clone(getattr(contacts, "rigid_contact_" + field))
                        for field in ("count", "shape0", "shape1", "point0", "normal", "stiffness")
                    ]
                )
        self.graph = cap.graph

    def launch(self, graph, events):
        if self.ticks % 10 == 0:
            wp.capture_launch(self.graph)
            self.probe_collisions += 3
            sample = []
            for record in self.records:
                n = int(record[0].numpy()[0])
                pairs = np.column_stack([x.numpy()[:n] for x in record[1:]])
                assert n < self.max_contacts and np.isfinite(pairs).all()
                # Hash keys are shape pairs. Compare the set of participating pairs and
                # the full sorted list separately, including point, normal and stiffness.
                sample.append(pairs[np.lexsort(pairs.T[::-1])])
            self.samples.append(sample)
        super().launch(graph, events)

    def report(self):
        data = {"samples": len(self.samples)}
        for i, key in [(1, "split"), (2, "repeat")]:
            points, pairs, counts, diffs = 0, 0, 0, []
            for row in self.samples:
                v, w = row[0], row[i]
                points += int(not np.array_equal(v, w))
                counts += int(len(v) != len(w))
                pairs += int(set(map(tuple, v[:, :2])) != set(map(tuple, w[:, :2])))
                diffs.append(abs(len(v) - len(w)))
            data[key] = {
                "contact_difference_frames": points,
                "count_difference_frames": counts,
                "shape_pair_difference_frames": pairs,
                "max_delta_count": max(diffs),
            }
        return data


if __name__ == "__main__":
    wp.config.log_level = wp.LOG_WARNING
    wp.init()
    wp.set_device("cuda:0")
    task = sys.argv[1]
    assert task in ("bowls", "l2")
    opts = [
        "--steps",
        "4" if task == "bowls" else "8",
        "--capacity",
        "384",
        "--batch",
        "--broad",
        "explicit",
        "--hydro-routes",
        "--grid",
        "32768",
        "--compact",
    ]
    args = rt.parse_args(["concurrent", task, *opts])
    probe = CollisionProbe(args)
    with patch.object(rt, "Trial", return_value=probe), patch.object(rt, "OUT", rt.ROOT / "results/streams"):
        result = rt.experiment(args)
    report = probe.report()
    report["passed"] = result["passed"]
    path = rt.ROOT / f"realtime/split_{task}.json"
    path.write_text(json.dumps(report, indent=2) + "\n")
    print(report)
