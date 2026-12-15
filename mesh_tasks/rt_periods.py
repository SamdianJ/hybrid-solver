"""Export controller timings and check the published speed and latency without a simulator."""

import csv
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ARCHIVE = HERE / "results/rt/periods.npz"


def verify_clocks():
    folder = HERE / "realtime"
    if not (folder / "paced.csv").exists():
        return
    with (folder / "paced.csv").open() as f, np.load(folder / "paced.npz") as clocks:
        rows = list(csv.DictReader(f))
        assert len(rows) == len(clocks.files) and set(clocks) == {r["run"] for r in rows}
        for r in rows:
            starts, ends = clocks[r["run"]].T
            budget = round(5e6 / float(r["target"]))
            due = np.arange(1, len(ends) + 1) * budget
            assert len(ends) == int(r["ticks"]) and starts[0] == 0 and np.all(starts >= due - budget)
            assert np.all(starts < ends) and np.all(ends[:-1] <= starts[1:])
            late = np.maximum(ends - due, 0) / 1e6
            assert int(r["misses"]) == np.count_nonzero(late)
            expected = "sim_s rtf on_time_pct p99_late_ms max_late_ms end_late_ms p95_work_ms"
            np.testing.assert_allclose(
                [
                    len(ends) * 0.005,
                    len(ends) * 0.005 / float(r["wall_s"]),
                    100 * np.mean(late == 0),
                    np.percentile(late, 99),
                    late.max(),
                    late[-1],
                    np.percentile(ends - starts, 95) / 1e6,
                ],
                [float(r[k]) for k in expected.split()],
                err_msg=r["run"],
            )
    print(len(rows), "paced timing records checked")


def main():
    runs = {}
    for name in ("measurements", "alternatives"):
        with (HERE / "realtime" / (name + ".csv")).open() as f:
            for row in csv.DictReader(f):
                if name == "measurements":
                    if not row["p95_period_ms"]:
                        continue
                    key = "rt/" + "/".join(row[k] for k in ("trial", "task", "mode", "seed"))
                else:
                    if row["backend"] != "overlap":
                        continue
                    key = "flash/" + row["run"]
                assert key not in runs
                runs[key] = row
    if "--pack" in sys.argv:
        arrays = {k: np.load(HERE / "results" / k / "period_ms.npy") for k in runs}
        np.savez_compressed(ARCHIVE, **arrays)
    with np.load(ARCHIVE) as ticks:
        assert set(ticks) == set(runs)
        for key, row in runs.items():
            values = ticks[key]
            assert np.isfinite(values).all() and np.min(values) > 0
            np.testing.assert_allclose(
                [0.005 * len(values), 0.005 * len(values) / float(row["wall_s"]), np.percentile(values, 95)],
                [float(row[k]) for k in ("sim_s", "rtf", "p95_period_ms")],
                err_msg=key,
            )
            if row.get("slowest_second_rtf"):
                slowest = np.convolve(values, np.ones(200), mode="valid").max()
                np.testing.assert_allclose(1000 / slowest, float(row["slowest_second_rtf"]), err_msg=key)
    print(len(runs), "timing records checked")
    verify_clocks()


if __name__ == "__main__":
    main()
