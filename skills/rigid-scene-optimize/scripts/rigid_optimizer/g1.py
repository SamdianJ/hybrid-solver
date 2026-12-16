"""Evidence and isolated runner for the three hybrid-solver scenes."""

import gzip
import json
import os
import shutil
import subprocess
import sys
import time
from functools import lru_cache
from pathlib import Path

from .core import Candidate


@lru_cache(maxsize=1)
def catalog():
    with gzip.open(Path(__file__).with_name("catalog.json.gz")) as stream:
        return json.load(stream)


def geometry(scene, mode, *, instrumented_archive=False):
    if mode != "convex":
        return mode
    if instrumented_archive:
        return "original convex decomposition"
    return "rings" if scene == "bowls" else "swept"


def _launch(cmd, cwd, folder):
    """Only count other compute clients on the observed worker's actual GPU."""
    env = dict(
        os.environ,
        PYTHONDONTWRITEBYTECODE="1",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
    )
    smi = shutil.which("nvidia-smi")
    samples = []
    log = folder / "run.log"
    with (
        log.open("x") as f,
        subprocess.Popen(cmd, cwd=cwd, env=env, stdout=f, stderr=subprocess.STDOUT) as proc,
    ):
        try:
            while True:
                try:
                    code = proc.wait(timeout=4)
                    break
                except subprocess.TimeoutExpired:
                    if not smi:
                        continue
                try:
                    pids = subprocess.check_output(
                        [smi, "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader,nounits"],
                        timeout=3,
                        text=True,
                        stderr=subprocess.DEVNULL,
                    )
                except (subprocess.SubprocessError, OSError):
                    continue
                clients = [
                    [s.strip() for s in line.split(",")] for line in pids.splitlines() if line.count(",") == 1
                ]
                for gpu, pid in clients:
                    if pid == str(proc.pid):
                        samples.append((time.time(), any(g == gpu and p != pid for g, p in clients)))
                        break
        except BaseException:
            proc.kill()
            raise
    if code:
        raise RuntimeError(f"Simulation exited {code}. See {log}\n{log.read_text(errors='replace')[-600:]}")
    result = json.loads((folder / "result.json").read_text())
    if "wall_start_unix" in result:
        start = result["wall_start_unix"]
        samples = [(t, s) for t, s in samples if start <= t < start + result["wall_s"]]
    result["monitor_samples"] = len(samples)
    result["shared_gpu"] = any(shared for _, shared in samples)
    (folder / "gpu_samples.json").write_text(
        json.dumps([{"epoch": t, "shared_gpu": s} for t, s in samples], indent=2) + "\n"
    )
    return result


class G1:
    control_hz = 200

    def __init__(self, scene, mode, repo, python):
        self.scene, self.mode = scene, mode
        self.geometry = geometry(scene, mode)
        self.repo = Path(repo).expanduser().resolve()
        interpreter = shutil.which(os.path.expanduser(str(python or sys.executable)))
        self.python = os.path.abspath(interpreter) if interpreter else None
        self.key = f"{scene}/{mode}"
        if self.key not in catalog()["scenes"]:
            raise ValueError("Expected bowls, l1 or l2 with hydro, sdf or convex")
        self.data = catalog()["scenes"][self.key]
        proxy = ("--" + self.geometry,) if mode == "convex" else ()
        self.baseline = Candidate("baseline", flags=proxy)
        self.candidates = [
            Candidate(k, r["dt_ms"], r["reduction"], tuple(r["flags"]))
            for k, r in self.data["recipes"].items()
        ]

    def check_seed(self, seed):
        if type(seed) is not int or seed < 0:
            raise ValueError("Use a nonnegative integer seed")
        if self.scene != "bowls" and seed != 3:
            raise ValueError("Assembly uses seed 3 only")

    def _worker(self, kind, seed, folder, reference=None, flags=()):
        self.check_seed(seed)
        cwd = self.repo / "mesh_tasks"
        if not (cwd / "realtime.py").is_file() or not (self.repo / "mjwarp_tasks/unitree_g1").is_dir():
            raise ValueError("Live G1 runs need a hybrid-solver checkout. Set --repo to its root.")
        if not self.python:
            raise ValueError("Simulation interpreter missing. Check --python.")
        trace = "-"
        if reference:
            trace = str(reference / json.loads((reference / "result.json").read_text())["trace"])
        cmd = [
            self.python,
            str(Path(__file__).with_name("_worker.py")),
            str(folder),
            kind,
            self.scene,
            self.mode,
            str(seed),
            trace,
            *flags,
        ]
        return _launch(cmd, cwd, folder)

    def profile(self, seed, folder):
        return self._worker("profile", seed, folder)

    def run(self, candidate, seed, folder, reference, target):
        data = self._worker(
            "run" if target is None else str(target), seed, folder, reference, candidate.flags
        )
        args = data["args"]
        for key, expected in (
            ("rings", self.geometry == "rings"),
            ("swept", self.geometry == "swept"),
            ("mode", self.mode),
            ("task", self.scene),
            ("seed", seed),
            ("refresh", 1),
        ):
            if args[key] != expected:
                raise ValueError(f"Unexpected effective {key} in {folder}")
        position = "xyz" if self.scene == "bowls" else "nut"
        keep = (
            "dt_ms",
            "steps",
            "collision_updates",
            "overflow",
            "valid",
            "passed",
            "sim_s",
            "wall_s",
            "rtf",
            "p95_period_ms",
            "slowest_second_rtf",
            "monitor_samples",
            "shared_gpu",
            "gpu",
            "versions",
            "command",
            "carry_rms_mm",
            "tilt_rms_deg",
            "yaw_rms_deg",
            "contacts",
            "iterations",
            "peak_used",
            "peak_rows",
            "gpu_us",
        )
        row = {k: data[k] for k in keep if k in data}
        row.update(data.get("timing", {}))
        row["reduction"] = args["reduction"]
        if not data["passed"]:
            row["task_audit"] = data["audit"]
        if target is not None:
            row["command"] = row["command"].replace("realtime.py", "rt_pace.py", 1) + f" --target {target:g}"
        for suffix in ("rms_mm", "max_mm"):
            row["position_" + suffix] = data.get(position + "_" + suffix)
        return row
