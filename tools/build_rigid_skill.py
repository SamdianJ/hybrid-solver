"""Refresh the bundled measurements and website ZIP. Optionally build a wheel."""

import argparse
import csv
import gzip
import hashlib
import json
import shlex
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SKILL = ROOT / "skills/rigid-scene-optimize"
DATA = ROOT / "mesh_tasks"
SNAPSHOT = SKILL / "scripts/rigid_optimizer/catalog.json.gz"
DOWNLOAD = ROOT / "downloads" / (SKILL.name + ".zip")
SCENES = {"sharpa": "l1", "l2": "l2", "table_bowls": "bowls"}
LAYOUTS = range(301, 317)
SENSITIVE = (3, 200, 201, 203)


def variants(scene, mode):
    """Key, CLI shorthand, registered repeat group, layout group, stress group."""
    bowls = scene == "bowls"
    hydro = bowls and mode == "hydro"
    convex = bowls and mode == "convex"
    yield "fixed", "--fixed-rt", "fixedRt", "pipelineCheck" if hydro else "fixedRtCheck", "Pipe"
    if hydro or convex:
        yield "baked", "--baked", "baked", "bakedCheck" if hydro else "convexRepeatCheck", "Bake"
    if not convex:
        yield "terms", "--keep-dt --contact-terms", "terms", "", ""
    yield "keep", "--keep-dt", "keep", "", ""
    if hydro:
        prefix = "--baked --cache-patches"
        for name, extra, trial, stress in (
            ("cache", "", "patch", "Cache"),
            ("adaptive-pipe", " --reduction adaptive --pipeline-dynamics", "patchMixPipe", "MixPipe"),
            ("adaptive", " --reduction adaptive", "patchMix", "Reduce"),
            ("nine", " --steps 9", "patchNine", "Nine"),
            ("eight", " --steps 8", "patchEight", "Eight"),
            ("six", " --steps 6 --pipeline-dynamics", "patchSix", "Six"),
        ):
            yield name, prefix + extra, trial, trial + "Check", stress
    if bowls or mode == "hydro" or (scene == "l2" and mode == "sdf"):
        yield "preset", "--preset", "stable", "hold", ""
    yield "quick", "--low-latency", "quick", "fast", "Quick"


def signature(row):
    # The same label can denote different settings in the two timing protocols.
    args = shlex.split(row["command"])[4:]
    for option in ("--seed", "--target"):
        if option in args:
            i = args.index(option)
            del args[i : i + 2]
    return [k for k in args if k != "--no-progress"]


def sample(row, raw=None):
    raw = raw or row
    out = {key: int(raw[key]) for key in ("steps", "collision_updates", "overflow")}
    out.update({k: str(raw[k]) == "True" for k in ("valid", "passed")})
    out.update(
        trial=row["trial"],
        seed=int(row["seed"]),
        shared_gpu=row["shared_gpu"] != "False",
        monitor_samples=int(row["monitor_samples"] or 0),
        reduction=row.get("reduction") or raw["args"]["reduction"],
    )
    for key in (
        "rtf",
        "dt_ms",
        "sim_s",
        "wall_s",
        "p95_period_ms",
        "slowest_second_rtf",
        "carry_rms_mm",
        "target",
        "on_time_pct",
        "max_late_ms",
        "tilt_rms_deg",
        "yaw_rms_deg",
    ):
        if row.get(key):
            out[key] = float(row[key])
    for suffix in ("rms_mm", "max_mm"):
        val = row.get("xyz_" + suffix) or row.get("nut_" + suffix)
        if val:
            out["position_" + suffix] = float(val)
    return out


def catalog():
    paths = (
        "realtime/measurements.csv",
        "realtime/paced.csv",
        "realtime/paced.json",
        "profiling/summary.csv",
    )
    sources = {p: hashlib.sha256((DATA / p).read_bytes()).hexdigest() for p in paths}
    with (DATA / paths[0]).open() as f:
        runs = list(csv.DictReader(f))
    with (DATA / paths[1]).open() as f:
        paced = list(csv.DictReader(f))
    raw = json.loads((DATA / paths[2]).read_text())
    scenes = {}
    with (DATA / paths[3]).open() as f:
        for r in csv.DictReader(f):
            key = SCENES[r["task"]] + "/" + r["mode"]
            item = scenes.setdefault(key, {"phases": [], "passed": r["passed"] == "True"})
            item["phases"].append(
                {
                    "phase": r["phase"],
                    **{
                        k: float(v)
                        for k, v in r.items()
                        if k not in ("task", "mode", "phase", "passed", "baseline_passed")
                    },
                }
            )
    for key, item in scenes.items():
        scene, mode = key.split("/")
        rows = {(r["trial"], int(r["seed"])): r for r in runs if (r["task"], r["mode"]) == (scene, mode)}
        clock = [r for r in paced if (r["task"], r["mode"]) == (scene, mode)]
        item["baseline"] = [sample(rows["fresh" + str(i), 3]) for i in (1, 2, 3)]
        item["recipes"] = {}
        for name, flags, trial, check, arm in variants(scene, mode):
            base = rows[trial + "1", 3]
            params = signature(base)
            groups = {"default": [(trial + str(i), 3) for i in (1, 2, 3)]}
            if (
                scene == "bowls"
                and check
                and (mode == "hydro" or (mode == "convex" and name in ("fixed", "baked")))
            ):
                groups["layouts"] = [(check, n) for n in LAYOUTS]
            if key == "bowls/hydro" and arm:
                groups["stress"] = [("stress" + arm + str(i), n) for n in SENSITIVE for i in range(1, 7)]
            recipe = {
                "flags": flags.split(),
                "expanded": params,
                "dt_ms": float(base["dt_ms"]),
                "reduction": base["reduction"],
            }
            for group, ids in groups.items():
                for idx in ids:
                    if signature(rows[idx]) != params:
                        raise ValueError(f"Different settings for {key} {idx}")
                recipe[group] = [sample(rows[idx]) for idx in ids]
            recipe["paced"] = [sample(r, raw[r["run"]]) for r in clock if signature(r) == params]
            recipe["other_failures"] = [
                f"{r['trial']}/{r['seed']}"
                for r in rows.values()
                if r["passed"] == "False"
                and signature(r) == params
                and not any((r["trial"], int(r["seed"])) in g for g in groups.values())
            ]
            item["recipes"][name] = recipe
    return {"gpu": "NVIDIA GeForce RTX 5070 Ti Laptop GPU", "sources": sources, "scenes": scenes}


def snapshot():
    data = json.dumps(catalog(), allow_nan=False, separators=(",", ":"), sort_keys=False).encode()
    return gzip.compress(data, mtime=0)


def build(dest=None):
    DOWNLOAD.parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        source = Path(tmp) / SKILL.name
        shutil.copytree(
            SKILL,
            source,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.egg-info", "dist", "build", ".*"),
        )
        with zipfile.ZipFile(DOWNLOAD, "w") as out:
            for path in sorted(source.rglob("*")):
                if path.is_file():
                    # Keep the download identical across checkouts with different file mtimes.
                    info = zipfile.ZipInfo(path.relative_to(tmp).as_posix())
                    info.external_attr = 0o100644 << 16
                    out.writestr(info, path.read_bytes(), compress_type=zipfile.ZIP_DEFLATED)
        if dest is None:
            return
        dest.mkdir(exist_ok=True, parents=True)
        if dest.resolve() != DOWNLOAD.parent:
            shutil.copyfile(DOWNLOAD, dest / DOWNLOAD.name)
        subprocess.run(
            [
                sys.executable,
                "-m",
                "build",
                "--wheel",
                "--no-isolation",
                "--outdir",
                str(dest.resolve()),
                str(source),
            ],
            check=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dist", type=Path, help="Also build ZIP and wheel into this directory")
    args = parser.parse_args()
    SNAPSHOT.write_bytes(snapshot())
    build(args.dist)
