"""Rebuild the article figures and paired comparisons from committed measurements."""

import argparse
import csv
import json
from io import StringIO
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
ENGLISH = False
DATA = HERE.parents[1] / "mesh_tasks"
INK, TEAL, RUST, LIGHT, GRAY = "#172f46", "#007c78", "#c15426", "#dde7ed", "#526879"
plt.rcParams.update({
    "font.family": ["DejaVu Sans", "Noto Sans CJK JP"], "font.size": 12,
    "text.color": INK, "xtick.color": GRAY, "ytick.color": INK,
    "axes.spines.top": False, "axes.spines.right": False, "axes.spines.bottom": False,
    "axes.spines.left": False, "xtick.major.size": 0, "ytick.major.size": 0,
    "svg.hashsalt": "hybrid-solver", "svg.fonttype": "path",
})


def read(name):
    with (DATA / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def tr(zh, en):
    return en if ENGLISH else zh


def save(fig, name):
    svg = StringIO()
    fig.savefig(svg, format="svg", bbox_inches="tight", pad_inches=0.24, metadata={"Date": None})
    folder = HERE.parents[1] / "en/blog/methods" if ENGLISH else HERE
    folder.mkdir(parents=True, exist_ok=True)
    (folder / name).write_text(svg.getvalue().replace(" \n", "\n"), encoding="utf-8")
    plt.close(fig)


def profile():
    data = {(r["task"], r["mode"]): r for r in read("profiling/summary.csv") if r["phase"] == "all"}
    fig, ax = plt.subplots(figsize=(11, 5.4))
    tasks = [("table_bowls", tr("双手叠碗", "Bowls")), ("sharpa", tr("原位旋拧", "L1")),
             ("l2", tr("取料装配", "L2"))]
    modes = [("hydro", tr("水弹性", "Hydro")), ("sdf", "SDF"), ("convex", tr("凸包", "Convex"))]
    modules = tr(["碰撞", "求解", "其他"], ["Collision", "Solve", "Other"])
    for j, (task, title) in enumerate(tasks):
        for i, (mode, label) in enumerate(modes):
            row = data[task, mode]
            y = 3.5 * j + i
            collision, solver = float(row["collision_pct"]), float(row["solver_pct"])
            left = 0
            for width, color, key in zip([collision, solver, 100 - collision - solver],
                                         [TEAL, INK, LIGHT], modules):
                ax.barh(y, width, left=left, height=.76, color=color, label=key if y == 0 else None)
                ax.text(left + width / 2, y, f"{width:.1f}", ha="center", va="center",
                        color=INK if color == LIGHT else "white", fontsize=11)
                left += width
            if i == 1:
                ax.text(-31, y, title, va="center", weight="bold")
            ax.text(-3, y, label, ha="right", va="center", color=GRAY)
            failed = row["passed"] != "True"
            ax.text(120, y, f"{float(row['gpu_us']):,.1f}", ha="right", va="center",
                    color=RUST if failed else INK)
            if failed:
                ax.text(121, y, "*", va="center", color=RUST)
    ax.legend(ncol=3, loc="lower left", bbox_to_anchor=(.2, 1.046), frameon=False, borderaxespad=0)
    ax.text(120, -1.22, tr("GPU μs / 步", "GPU µs / step"), ha="right", weight="bold")
    ax.text(-31, -1.22, tr("模块占比  /  %", "GPU time (%)"), weight="bold")
    ax.set(xlim=(-31, 124), ylim=(9.5, -.5))
    ax.axis("off")
    save(fig, "profile.svg")


def column(rows, key):
    return np.array([float(r[key]) for r in rows])


def paired(bowls):
    seeds = range(301, 317)
    for start, end in [("bakedCheck", "patchCheck"), ("pipelineBaseCheck", "pipelineCheck"),
                       ("patchCheck", "patchMixCheck")]:
        a, b = [column([bowls[group, s] for s in seeds], "rtf") for group in (start, end)]
        print(start, end, np.median(a), np.median(b), "paired", np.median(b/a), "faster", sum(b > a))
    full = [bowls["pipelineCheck", s] for s in seeds]
    reduced = [bowls["patchMixPipeCheck", s] for s in seeds]
    for a, b in zip(full, reduced):
        assert a["passed"] == b["passed"] == "True" and a["reference"] == b["reference"] == "ref"
        assert a["command"].replace("pipelineCheck", "patchMixPipeCheck").replace(
            "--reduction off", "--reduction adaptive") == b["command"]
    for group in (full, reduced):
        for key in ("rtf", "contacts", "iterations", "carry_rms_mm", "p95_period_ms", "slowest_second_rtf"):
            values = column(group, key)
            print(group[0]["trial"], key, "min/median/max", np.percentile(values, [0, 50, 100]))
    speed = column(reduced, "rtf") / column(full, "rtf")
    error = column(reduced, "carry_rms_mm") - column(full, "carry_rms_mm")
    print("Paired RTF ratios", np.percentile(speed, [0, 25, 50, 75, 100]), "faster", sum(speed > 1))
    sensitivity = [np.median(np.delete(speed, i)) for i in range(len(speed))]
    print("Leave-one-out median range", min(sensitivity), max(sensitivity))
    print("Paired RMS change (mm)", np.median(error), "larger", sum(error > 0))
    for group in (full, reduced):
        print(group[0]["trial"], "all 1s windows >=0.8", sum(column(group, "slowest_second_rtf") >= .8))

    fig, axes = plt.subplots(1, 2, figsize=(11, 6.5), sharey=True, gridspec_kw={"wspace": .18})
    for ax, key, title, ticks in [
        (axes[0], "slowest_second_rtf", tr("最慢连续一秒的 RTF   /   越大越好", "Slowest 1 s RTF · higher is better"),
         np.arange(.7, 1.01, .05)),
        (axes[1], "carry_rms_mm", tr("搬运碗心 RMS 差   /   mm   ·   越小越好", "Carry RMS (mm) · lower is better"),
         np.arange(0, .41, .1)),
    ]:
        x, z = column(full, key), column(reduced, key)
        ax.set_title(title, pad=14, loc="left", color=INK, size=13)
        ax.set(yticks=list(seeds), ylim=(316.6, 300.4), xticks=ticks, xlim=(ticks[0]-.01, ticks[-1]+.01))
        ax.grid(axis="x", color=LIGHT)
        ax.hlines(list(seeds), x, z, lw=2, color="#b4c5ce")
        ax.scatter(x, list(seeds), color=INK, label=tr("保留全部原生接触", "All native contacts"), zorder=3)
        ax.scatter(z, list(seeds), marker="D", color=RUST, label=tr("附加自适应归约", "Adaptive reduction"), zorder=3)
    axes[0].axvline(.8, ls="--", color=TEAL, lw=1.5, label=tr("0.8× 门槛", "0.8× threshold"))
    axes[0].set_ylabel(tr("初始摆位种子", "Layout seed"), labelpad=10, color=GRAY)
    fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, loc="upper center",
               bbox_to_anchor=(.5, .055), ncol=3)
    save(fig, "paired.svg")


def deadlines():
    rows = read("realtime/paced.csv")
    for target in ("0.8", "1.0"):
        runs = [r for r in rows if r["target"] == target and r["trial"] in ("quick", "quick2", "quick3")]
        assert len(runs) == 27 and all(r["passed"] == "True" for r in runs)
        print(target, "low latency", sum(column(runs, "misses")), "misses in", sum(column(runs, "ticks")),
              "ticks, max delay (ms)", max(column(runs, "max_late_ms")))
    fig, axes = plt.subplots(3, 1, figsize=(11, 6), sharex=True, gridspec_kw={"hspace": .68})
    with np.load(DATA / "realtime/paced.npz") as clocks:
        for i, trial in enumerate(("fixedRt", "six", "quick")):
            start, end = clocks[f"1.0/{trial}/bowls/hydro/3"].T
            budget = 5_000_000
            late = np.maximum(0, end - budget * np.arange(1, len(end) + 1)) / 1e6
            missed = late > 0
            short = missed & (end - start <= budget)
            edges = np.flatnonzero(np.diff(np.r_[False, missed, False]))
            print(trial, "misses", sum(missed), "work <= 5ms", sum(short),
                  "of which previous tick late", sum(short[1:] & missed[:-1]),
                  "longest streak", max(edges[1::2] - edges[::2], default=0), "peak at", .005 * (late.argmax()+1))
            ax, limit, color = axes[i], [200, 5, 1.5][i], [INK, TEAL, RUST][i]
            maxima = late.reshape(-1, 20).max(axis=1)
            ax.bar(.05 + .1 * np.arange(len(maxima)), maxima, width=.098, color=color)
            ax.set(xlim=(0, 24.6), ylim=(0, limit), yticks=[0, limit / 2, limit], xticks=np.arange(0, 25, 3))
            ax.set_axisbelow(True)
            ax.grid(color=LIGHT)
            ax.set_ylabel("ms", rotation=0, labelpad=17, va="center", color=GRAY)
            steps = [10, 6, 4][i]
            ax.set_title(tr(f"{steps} 子步   ·   {5 / steps:.3f} ms / 步",
                            f"{steps} steps   ·   {5 / steps:.3f} ms / step"), loc="left",
                         color=color, fontsize=13, weight="bold")
            misses, on_time = np.count_nonzero(late), 100*np.mean(late == 0)
            summary = tr(f"{misses:,} 次超时     按期 {on_time:.2f}%     最大延迟 {late.max():.2f} ms",
                         f"{misses:,} late     {on_time:.2f}% on time     Max lag {late.max():.2f} ms")
            ax.set_title(summary, loc="right", color=GRAY, fontsize=11)
    axes[-1].set_xlabel(tr("仿真时间  /  s", "Simulated time (s)"), color=GRAY)
    save(fig, "deadlines.svg")


def tables(rows, bowls):
    targets = [r for r in rows if r["trial"] in ("fixedRt1", "fixedRt2", "fixedRt3")]
    print(len(targets), "fixed runs, RTF >= 0.8 / >= 1, all 1s >= 0.8, P95 <= 6.25ms",
          sum(column(targets, "rtf") >= .8), sum(column(targets, "rtf") >= 1),
          sum(column(targets, "slowest_second_rtf") >= .8), sum(column(targets, "p95_period_ms") <= 6.25))
    for task in ("bowls", "l1", "l2"):
        for mode in ("hydro", "sdf", "convex"):
            group = [r for r in rows if r["task"] == task and r["mode"] == mode]
            baseline, fixed = [[r for r in group if r["trial"] in {name + str(i) for i in (1, 2, 3)}]
                               for name in ("fresh", "fixedRt")]
            assert len(baseline) == len(fixed) == 3 and all(r["passed"] == "True" for r in baseline + fixed)
            a, b = [np.median(column(g, "rtf")) for g in (baseline, fixed)]
            rms = column(fixed, "carry_rms_mm" if task == "bowls" else "nut_rms_mm")
            print(task, mode, f"{a:.3f} → {b:.3f} ({b/a:.2f}×)",
                  f"P95 {np.median(column(fixed, 'p95_period_ms')):.2f} ms, RMS {np.median(rms):.3f} mm")
    probe = json.loads((DATA / "bowl_experiments/force_probe_10_3.json").read_text())
    for name in ("repeat", "reduce", "adaptive"):
        item = probe[name]
        print(name, item["contacts"], item["force_N"]["release_rms"], item["torque_Nm"]["release_rms"])
    for name in ("bakeRef", "bakeJac", "bakeEarly", "bakeOut", "bakeRaw", "bakeRed", "bakeNet",
                 "bakeGate", "bakeRes", "baked", "bakeMix"):
        group = [bowls[name + str(i), 3] for i in (1, 2, 3)]
        print(name, *(round(float(np.median(column(group, key))), 4)
                      for key in ("rtf", "contacts", "iterations", "carry_rms_mm")))
    flash = [r for r in read("realtime/alternatives.csv") if r["control"].startswith("baked")
             and r["dt_ms"] == "0.5" and r["backend"] == "overlap"]
    for seeds in ([3], range(200, 208)):
        group = [r for r in flash if int(r["seed"]) in seeds]
        control = [bowls[r["control"], int(r["seed"])] for r in group]
        a, b = column(control, "rtf"), column(group, "rtf")
        print("FlashNeRD", len(group), "pairs", np.median(a), np.median(b), np.percentile(b/a, [0, 50, 100]),
              np.median(column(group, "learned_fraction")), np.median(column(group, "matched_carry_rms_mm")))
    for name in ("stressPipe", "stressMixPipe", "stressQuick", "stressSix"):
        trials = [bowls[name + str(i), s] for i in range(1, 7) for s in (3, 200, 201, 203)]
        passed = [r for r in trials if r["passed"] == "True"]
        print(name, len(passed), np.median(column(trials, "rtf")), min(column(trials, "slowest_second_rtf")),
              np.median(column(passed, "carry_rms_mm")))
    ratios = {(i, seed): float(bowls[f"stressMixPipe{i}", seed]["rtf"]) /
              float(bowls[f"stressPipe{i}", seed]["rtf"]) for i in range(1, 7) for seed in (3, 200, 201, 203)}
    print("Stress ratios, all / excluding two reruns", np.median(list(ratios.values())),
          np.median([v for k, v in ratios.items() if k not in {(5, 200), (6, 203)}]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--english", action="store_true", help="Write figures for the English article")
    ENGLISH = parser.parse_args().english
    if ENGLISH:
        plt.rcParams["font.family"] = ["DejaVu Sans"]
    measurements = read("realtime/measurements.csv")
    hydro = {(r["trial"], int(r["seed"])): r for r in measurements
             if r["task"] == "bowls" and r["mode"] == "hydro"}
    tables(measurements, hydro)
    profile()
    paired(hydro)
    deadlines()
