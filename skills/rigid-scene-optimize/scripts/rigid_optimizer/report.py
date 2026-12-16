"""Portable decision records and human-readable reports."""

import json
from copy import deepcopy
from dataclasses import dataclass
from html import escape
from pathlib import Path


def fmt(x, digits=3):
    return "—" if x is None else f"{x:.{digits}f}"


@dataclass
class Result:
    data: dict

    def __post_init__(self):
        if self.data["source"] == "archive":
            self.data = deepcopy(self.data)

    @property
    def selected(self):
        return self.data.get("selected")

    def to_json(self):
        return json.dumps(self.data, ensure_ascii=False, allow_nan=False, indent=2) + "\n"

    def text(self):
        d = self.data
        lines = [f"{d['source']} | {title(d)} | {d.get('gpu') or 'device unspecified'}"]
        if "phases" in d:
            lines.append(f"task passed={d['passed']} | step budget {fmt(d['budget_us'], 1)} µs")
            lines.append("  ".join(f"{k} {v:.1f}%" for k, v in d["stages_pct"].items()))
            lines.append(
                f"Estimated loop without top stage {fmt(d['estimated_loop_us_without_top_stage'], 1)} µs"
            )
        else:
            g = d["objective"]
            lines.append(
                f"{d['scope']} | {g['metric']} ≥ {g['target_rtf']:g} | selected {self.selected or 'NONE'}"
            )
            if d.get("baseline_errors"):
                lines.append(
                    f"Baseline {d['baseline'][-1]['trial']} rejected: " + ", ".join(d["baseline_errors"])
                )
            for c in d["candidates"]:
                fields = [f"{c['name']:14} {c['passed']}/{c['count']}"]
                for key, label, unit in (
                    ("median_rtf", "median", "×"),
                    ("score", "min " + g["metric"], "×"),
                    ("speedup", "speedup", "×"),
                    ("max_position_rms_mm", "position RMS", " mm"),
                    ("max_carry_rms_mm", "carry RMS", " mm"),
                    ("min_on_time_pct", "paced", "%"),
                ):
                    if c[key] is not None:
                        fields.append(f"{label} {c[key]:.4f}{unit}")
                fields.append(", ".join(c["reasons"]) or "eligible")
                if c.get("other_failures"):
                    fields.append(f"{len(c['other_failures'])} failures outside scope")
                lines.append("  ".join(fields))
        return "\n".join(lines)

    def report(self, path):
        page = render(self.data)
        path = Path(path)
        path.parent.mkdir(exist_ok=True, parents=True)
        with path.open("x", encoding="utf-8") as f:
            f.write(page)

    def export(self, directory):
        """No implicit replacement of an older decision or its preset."""
        root = Path(directory)
        root.mkdir(exist_ok=True, parents=True)
        if any((root / name).exists() for name in ("report.json", "report.html", "preset.json")):
            raise FileExistsError(f"Existing result in {root}. Choose a new directory.")
        with (root / "report.json").open("x", encoding="utf-8") as f:
            f.write(self.to_json())
        self.report(root / "report.html")
        if self.selected:
            row = next(c for c in self.data["candidates"] if c["name"] == self.selected)
            fields = ("source", "scope", "scene", "mode", "geometry", "objective", "seeds", "repeats")
            preset = {k: self.data[k] for k in fields if k in self.data}
            preset.update(
                {k: row[k] for k in ("name", "dt_ms", "reduction", "flags", "expanded") if k in row}
            )
            if "command" in row["runs"][0]:
                preset["first_run_command"] = row["runs"][0]["command"]
            with (root / "preset.json").open("x", encoding="utf-8") as f:
                json.dump(preset, f, indent=2, ensure_ascii=False)
                f.write("\n")
        return root


def table(headings, rows):
    def cells(tag, row):
        return "".join(f"<{tag}>{escape(str(x))}</{tag}>" for x in row)

    body = "".join(f"<tr>{cells('td', row)}</tr>" for row in rows)
    if not body:
        return ""
    return (
        f"<div class=scroll><table><thead><tr>{cells('th', headings)}</tr></thead>"
        f"<tbody>{body}</tbody></table></div>"
    )


def title(d):
    labels = [d["scene"], d["mode"]]
    if d["geometry"] != d["mode"]:
        labels.append(d["geometry"])
    if "phases" in d:
        labels.append("Profile")
    else:
        for key, label in (("max_position_rms_mm", "Position RMS"), ("max_carry_rms_mm", "Carry RMS")):
            if d["objective"][key] is not None:
                labels.append(f"{label} ≤ {d['objective'][key]:g} mm")
    return " · ".join(labels)


def render(d):
    archived = d["source"] == "archive"
    source = "历史记录" if archived else "本机实测"
    heading = escape(title(d))
    device = escape(d.get("gpu") or "自定义设备")
    header = f"<small>RIGID SCENE OPTIMIZER　/　{source}　/　{device}</small><h1>{heading}</h1>"
    if "phases" in d:
        stages = list(d["stages_pct"])
        top = stages[0]
        body = f"""<section><b>任务{"通过" if d["passed"] else "未通过，计时仅供诊断"}</b>
        <p>预算 {d["budget_us"]:.1f} µs / 步。假设完全消除 {escape(top)} 的 GPU 开销且其他开销不变，
        估计每步仍需 {d["estimated_loop_us_without_top_stage"]:.1f} µs。</p></section>
        <h2>各动作阶段的 GPU 耗时占比</h2>
        <p>分模块采样与未插桩的整步耗时分开统计。各动作阶段可能重叠。</p>"""
        body += table(
            ["阶段", "循环 µs", "GPU µs", *[s + " %" for s in stages]],
            (
                [
                    p["phase"],
                    fmt(p["loop_us"], 1),
                    fmt(p["gpu_us"], 1),
                    *(fmt(p[s + "_pct"], 1) for s in stages),
                ]
                for p in d["phases"]
            ),
        )
    else:
        goal = d["objective"]
        scope = {
            "default": "默认摆位三次复测",
            "layouts": "16 个新摆位",
            "stress": "16 个新摆位 + 4 个敏感摆位各 6 轮",
            "paired": "本机同初态配对试验",
        }[d["scope"]]
        metric = {"mean": "整段 RTF", "p95": "周期预算 / P95", "window": "最慢连续一秒 RTF"}[goal["metric"]]
        rules = [
            f"{metric} ≥ {goal['target_rtf']:g}×",
            f"{goal['control_hz']} Hz",
            "固定步长" if goal["preserve_timestep"] else "允许改变步长",
            "允许额外归约" if goal["allow_contact_reduction"] else "保留原生接触",
        ]
        for key, name, unit in (
            ("max_position_rms_mm", "全程 RMS ≤", "mm"),
            ("max_carry_rms_mm", "搬运 RMS ≤", "mm"),
            ("min_on_time_pct", "按期率 ≥", "%"),
        ):
            if goal[key] is not None:
                rules.append(f"{name} {goal[key]:g} {unit}")
        best = next((c for c in d["candidates"] if c["accepted"] and c["name"] == d["selected"]), None)
        body = f"<p>{scope}　·　{'　·　'.join(rules)}</p><section>"
        if best:
            label = "历史候选" if archived else "通过验收"
            body += f"<b>{label}　{escape(best['name'])}　·　{metric} 最低 {best['score']:.4f}×</b>"
            body += f"<p><code>{escape(' '.join(best['flags']))}</code></p>"
            if best.get("other_failures"):
                body += f"<p>同一配置在本次范围外另有 {len(best['other_failures'])} 次任务失败，详见筛选依据。</p>"
        elif d.get("baseline_errors"):
            body += "<b>基线未通过，已停止试验</b><p>" + escape(", ".join(d["baseline_errors"])) + "</p>"
        else:
            body += "<b>没有满足全部条件的配置</b>"
        body += "</section>"
        if d["baseline"]:
            body += "<h2>同几何基线</h2>"
            body += table(
                ["轮次", "种子", "任务通过", "步数", "碰撞更新", "耗时 s", "RTF"],
                (
                    [
                        r["trial"],
                        r["seed"],
                        r.get("passed"),
                        r.get("steps"),
                        r.get("collision_updates"),
                        fmt(r.get("wall_s")),
                        fmt(r.get("rtf")),
                    ]
                    for r in d["baseline"]
                ),
            )
        if d.get("baseline_errors"):
            detail = d["baseline"][-1].get("task_audit")
            if detail:
                body += (
                    "<pre class=scroll>" + escape(json.dumps(detail, indent=2, ensure_ascii=False)) + "</pre>"
                )
        body += "<h2>候选对比</h2>" if d["candidates"] else ""
        body += table(
            [
                "配置",
                "任务通过",
                "步长 ms",
                "RTF 中位",
                "加速比",
                "最慢 1 s",
                "P95 ms",
                "位置 RMS mm",
                "搬运 RMS mm",
                "按期率 %",
                "筛选结果",
            ],
            (
                [
                    c["name"],
                    f"{c['passed']}/{c['count']}",
                    fmt(c["dt_ms"]),
                    fmt(c["median_rtf"]),
                    fmt(c["speedup"], 2),
                    fmt(c["window_floor"]),
                    fmt(c["worst_p95_ms"]),
                    fmt(c["max_position_rms_mm"]),
                    fmt(c["max_carry_rms_mm"]),
                    fmt(c["min_on_time_pct"], 2),
                    "通过" if c["accepted"] else "排除",
                ]
                for c in d["candidates"]
            ),
        )
        error_definition = {
            "bowls": "全程位置误差统计所有碗，搬运误差只统计手中正在搬运的碗。",
            "l1": "螺母位置误差使用轴向偏差。",
            "l2": "螺母位置误差使用中心点三维距离。",
        }.get(d["scene"], "")
        if d["candidates"]:
            body += f"""<p>加速比取相同范围下两组整段 RTF 中位数之比。最慢一秒、P95、RMS 和按期率取有记录轮次的最差值。
            缺测显示为 —。按期率来自单独的实际时钟测试。未设按期率门槛时仅供参考。</p>
            <p>位置误差以同几何参考轨迹为基准。{error_definition}轨迹通过不代表接触力等价。</p><h2>筛选依据与复现参数</h2>"""
        for c in d["candidates"]:
            note = ", ".join(c["reasons"]) or "全部指定条件通过"
            body += f"<details><summary>{escape(c['name'])}　{escape(note)}</summary>"
            body += f"<code>{escape(' '.join(c['flags']))}</code>"
            if c.get("other_failures"):
                body += "<p>选定范围外的同配置失败记录　" + escape(", ".join(c["other_failures"])) + "</p>"
            body += table(
                [
                    "轮次",
                    "种子",
                    "时钟",
                    "通过",
                    "RTF",
                    "最慢 1 s",
                    "位置 RMS",
                    "搬运 RMS",
                    "按期率 %",
                    "最大延迟 ms",
                ],
                (
                    [
                        r["trial"],
                        r["seed"],
                        r.get("target") or "自由",
                        r.get("passed"),
                        fmt(r.get("rtf")),
                        fmt(r.get("slowest_second_rtf")),
                        fmt(r.get("position_rms_mm")),
                        fmt(r.get("carry_rms_mm")),
                        fmt(r.get("on_time_pct"), 2),
                        fmt(r.get("max_late_ms"), 2),
                    ]
                    for r in c["runs"] + c["paced"]
                ),
            )
            body += "</details>"
    return f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{heading} · Rigid Scene Optimizer</title>
<style>
*{{box-sizing:border-box}}body{{background:#f5f7f5;color:#1c2d31;max-width:1280px;margin:auto;
padding:4vw;font:15px/1.65 system-ui,sans-serif}}h1{{font-size:clamp(26px,4vw,46px);margin:.3em 0}}
h2{{margin-top:2em;font-size:20px}}small{{font-weight:650;letter-spacing:.09em;color:#166052}}
section{{padding:22px;background:#123d39;color:white;border-radius:12px}}b{{font-size:20px}}
p{{max-width:82ch}}section p{{margin-bottom:0;color:#bbf4da}}.scroll{{overflow:auto;border-radius:8px}}
table{{width:100%;background:white;border-collapse:collapse;font:14px/1.5 system-ui;font-variant-numeric:tabular-nums}}
th,td{{padding:10px;border-bottom:1px solid #e6eceb;text-align:right;white-space:nowrap}}
th,td:first-child{{background:#e6efeb;font-weight:600}}th:first-child,td:first-child{{text-align:left}}
details{{border-top:1px solid #cad8d1;padding:12px 0}}summary{{cursor:pointer}}code{{overflow-wrap:anywhere}}
</style><main>{header}{body}</main></html>"""
