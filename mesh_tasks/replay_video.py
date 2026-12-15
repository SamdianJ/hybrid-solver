"""Render side-by-side measured wall time or matched simulation time without rerunning physics."""

import argparse
import math
import os
import shutil
import subprocess
from contextlib import ExitStack
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco as mj
import numpy as np
import show_bowls as bowls
import show_sharpa as sharpa
from l2_plan import ramp
from PIL import Image, ImageDraw, ImageFont
from replay_data import (
    HZ,
    MEDIA,
    MODES,
    POSES,
    ROOT,
    TASKS,
    clock,
    differences,
    key,
    nut_center,
    pairs,
)
from show_sharpa import BASE, cam

FPS = 25
COLORS = ("#ffbc84", "#53e3cb")
TEXT, MUTED, INK = "#f4f8fc", "#bacbd6", "#0f1c29"
FONTS = "/usr/share/fonts/opentype/noto/"
TITLE = ImageFont.truetype(FONTS + "NotoSansCJK-Bold.ttc", 33, index=2)
LABEL = ImageFont.truetype(FONTS + "NotoSansCJK-Medium.ttc", 25, index=2)
NOTE = ImageFont.truetype(FONTS + "NotoSansCJK-Medium.ttc", 23, index=2)
MONO = ImageFont.truetype("DejaVuSansMono-Bold.ttf", 30)


def set_state(model, data, task, q):
    if task == "bowls":
        data.qpos[bowls.ACTIVE] = q[:57]
        z = q[57:].reshape(5, 7)
        data.mocap_pos[:] = z[:, :3] + [0, 0, bowls.TABLE]
        data.mocap_quat[:] = z[:, [6, 3, 4, 5]]
    else:
        data.qpos[sharpa.ACTIVE] = q[:29]
        if task == "l2":
            data.mocap_pos[0] = BASE + q[-7:-4]
            data.mocap_quat[0] = q[[-1, -4, -3, -2]]
        else:
            data.mocap_pos[0] = BASE + [0, 0, 0.04325 + q[-2]]
            data.mocap_quat[0] = [np.cos(q[-1] / 2), 0, 0, np.sin(q[-1] / 2)]
    mj.mj_forward(model, data)


def viewpoint(task, t, reference, aligned):
    # Both sides use the same camera at a given simulated instant.
    if task == "bowls":
        if not aligned:
            return cam([0.29, -0.015, 0.913], 1.79, 156, -26)
        index = min(int(t / 6), 3)
        z = reference[57:].reshape(5, 7)
        blend = ramp(t - index * 6, 0.05, 1.65) * (1 - ramp(t - index * 6, 5.52, 6))
        center = (1 - blend) * z[0, :3] + blend * z[index + 1, :3]
        return cam(center + [0, 0, bowls.TABLE + 0.062], 1.25 - 0.49 * blend, 173, -24)
    zoom = ramp(t, 1.62, 2.6) if task == "l2" else 1
    move = ramp(t, 1.05, 1.95) if task == "l2" else 1
    height = 0.051 + 0.028 * ramp(t, 0.6, 1.2) if task == "l2" else 0.079
    target = BASE + [-0.03 * (1 - move), 0.058 * (1 - move), height]
    return cam(target, 0.37 - 0.105 * zoom, 181 - 44 * zoom, -33 + (2 if aligned else 13) * zoom)


def readings(task, q):
    if task == "bowls":
        return q[:, 57:].reshape(len(q), 5, 7)[:, :, 2] * 1000
    if task == "l1":
        return np.c_[-q[:, -1] / (2 * np.pi), -1000 * q[:, -2]]
    from scipy.spatial.transform import Rotation

    height = nut_center(q)[:, 2] * 1000
    matrices = Rotation.from_quat(q[:, -4:]).as_matrix()
    yaw = np.unwrap(np.arctan2(matrices[:, 1, 0], matrices[:, 0, 0]))
    start = round(2.4 * HZ)
    return np.c_[(yaw[start] - yaw) / (2 * np.pi), height[start] - height, height]


def status(task, tick, values):
    t = tick / HZ
    if task == "bowls":
        j = min(tick // 1200, 3)
        phase = ("伸手", "下降", "抓持", "抬升", "搬运", "放置", "释放", "撤手", "静置")[
            np.searchsorted([1.38, 2.02, 2.62, 3.32, 4.86, 5.30, 5.61, 6.0], t - 6 * j)
        ]
        return f"第  {j + 1} / 4  轮      {phase}", f"目标碗心高度   {values[j + 1]:.1f} mm"
    start = 480 if task == "l2" else 0
    if tick < start:
        phase = ("接近", "抓取", "抬升", "搬运", "对中")[np.searchsorted([0.38, 0.63, 1.2, 1.92], t)]
        return f"取料      {phase}", f"螺母中心高度   {values[2]:.1f} mm"
    j = min((tick - start) // 320, 13)
    u = (tick - start - 320 * j) / HZ
    phase = ("接近", "捏合", "旋拧", "释放", "复位")[np.searchsorted([0.2, 0.33, 1, 1.16], u)]
    if task == "l2" and j == 0 and u < 0.33:
        phase = "起扣"
    return f"第  {j + 1:02d} / 14  轮      {phase}", f"{values[0]:.2f} 圈     进给   {values[1]:.2f} mm"


def draw_run(task, row, tick, values, picture, side, finished):
    w = 800
    pane = Image.new("RGB", (w, 740), INK)
    pane.paste(picture, (0, 72))
    draw = ImageDraw.Draw(pane)
    accent = COLORS[side]
    draw.text((26, 34), ("优化前", "优化后")[side], TEXT, TITLE, anchor="lm")
    draw.text((151, 35), f"{float(row['rtf']):.3f}× RTF", accent, MONO, anchor="lm")
    draw.text((576, 35), "已完成" if finished else "仿真", accent if finished else MUTED, LABEL, anchor="rm")
    draw.text((774, 35), f"{tick / HZ:06.3f} s", TEXT, MONO, anchor="rm")
    draw.rectangle((0, 664, w, 670), "#31475b")
    x = round(w * tick / (len(values) - 1))
    if x:
        draw.rectangle((0, 664, x - 1, 670), accent)
    phase, metric = status(task, tick, values[tick])
    draw.text((26, 703), phase, TEXT, LABEL, anchor="lm")
    draw.text((774, 703), metric, MUTED, LABEL, anchor="rm")
    return pane


def frames(task, mode, runs, q, times, aligned, renderer, inset, m, d, indices):
    span = float(runs[0]["sim_s"] if aligned else runs[0]["wall_s"])
    a, b = q
    values = [readings(task, z) for z in q]
    error, _ = differences(task, a, b)
    title = {
        "bowls": "G1 + Wuji    /    双手叠碗",
        "l1": "G1 + Sharpa    /    原位旋拧",
        "l2": "G1 + Sharpa    /    取料装配",
    }[task]
    contact = {"hydro": "Hydroelastic", "sdf": "SDF", "convex": "Convex"}[mode]
    label = {"bowls": "碗心最大位置差", "l1": "轴向位置差", "l2": "螺母中心位置差"}[task]
    done = None
    for frame in indices:
        now = min(frame / FPS, span)
        canvas = Image.new("RGB", (1600, 800), "#192c3d")
        for side, (poses, row) in enumerate(zip(q, runs)):
            if side and done is not None:
                canvas.paste(done, (800, 0))
                continue
            tick = round(now * HZ) if aligned else int(np.searchsorted(times[side], now, side="right") - 1)
            finished = now >= (span if aligned else float(row["wall_s"]))
            set_state(m, d, task, poses[tick])
            renderer.update_scene(d, camera=viewpoint(task, tick / HZ, a[tick], aligned))
            img = Image.fromarray(renderer.render())
            if inset:
                inset.update_scene(d, camera=cam([0.115, 0.085, 0.89], 1.78, 215, -24))
                img.paste(Image.fromarray(inset.render()), (16, 16))
                ImageDraw.Draw(img).rectangle((15, 15, 196, 170), outline="#8295a4")
            panel = draw_run(task, row, tick, values[side], img, side, finished)
            canvas.paste(panel, (side * 800, 0))
            if side and finished:
                done = panel
        draw = ImageDraw.Draw(canvas)
        draw.line((799, 0, 799, 739), "#415468", width=3)
        draw.text((26, 768), f"{title}    /    {contact}", MUTED, NOTE, anchor="lm")
        if aligned:
            draw.text((800, 768), "仿真时刻对齐", TEXT, NOTE, anchor="mm")
            summary = f"{label}   {error[round(now * HZ)]:.3f} mm"
        else:
            draw.text((800, 768), f"实测耗时    {now:05.2f} s", TEXT, NOTE, anchor="mm")
            summary = f"全程提速    {float(runs[0]['wall_s']) / float(runs[1]['wall_s']):.2f}×"
        draw.text((1574, 768), summary, COLORS[1], LABEL, anchor="rm")
        yield canvas


def render(task, mode, runs, q, times, aligned, camera, preview):
    span = float(runs[0]["sim_s"] if aligned else runs[0]["wall_s"])
    last = math.ceil(span * FPS)
    path = MEDIA / f"{task}-{mode}-{'sync' if aligned else 'wall'}"
    moment = {"bowls": 3.9, "l1": 0.68, "l2": 1.56}[task]
    # Posters are actual frames, including all plotted timestamps.
    poster = (
        round(moment * FPS)
        if aligned
        else round(times[1][round((10.1 if task == "bowls" else moment) * HZ)] * FPS)
    )
    if preview:
        for k, img in enumerate(frames(task, mode, runs, q, times, aligned, *camera, [poster, last])):
            img.save(preview / f"{path.name}-{k}.jpg", quality=95)
        return
    ffmpeg = os.environ.get("FFMPEG") or shutil.which("ffmpeg")
    cmd = [
        ffmpeg,
        "-v",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        "1600x800",
        "-r",
        str(FPS),
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-threads",
        "6",
        "-crf",
        "20",
        "-pix_fmt",
        "yuv420p",
        "-g",
        "50",
        "-movflags",
        "+faststart",
        str(path.with_suffix(".mp4")),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as encoder:
        for frame, image in enumerate(frames(task, mode, runs, q, times, aligned, *camera, range(last + 1))):
            if frame == poster:
                image.save(path.with_suffix(".webp"), quality=91)
            encoder.stdin.write(image.tobytes())
    if encoder.returncode:
        raise SystemExit(encoder.returncode)
    print(path.name, last + 1, "frames", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=TASKS)
    parser.add_argument("--mode", choices=MODES)
    parser.add_argument("--preview", type=Path)
    args = parser.parse_args()
    with np.load(POSES) as poses, np.load(ROOT / "results/rt/periods.npz") as periods:
        for task in TASKS:
            if args.task and task != args.task:
                continue
            sharpa.L2 = task == "l2"
            viewer = bowls if task == "bowls" else sharpa
            model = viewer.scene(viewer.decorate)
            data = mj.MjData(model)
            with ExitStack() as stack:
                renderer = stack.enter_context(mj.Renderer(model, 592, 800))
                inset = None if task == "bowls" else stack.enter_context(mj.Renderer(model, 154, 180))
                for name, mode, runs in pairs():
                    if name != task or (args.mode and args.mode != mode):
                        continue
                    q = [poses[key(row)].astype(float) for row in runs]
                    times = [clock(periods, row) for row in runs]
                    for aligned in (False, True):
                        render(
                            task, mode, runs, q, times, aligned, (renderer, inset, model, data), args.preview
                        )
