"""Render actual G1 state and free-bowl trajectories. No dynamics are run in the viewer."""

import os

os.environ.setdefault("MUJOCO_GL", "egl")
import argparse
import shutil
import subprocess
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from bowl_plan import (
    ACTIVE,
    CYCLE,
    DEFAULT_SEED,
    OUT,
    PERIOD,
    ROOT,
    TABLE,
    TOP_CENTER,
    TOP_HALF,
    scene,
    xyz,
)


def decorate(xml):
    world = xml.find("worldbody")
    asset = xml.find("asset")
    xml.append(
        ET.fromstring("""<visual>
    <global offwidth="860" offheight="720" fovy="35"/>
    <headlight diffuse=".55 .56 .57" ambient=".35 .36 .39" specular=".19 .19 .19"/>
    <quality shadowsize="2048"/><map znear=".005" zfar="60" shadowclip="2.2"/>
    <rgba haze=".24 .31 .38 1"/></visual>""")
    )
    ET.SubElement(world, "light", type="directional", dir="-.32 .36 -1", pos="0 0 2", diffuse=".42 .41 .39")
    ET.SubElement(
        asset,
        "texture",
        type="skybox",
        builtin="gradient",
        rgb1=".13 .18 .23",
        rgb2=".25 .32 .39",
        width="256",
        height="1536",
    )
    ET.SubElement(
        asset,
        "texture",
        name="grid",
        type="2d",
        builtin="checker",
        width="512",
        height="512",
        rgb1=".215 .275 .34",
        rgb2=".23 .295 .36",
    )
    ET.SubElement(asset, "material", name="floor", texture="grid", texuniform="true", texrepeat="2 2")
    ET.SubElement(world, "geom", type="plane", size="0 0 .01", material="floor")

    def box(center, half, color):
        ET.SubElement(world, "geom", type="box", pos=xyz(center), size=xyz(half), rgba=color + " 1")

    cx, cy, cz = TOP_CENTER
    hx, hy, hz = TOP_HALF
    box([cx, cy, TABLE + cz], TOP_HALF, ".67 .53 .39")
    height = TABLE - 2 * hz
    frame = ".17 .21 .24"
    for sign in (-1, 1):
        x = cx + sign * (hx - 0.054)
        box([x, cy, height - 0.031], [0.016, hy - 0.054, 0.031], frame)
        box([cx, sign * (hy - 0.054), height - 0.031], [hx - 0.054, 0.016, 0.031], frame)
        for y in (hy - 0.054, 0.054 - hy):
            box([x, y, height / 2], [0.024, 0.024, height / 2], frame)
    ET.SubElement(asset, "mesh", name="bowl", file=str(ROOT / "assets/Bowl016.obj"), inertia="shell")
    for i, color in enumerate([".86 .91 .93", ".12 .65 .65", ".98 .61 .19", ".29 .54 .85", ".92 .37 .24"]):
        b = ET.SubElement(world, "body", mocap="true", name=f"bowl{i}")
        ET.SubElement(b, "geom", type="mesh", mesh="bowl", rgba=color + " 1")


def frames(preview, seed):
    key = "sdf" if seed == DEFAULT_SEED else f"sdf_{seed}"
    data = np.load(OUT / f"{key}.npz")
    q, body, touch = data["joint"], data["body"], data["touch"]
    m = scene(decorate)
    d = mj.MjData(m)
    title = ImageFont.truetype("DejaVuSans-Bold.ttf", 26)
    mono = ImageFont.truetype("DejaVuSansMono.ttf", 21)
    white = "#e8f0f7"
    teal = "#72e4cc"
    wide, close = mj.MjvCamera(), mj.MjvCamera()
    wide.lookat[:] = [0.25, 0, 0.55]
    wide.distance, wide.azimuth, wide.elevation = 2.72, 149, -23
    with mj.Renderer(m, 670, 688) as left, mj.Renderer(m, 670, 752) as right:
        for i in [0, 780, 4706, 4900] if preview else range(0, len(q), 8):
            d.qpos[ACTIVE] = q[i, :57]
            bowls = body[i, -5:]
            d.mocap_pos[:] = bowls[:, :3] + [0, 0, TABLE]
            d.mocap_quat[:] = bowls[:, [6, 3, 4, 5]]
            mj.mj_forward(m, d)
            theta = q[i, 0]
            mid = body[i, [10, 43], :2].mean(0)
            blend = np.clip((i * PERIOD - 0.55) / 1.25, 0, 1)
            blend = blend * blend * (3 - 2 * blend)
            close.lookat[:] = (1 - blend) * np.array([0.36, 0, TABLE]) + blend * np.array([*mid, TABLE + 0.151])
            close.distance = 1.67 - 0.805 * blend
            close.elevation = -49 + 30 * blend
            close.azimuth = 180 + blend * (3 + np.rad2deg(theta))
            cycle = min(int(i * PERIOD / CYCLE), 3)
            u = i * PERIOD - cycle * CYCLE
            phase = ["Reach", "Lower", "Grasp", "Lift", "Carry", "Place", "Release", "Withdraw", "Settled"][
                np.searchsorted([1.38, 2.02, 2.62, 3.32, 4.86, 5.30, 5.61, 6.0], u)
            ]
            canvas = Image.new("RGB", (1440, 834), "#0b1928")
            draw = ImageDraw.Draw(canvas)
            left.update_scene(d, camera=wide)
            right.update_scene(d, camera=close)
            canvas.paste(Image.fromarray(left.render()), (0, 64))
            canvas.paste(Image.fromarray(right.render()), (688, 64))
            draw.line((688, 64, 688, 734), width=3, fill="#0b1928")
            draw.text((23, 14), f"Unitree G1   /   Wuji Hand     ·     Seed {seed}", font=title, fill=white)
            draw.text((711, 14), "Bowl016    /    SDF contact", font=title, fill=teal)
            draw.text((1195, 19), f"MJWarp   {i * PERIOD:05.2f} s", font=mono, fill=white)
            draw.text((23, 754), f"Transfer {cycle + 1} / 4     {phase}", font=mono, fill=white)
            draw.text(
                (23, 792),
                f"Waist yaw  {np.rad2deg(theta):+5.1f}°     Pitch  {np.rad2deg(q[i, 2]):+5.1f}°",
                font=mono,
                fill=teal,
            )
            draw.text(
                (711, 754), f"Bowl centre height   {1000 * bowls[cycle + 1, 2]:5.1f} mm", font=mono, fill=white
            )
            for j, side in enumerate(["Left hand", "Right hand"]):
                x = 711 + 228 * j
                lit = i and touch[i - 1, j, cycle + 1] > 0
                draw.ellipse((x, 797, x + 14, 811), fill=teal if lit else "#465b6c")
                draw.text((x + 28, 790), side, font=mono, fill=teal if lit else "#91a4b6")
            draw.text((1220, 790), "Bowl contact", font=mono, fill=white)
            yield canvas


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--preview", action="store_true")
    options = parser.parse_args()
    suffix = "" if options.seed == DEFAULT_SEED else f"_{options.seed}"
    if options.preview:
        for name, img in zip(["start", "carry", "release", "stack"], frames(True, options.seed)):
            img.save(OUT / f"{name}{suffix}.png")
    else:
        ffmpeg = os.environ.get("FFMPEG") or shutil.which("ffmpeg")
        args = [
            ffmpeg,
            "-v",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            "1440x834",
            "-r",
            "25",
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(OUT / f"g1_wuji{suffix}.mp4"),
        ]
        with subprocess.Popen(args, stdin=subprocess.PIPE) as p:
            for img in frames(False, options.seed):
                p.stdin.write(img.tobytes())
        if p.returncode:
            raise SystemExit(p.returncode)
