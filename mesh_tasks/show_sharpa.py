"""Side-by-side G1 overview and contact close-up from measured joint states."""

import os

os.environ.setdefault("MUJOCO_GL", "egl")
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from sharpa import ACTIVE, BASE, CYCLE, PERIOD, ROOT, scene

L2 = "--l2" in sys.argv
OUT = ROOT / "results" / ("l2" if L2 else "sharpa")


def xyz(v):
    return " ".join(map(str, v))


def decorate(xml):
    world = xml.find("worldbody")
    asset = xml.find("asset")
    for body in world.iter("body"):
        for geom in body.findall("geom"):
            if geom.get("group") == "3":
                body.remove(geom)
            elif "elastomer" in geom.get("mesh", ""):
                geom.set("rgba", ".09 .38 .4 1")
    xml.append(
        ET.fromstring("""<visual><global offwidth="900" offheight="820" fovy="35"/>
    <map znear=".002" zfar="50"/>
    <headlight diffuse=".55 .55 .55" ambient=".38 .38 .40" specular=".18 .18 .18"/></visual>""")
    )
    ET.SubElement(
        world, "light", type="directional", dir="-.5 -.3 -1", pos="0 0 2", diffuse=".5 .49 .48", castshadow="false"
    )
    ET.SubElement(
        asset,
        "texture",
        type="skybox",
        builtin="gradient",
        rgb1=".12 .2 .27",
        rgb2=".25 .32 .39",
        width="256",
        height="1536",
    )
    ET.SubElement(
        asset,
        "texture",
        name="tiles",
        type="2d",
        builtin="checker",
        width="256",
        height="256",
        rgb1=".22 .29 .36",
        rgb2=".24 .31 .38",
    )
    ET.SubElement(
        asset,
        "texture",
        type="skybox",
        builtin="gradient",
        rgb1=".12 .2 .27",
        rgb2=".25 .32 .39",
        width="256",
        height="1536",
    )
    ET.SubElement(asset, "material", name="floor", texture="tiles", texuniform="true", texrepeat="2 2")
    ET.SubElement(world, "geom", type="plane", size="0 0 .01", material="floor")

    def box(offset, size, color):
        ET.SubElement(world, "geom", type="box", pos=xyz(BASE + offset), size=xyz(size), rgba=color + " 1")

    box([0.08, 0, -0.048], [0.217, 0.3, 0.025], ".32 .40 .48")
    box([0, 0, -0.0115], [0.217, 0.30, 0.0115] if L2 else [0.082, 0.080, 0.0115], ".12 .19 .25")
    for side in (-1, 1):
        box([0.08, 0.26 * side, -0.365], [0.16, 0.021, 0.295], ".13 .20 .27")
        if L2:
            continue
        for x in (-0.065, 0.065):
            ET.SubElement(
                world,
                "geom",
                type="cylinder",
                pos=xyz(BASE + [x, 0.065 * side, 0.001]),
                size=".005 .001",
                rgba=".52 .58 .64 1",
            )
    nut = ET.SubElement(world, "body", name="workpiece", mocap="true")
    for name, b, color in [("bolt", world, ".57 .69 .77 1"), ("nut", nut, ".99 .53 .11 1")]:
        ET.SubElement(asset, "mesh", name=name, file=str(ROOT / f"assets/{name}.obj"), inertia="shell")
        ET.SubElement(b, "geom", type="mesh", mesh=name, rgba=color, pos=xyz(BASE) if b == world else "0 0 0")
    ET.SubElement(nut, "geom", type="sphere", size=".0012", pos=".013 0 .036", rgba=".16 .19 .23 1")


def cam(look, distance, yaw, elev):
    c = mj.MjvCamera()
    c.lookat[:] = look
    c.distance, c.azimuth, c.elevation = distance, yaw, elev
    return c


def frames(preview):
    a = np.load(OUT / "sdf.npz")
    q = a["joint"]
    touch, links = a["touch"], a["links"]
    first = 0
    turns = -q[:, -1] / (2 * np.pi)
    feed = -1000 * q[:, -2]
    if L2:
        from check_l2 import measures
        from l2_plan import SOURCE, TRANSFER, ramp

        first = round(TRANSFER / PERIOD)
        p, yaw, _tilt = measures(a["body"])
        turns = (yaw[first] - yaw) / (2 * np.pi)
        feed = p[first, 2] - p[:, 2]
    m = scene(decorate)
    d = mj.MjData(m)
    title = ImageFont.truetype("DejaVuSans-Bold.ttf", 28)
    mono = ImageFont.truetype("DejaVuSansMono.ttf", 21)
    white = "#e8eff5"
    teal = "#65e2d0"
    amber = "#ffb04b"
    overview = cam([0.15, 0.06, 0.64], 2.52, 222, -13)
    detail = cam(BASE + [0, 0, 0.079], 0.273, 137, -20)
    with mj.Renderer(m, 640, 600) as left, mj.Renderer(m, 640, 840) as right:
        for i in ([296, 120, 600] if L2 else [120]) if preview else range(0, len(q), 8):
            d.qpos[ACTIVE] = q[i, :29]
            sec = i * PERIOD
            if L2:
                d.mocap_pos[0] = BASE + q[i, -7:-4]
                d.mocap_quat[0] = q[i, [-1, -4, -3, -2]]
                move = ramp(sec, 1.15, 2.10)
                zoom = ramp(sec, 1.75, 2.75)
                detail.lookat[:] = BASE + [*((1 - move) * SOURCE * 0.7), 0.051 + 0.028 * ramp(sec, 0.6, 1.25)]
                detail.distance = 0.37 - 0.097 * zoom
                detail.azimuth = 181 - 44 * zoom
                detail.elevation = -33 + 13 * zoom
            else:
                d.mocap_pos[0] = BASE + [0, 0, 0.04325 + q[i, -2]]
                d.mocap_quat[0] = [np.cos(q[i, -1] / 2), 0, 0, np.sin(q[i, -1] / 2)]
            mj.mj_forward(m, d)
            canvas = Image.new("RGB", (1440, 820), "#0b1928")
            draw = ImageDraw.Draw(canvas)
            left.update_scene(d, camera=overview)
            right.update_scene(d, camera=detail)
            canvas.paste(Image.fromarray(left.render()), (0, 65))
            canvas.paste(Image.fromarray(right.render()), (600, 65))
            draw.line((600, 65, 600, 705), width=3, fill="#0b1928")
            draw.text((23, 15), "G1   /   Sharpa Wave", font=title, fill=white)
            draw.text(
                (620, 15),
                "M20    /    L2    /    Free nut" if L2 else "M20    /    SDF contact",
                font=title,
                fill=teal,
            )
            draw.text((1190, 21), f"MJWarp   {i * PERIOD:05.2f} s", font=mono, fill=white)
            u = (i - first) * PERIOD % CYCLE
            phase = ["Approach", "Pinch", "Turn", "Release", "Reset"][np.searchsorted([0.2, 0.33, 1.0, 1.16], u)]
            if i == len(q) - 1:
                phase = "Released"
            if i < first:
                label = ["Approach", "Grasp", "Lift", "Transport", "Align"][
                    np.searchsorted([0.38, 0.63, 1.2, 1.92], sec)
                ]
                line = f"Pickup    /    {label}"
                metric = f"Height {p[i, 2]:5.1f} mm    Offset {np.linalg.norm(p[i, :2]):5.1f} mm"
            else:
                if L2 and i < first + 66:
                    phase = "Seat"
                line = f"Cycle {min((i - first) // 320 + 1, 14):02d} / 14     {phase}"
                metric = f"{turns[i]:.3f} turns     {feed[i]:.2f} mm feed"
            draw.text((23, 724), line, font=mono, fill=white)
            draw.text((23, 766), metric, font=mono, fill=amber)
            for col, nm in enumerate(["thumb", "index", "middle"]):
                x = 627 + col * 172
                lit = i > 0 and touch[i - 1, np.char.startswith(links, "left_" + nm + "_")].sum() > 0
                draw.ellipse((x, 731, x + 12, 743), fill=teal if lit else "#506071")
                draw.text((x + 25, 724), nm.capitalize(), font=mono, fill=teal if lit else "#8a9aac")
            draw.text((1210, 724), "Nut contact", font=mono, fill=white)
            for j in range(14):
                x = 626 + j * 56
                draw.rectangle((x, 777, x + 49, 786), fill=teal if j * 320 < i - first else "#394956")
            yield canvas


if __name__ == "__main__":
    if "--preview" in sys.argv:
        for name, img in zip(["preview", "pickup", "turn"], frames(True)):
            img.save(OUT / f"{name}.png")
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
            "1440x820",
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
            str(OUT / "g1_sharpa.mp4"),
        ]
        with subprocess.Popen(args, stdin=subprocess.PIPE) as p:
            for img in frames(False):
                p.stdin.write(img.tobytes())
        if p.returncode:
            raise SystemExit(p.returncode)
