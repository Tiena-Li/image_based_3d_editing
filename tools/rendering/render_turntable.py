"""Render matching source/target turntables for local EditHero pairs."""

import json
import shutil
import subprocess
import sys
from pathlib import Path

import click
import numpy as np
import trimesh
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "snap_gtr/scripts"))
sys.path.insert(0, str(ROOT / "ImageDream/extern/ImageDream"))

from prepare_mv import fov_to_intrinsic, save_camera
from imagedream.camera_utils import get_camera

SIZE = 256
FOV = 30
RADIUS = 4


def white_frame(path):
    with Image.open(path) as image:
        rgba = image.convert("RGBA")
        background = Image.new("RGBA", rgba.size, "white")
        return Image.alpha_composite(background, rgba).convert("RGB")


def render_case(case_dir, blender, frame_count):
    turns = sorted(case_dir.glob("turn[0-9][0-9].glb"))
    if len(turns) != 2 or int(turns[1].stem[4:]) != int(turns[0].stem[4:]) + 1:
        raise click.ClickException(f"Expected two consecutive GLB turns in {case_dir}")
    output = case_dir / "turntable"
    output.mkdir(parents=True, exist_ok=True)
    bounds = np.stack([trimesh.load(path, force="scene").bounds for path in turns])
    lower, upper = bounds[:, 0].min(axis=0), bounds[:, 1].max(axis=0)
    radius = np.linalg.norm(upper - lower) / 2
    if not np.isfinite(radius) or radius <= 0:
        raise click.ClickException(f"Invalid model bounds: {case_dir}")
    framing = output / "framing.json"
    framing.write_text(json.dumps({
        "center": ((lower + upper) / 2).tolist(),
        "scale": float(0.85 * RADIUS * np.sin(np.radians(FOV / 2)) / radius),
    }, indent=2) + "\n")
    poses = get_camera(frame_count, elevation=40, azimuth_start=15,
                       azimuth_span=360, blender_coord=False).numpy().reshape(-1, 4, 4)
    intrinsic = fov_to_intrinsic(FOV, SIZE, SIZE)
    animations = []
    for state, mesh in zip(("source", "target"), turns):
        folder = output / state
        folder.mkdir(exist_ok=True)
        cameras = []
        for index, pose in enumerate(poses):
            pose = pose.astype(np.float64).copy()
            pose[:3, 3] *= RADIUS
            pose[:3, 1:3] *= -1
            path = folder / f"cam_{index:03d}.txt"
            save_camera(path, intrinsic, np.linalg.inv(pose), size=(SIZE, SIZE))
            cameras.append(str(path))
        with (folder / "render.log").open("w") as log:
            result = subprocess.run([
                blender, "--background", "--factory-startup", "--threads", "8",
                "--python-exit-code", "1", "--python",
                str(ROOT / "tools/rendering/utils_render_glb_blender.py"), "--", str(mesh),
                str(ROOT / "data/edithero_lighting/studio.exr"), str(framing), *cameras,
            ], stdout=log, stderr=subprocess.STDOUT)
        if result.returncode:
            raise click.ClickException(f"Blender failed; see {folder / 'render.log'}")
        frames = [white_frame(folder / f"rgb_{index:03d}.png") for index in range(frame_count)]
        frames[0].save(output / f"{state}.gif", save_all=True, append_images=frames[1:],
                       duration=100, loop=0, disposal=2)
        animations.append(frames)
        click.echo(f"Saved {output / f'{state}.gif'}", err=True)
    comparison = []
    for source, target in zip(*animations):
        frame = Image.new("RGB", (SIZE * 2, SIZE + 24), "white")
        frame.paste(source, (0, 24))
        frame.paste(target, (SIZE, 24))
        labels = ImageDraw.Draw(frame)
        labels.text((8, 5), "Source", fill="black")
        labels.text((SIZE + 8, 5), "Target", fill="black")
        comparison.append(frame)
    comparison[0].save(output / "comparison.gif", save_all=True,
                       append_images=comparison[1:], duration=100, loop=0, disposal=2)


@click.command()
@click.option("--case", "cases", multiple=True, help="Case directory name; omit to render all local cases.")
@click.option("--frames", type=click.IntRange(min=4), default=36, show_default=True)
def main(cases, frames):
    blender = shutil.which("blender")
    if blender is None:
        raise click.ClickException("Blender is required; add its executable to PATH.")
    if not (ROOT / "data/edithero_lighting/studio.exr").is_file():
        raise click.ClickException("Missing data/edithero_lighting/studio.exr")
    if any(Path(name).name != name or name in (".", "..") for name in cases):
        raise click.ClickException("Use case directory names, not paths.")
    directories = [ROOT / "data/edithero" / name for name in cases] if cases else sorted(
        path for path in (ROOT / "data/edithero").iterdir() if path.is_dir())
    if not directories:
        raise click.ClickException("No local EditHero cases found.")
    for directory in directories:
        render_case(directory, blender, frames)


if __name__ == "__main__":
    main()
