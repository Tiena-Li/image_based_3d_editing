"""Render the source or target model from the four fixed ImageDream cameras."""
import shutil
import json
import subprocess
import sys
from pathlib import Path

import click
import numpy as np
import trimesh
from PIL import Image

GTR_ROOT = Path(__file__).resolve().parents[2] / "snap_gtr"
sys.path.insert(0, str(GTR_ROOT))
sys.path.insert(0, str(GTR_ROOT / "scripts"))
sys.path.insert(0, str(GTR_ROOT.parent / "ImageDream/extern/ImageDream"))

from prepare_mv import fov_to_intrinsic, save_camera  # noqa: E402
from imagedream.camera_utils import get_camera  # noqa: E402

RESOLUTION = 256
FOV = 30.0
RADIUS = 4.0
AZIMUTHS = (15, 105, 195, 285)
ELEVATION = 40
PRESETS = {
    "imagedream": dict(elevation=[ELEVATION] * len(AZIMUTHS), azimuth=AZIMUTHS),
    "zero123pp": dict(elevation=[20, -10] * 3, azimuth=[30, 90, 150, 210, 270, 330]),
}


@click.command()
@click.option("--dataset", type=click.Choice(["edithero"]), required=True)
@click.option("--case", "case_name", required=True)
@click.option("--state", type=click.Choice(["source", "target"]), default="source", show_default=True)
def main(dataset, case_name, state):
    if Path(case_name).name != case_name or case_name == "..":
        raise click.BadParameter("use a case directory name, not a path", param_hint="--case")
    case_dir = Path("data") / dataset / case_name
    turns = sorted(case_dir.glob("turn[0-9][0-9].glb"))
    if len(turns) != 2 or int(turns[1].stem[4:]) != int(turns[0].stem[4:]) + 1:
        raise click.ClickException(f"Expected two consecutive GLB turns in {case_dir}. Run step 0 first.")
    source, target = turns
    mesh_file = source if state == "source" else target
    blender = shutil.which("blender")
    if blender is None:
        raise click.ClickException("Blender is required; add its executable to PATH.")
    hdri = GTR_ROOT.parent / "data/edithero_lighting/studio.exr"
    if not hdri.is_file():
        raise click.ClickException(f"Missing EditHero HDRI: {hdri}")
    out_dir = Path("results") / dataset / case_name / "1_render_views" / state
    out_dir.mkdir(parents=True, exist_ok=True)
    bounds = np.stack([trimesh.load(path, force="scene").bounds for path in turns])
    lower, upper = bounds[:, 0].min(axis=0), bounds[:, 1].max(axis=0)
    center = (lower + upper) / 2
    radius = np.linalg.norm(upper - lower) / 2
    if not np.isfinite(radius) or radius <= 0:
        raise click.ClickException("Invalid model bounds.")
    # Fit a shared bounding sphere inside every perspective view with margin.
    scale = 0.85 * RADIUS * np.sin(np.radians(FOV / 2)) / radius
    framing = out_dir / "framing.json"
    framing.write_text(json.dumps({"center": center.tolist(), "scale": float(scale)}, indent=2) + "\n")
    poses = get_camera(
        len(AZIMUTHS), elevation=ELEVATION, azimuth_start=AZIMUTHS[0], azimuth_span=360,
        blender_coord=False, extra_view=False,
    ).numpy().reshape(-1, 4, 4)
    intrinsic = fov_to_intrinsic(FOV, RESOLUTION, RESOLUTION)
    for index, pose in enumerate(poses):
        pose = pose.astype(np.float64)
        pose[:3, 3] *= RADIUS
        # GTR stores OpenCV extrinsics; get_camera returns OpenGL poses here.
        pose[:3, 1:3] *= -1
        save_camera(out_dir / f"cam_{index:03d}.txt", intrinsic, np.linalg.inv(pose),
                    size=(RESOLUTION, RESOLUTION))

    renderer = Path(__file__).resolve().parents[1] / "rendering/utils_render_glb_blender.py"
    cameras = [str(out_dir.resolve() / f"cam_{index:03d}.txt") for index in range(len(poses))]
    result = subprocess.run([
        blender, "--background", "--factory-startup", "--python-exit-code", "1",
        "--python", str(renderer), "--", str(mesh_file.resolve()), str(hdri),
        str(framing.resolve()), *cameras,
    ])
    if result.returncode:
        raise click.ClickException(f"Blender failed (exit {result.returncode}).")
    frames = Image.new("RGBA", (RESOLUTION * len(poses), RESOLUTION))
    for index in range(len(poses)):
        with Image.open(out_dir / f"rgb_{index:03d}.png") as view:
            frames.paste(view.convert("RGBA"), (index * RESOLUTION, 0))
    frames.save(out_dir / "frames.png")
    print(f"Rendered {mesh_file} to {out_dir}")


if __name__ == "__main__":
    main()
