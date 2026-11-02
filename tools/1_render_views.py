"""
Render a vertex-colored mesh at fixed multi-view cameras and write GTR input (rgb_*.png + cam_*.txt).

Camera presets share GTR's world frame (y up, azimuth 0 at +z):
  imagedream: elevation 5, azimuth 0/90/180/270
  zero123pp:  elevation 20/-10, azimuth 30/90/150/210/270/330 (same as snap_gtr/scripts/prepare_mv.py)
"""
import math
import sys
from pathlib import Path

import click
import numpy as np
import torch
from PIL import Image

GTR_ROOT = Path(__file__).resolve().parent.parent / "snap_gtr"
sys.path.insert(0, str(GTR_ROOT))
sys.path.insert(0, str(GTR_ROOT / "scripts"))

from prepare_mv import prepare_cameras  # noqa: E402
from data.dataset_utils import load_camera, get_projection_matrix_np, invert_transform_np  # noqa: E402
from utils.mesh_utils import load_mesh  # noqa: E402
from utils.render_utils import NVDiffRasterizerContext  # noqa: E402

PRESETS = {
    "imagedream": dict(elevation=[5] * 4, azimuth=[0, 90, 180, 270]),
    "zero123pp": dict(elevation=[20, -10, 20, -10, 20, -10], azimuth=[30, 90, 150, 210, 270, 330]),
}


def camera_to_mvp(cam_file):
    """Same conventions as load_eval_data in snap_gtr/scripts/inference.py"""
    cam_ext, fx, fy, cx, cy, height, width = load_camera(cam_file)
    fovx_deg = math.degrees(math.atan(width / 2 / fx) * 2)
    fovy_deg = math.degrees(math.atan(height / 2 / fy) * 2)
    proj_mtx = get_projection_matrix_np(fovx_deg, fovy_deg, near_clip=0.1, far_clip=100.0)
    opengl_c2w = np.linalg.inv(cam_ext)
    opengl_c2w[:3, 1:3] *= -1
    m2v = torch.FloatTensor(invert_transform_np(opengl_c2w))
    return torch.as_tensor(proj_mtx, dtype=torch.float32) @ m2v


@click.command()
@click.option("--mesh", "mesh_file", type=str, required=True, help="Vertex-colored mesh (e.g. GTR mesh.obj)")
@click.option("--out_dir", type=str, required=True, help="Output dir for rgb_*.png and cam_*.txt")
@click.option("--preset", type=click.Choice(list(PRESETS)), default="imagedream")
@click.option("--res", type=int, default=256, help="Render resolution")
@click.option("--fov", type=float, default=30.0)
@click.option("--radius", type=float, default=4.0)
def main(mesh_file, out_dir, preset, res, fov, radius):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    elevation, azimuth = PRESETS[preset]["elevation"], PRESETS[preset]["azimuth"]
    num_views = len(azimuth)

    prepare_cameras(
        str(out_dir), fov, (res, res),
        theta_list=[90 - e for e in elevation],
        phi_list=[90 - a for a in azimuth],
        radius_list=[radius] * num_views,
    )

    mesh = load_mesh(mesh_file)
    device = torch.device("cuda")
    v = torch.from_numpy(np.array(mesh.vertices, dtype=np.float32)).contiguous().to(device)
    f = torch.from_numpy(np.array(mesh.faces, dtype=np.int32)).contiguous().to(device)
    vc = torch.from_numpy(np.array(mesh.visual.vertex_colors, dtype=np.float32) / 255.0).contiguous().to(device)

    mvp = torch.stack([camera_to_mvp(out_dir / f"cam_{i:03d}.txt") for i in range(num_views)]).to(device)
    ctx = NVDiffRasterizerContext(device=device)
    v_clip = ctx.vertex_transform(v, mvp)
    rast, _ = ctx.rasterize(v_clip, f, (res, res))
    rgb, _ = ctx.interpolate(vc[:, :3].contiguous(), rast, f)
    alpha = (rast[..., 3:] > 0).float()
    rgba = torch.cat([rgb, alpha], dim=-1)
    rgba = ctx.antialias(rgba, rast, v_clip, f).clamp(0, 1)
    rgba = (rgba.cpu().numpy() * 255.0).astype(np.uint8)

    for i in range(num_views):
        Image.fromarray(rgba[i], mode="RGBA").save(out_dir / f"rgb_{i:03d}.png")
    print(f"Saved {num_views} views ({preset}) to {out_dir}")


if __name__ == "__main__":
    main()
