"""
Build a synthetic 3D edit case: add a shaded cube to a vertex-colored mesh, then render
original views, edited views, and per-view edit masks with the same cameras (1_render_views.py).
"""
import subprocess
import sys
from pathlib import Path

import click
import numpy as np
import trimesh
from PIL import Image, ImageFilter

TOOLS_DIR = Path(__file__).resolve().parent
LIGHT_DIR = np.array([0.3, 0.8, 0.5]) / np.linalg.norm([0.3, 0.8, 0.5])


def make_cube(center, size, color, yaw_deg=0.0):
    """Cube with per-face shading so its edges stay visible without lighting in the renderer"""
    cube = trimesh.creation.box(extents=[size] * 3)
    cube.apply_transform(trimesh.transformations.rotation_matrix(np.radians(yaw_deg), [0, 1, 0]))
    cube.apply_translation(center)
    cube.unmerge_vertices()
    shade = 0.55 + 0.45 * np.clip(cube.face_normals @ LIGHT_DIR, 0, 1)
    face_rgb = np.clip(np.array(color)[None] * shade[:, None], 0, 255)
    vertex_rgb = np.repeat(face_rgb, 3, axis=0)  # unmerged: face i owns vertices 3i..3i+2
    cube.visual.vertex_colors = np.concatenate([vertex_rgb, np.full((len(vertex_rgb), 1), 255)], 1).astype(np.uint8)
    return cube


def with_colors(mesh, rgb):
    mesh = mesh.copy()
    mesh.visual.vertex_colors = np.tile(np.array([*rgb, 255], dtype=np.uint8), (len(mesh.vertices), 1))
    return mesh


def render(mesh_file, out_dir, preset, res):
    subprocess.run(
        [sys.executable, str(TOOLS_DIR / "1_render_views.py"), "--mesh", str(mesh_file),
         "--out_dir", str(out_dir), "--preset", preset, "--res", str(res)],
        check=True,
    )


@click.command()
@click.option("--mesh", "mesh_file", type=str, required=True, help="Vertex-colored source mesh")
@click.option("--out_dir", type=str, required=True)
@click.option("--center", type=float, nargs=3, required=True, help="Cube center in GTR world coords (y up, front +z)")
@click.option("--size", type=float, default=0.22)
@click.option("--color", type=int, nargs=3, default=(220, 30, 30))
@click.option("--yaw", type=float, default=45.0, help="Cube rotation around the up axis, degrees")
@click.option("--preset", type=str, default="imagedream")
@click.option("--res", type=int, default=256)
@click.option("--dilate", type=int, default=9, help="Mask dilation kernel size in pixels (odd)")
def main(mesh_file, out_dir, center, size, color, yaw, preset, res, dilate):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    src = trimesh.load(mesh_file, process=False)
    cube = make_cube(center, size, color, yaw)

    edited = trimesh.util.concatenate([src, cube])
    edited.export(out_dir / "edited_mesh.obj")
    # mask mesh: source black, cube white, so occlusion by the source is respected
    marker = trimesh.util.concatenate([with_colors(src, (0, 0, 0)), with_colors(cube, (255, 255, 255))])
    marker.export(out_dir / "marker_mesh.obj")

    render(mesh_file, out_dir / "orig", preset, res)
    render(out_dir / "edited_mesh.obj", out_dir / "edited", preset, res)
    render(out_dir / "marker_mesh.obj", out_dir / "marker", preset, res)

    (out_dir / "mask").mkdir(exist_ok=True)
    for marker_file in sorted((out_dir / "marker").glob("rgb_*.png")):
        rgba = np.array(Image.open(marker_file))
        mask = Image.fromarray(((rgba[..., 0] > 127) & (rgba[..., 3] > 127)).astype(np.uint8) * 255)
        if dilate > 1:
            mask = mask.filter(ImageFilter.MaxFilter(dilate))
        mask.save(out_dir / "mask" / marker_file.name.replace("rgb_", "mask_"))
    print(f"Saved edit case to {out_dir}")


if __name__ == "__main__":
    main()
