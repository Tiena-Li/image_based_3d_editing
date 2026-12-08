"""Lift DINO difference onto raycast source surfaces and reproject to inputs."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.image_utils import load_rgb

import argparse
import json
import numpy as np
from PIL import Image
from scipy.spatial import cKDTree
import trimesh
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tools.rendering.project_reference_difference import project


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", default="plane_nose_replace")
    opts = parser.parse_args()
    if Path(opts.case).name != opts.case or opts.case in {".", ".."}:
        parser.error("Use a case directory name")
    root = Path(__file__).resolve().parents[2]
    base = root / "results/edithero" / opts.case
    out = base / "05_09_dino_features/geometry_projection"
    out.mkdir(exist_ok=True)
    with np.load(base / "05_09_dino_features/difference.npz") as z:
        d = z["cosine_distance"].astype("float32")
    # Float bilinear upsampling, no threshold.
    d = np.asarray(Image.fromarray(d).resize((256, 256), Image.Resampling.BILINEAR))
    with np.load(base / "05_06_geometry_difference/source_surfaces.npz") as z:
        maps, valid = project(d, z["reference_uv"], z["reference_visible"])
        positions = z["positions"]
        hit = z["hit"]
    maximum = max(float(d.max()), 1e-8)
    cmap = plt.get_cmap("inferno")
    points = positions[hit]
    values = maps[hit]
    known = valid[hit]
    colors = np.tile(np.array([0.55, 0.55, 0.55, 1.0]), (len(points), 1))
    colors[known] = cmap(values[known] / maximum)
    cloud = trimesh.points.PointCloud(points, colors=np.round(colors * 255).astype("uint8"))
    cloud.export(out / "surface_heatmap.ply")
    # Original GLB coordinates are converted to the same rotated/scaled raycast frame.
    meshes = sorted((root / "data/edithero" / opts.case).glob("turn[0-9][0-9].glb"))
    if len(meshes) != 2:
        raise ValueError("Expected a source/target mesh pair; the earlier mesh is the source")
    scene = trimesh.load(meshes[0], force="scene")
    mesh = scene.to_geometry() if hasattr(scene, "to_geometry") else scene.dump(concatenate=True)
    framing = json.loads((base / "1_render_views/source/framing.json").read_text())
    rotation = trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0])
    mesh.apply_transform(rotation)
    mesh.vertices = (mesh.vertices - np.asarray(framing["center"]) @ rotation[:3, :3].T) * framing[
        "scale"
    ]
    # Subdivide for display sampling, without smoothing or changing the source surface.
    vertices, faces = trimesh.remesh.subdivide_to_size(
        mesh.vertices, mesh.faces, max_edge=0.02, max_iter=5
    )
    distance, indices = cKDTree(points).query(vertices)
    rgba = np.tile([140, 140, 140, 255], (len(vertices), 1)).astype("uint8")
    supported = (distance < 0.03) & known[indices]
    rgba[supported] = np.round(cmap(values[indices[supported]] / maximum) * 255).astype("uint8")
    colored = trimesh.Trimesh(vertices=vertices, faces=faces, vertex_colors=rgba, process=False)
    colored.export(out / "mesh_heatmap.glb")
    # 3D previews use exact raycast surface samples, not interpolated mesh vertex labels.
    fig = plt.figure(figsize=(13, 5))
    for i, azimuth in enumerate([20, 110, 200, 290]):
        ax = fig.add_subplot(1, 4, i + 1, projection="3d")
        step = max(len(points) // 18000, 1)
        ax.scatter(*points[::step].T, c=colors[::step], s=1, depthshade=False)
        ax.view_init(elev=25, azim=azimuth)
        ax.set_box_aspect(np.ptp(points, axis=0))
        ax.set_axis_off()
        ax.set_title(f"3D surface | azimuth {azimuth}")
    fig.suptitle(
        "DINO difference lifted to source mesh surfaces | gray: no reference evidence\nPoint-sampled surface preview; all angles share the same heat scale"
    )
    fig.tight_layout()
    fig.savefig(out / "surface_3d_overview.png", dpi=170)
    plt.close(fig)
    fig, axes = plt.subplots(3, 4, figsize=(12, 9))
    for view in range(4):
        image = np.asarray(load_rgb(base / f"1_render_views/source/rgb_{view:03d}.png"))
        axes[0, view].imshow(image)
        axes[0, view].set_title(f"Source {view}")
        # Unknown black in display; validity is retained separately in NPZ.
        axes[1, view].imshow(
            np.where(valid[view], maps[view], 0), cmap="inferno", vmin=0, vmax=maximum
        )
        axes[1, view].set_title("Projected DINO difference")
        axes[2, view].imshow(image)
        axes[2, view].imshow(
            maps[view],
            cmap="inferno",
            vmin=0,
            vmax=maximum,
            alpha=np.where(valid[view], 0.7, 0),
        )
        axes[2, view].set_title("Visible-surface overlay")
        for row in range(3):
            axes[row, view].axis("off")
    fig.suptitle(
        "Reference DINO difference -> source geometry -> four views\nShared scale; black can mean no evidence, consult saved validity. No hidden/new geometry inferred."
    )
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out / "reprojection_overview.png", dpi=170)
    plt.close(fig)
    np.savez_compressed(out / "projection.npz", D=d, M=maps, valid=valid, source_hit=hit)
    assert np.allclose(maps[0][valid[0]], d[valid[0]], atol=1e-4)
    (out / "config.json").write_text(
        json.dumps(
            dict(
                method="DINO cosine difference; bilinear resize; ray-visible source surface backward projection",
                display_range=[0, maximum],
                valid_pixels=valid.sum((1, 2)).tolist(),
                mesh_display="Original source surface subdivided, nearest raycast-sample colors within .03 world units; approximate visualization, raw reprojection uses exact cached UV",
                limitation="No target geometry; hidden source surfaces and geometry beyond source silhouette are unsupported",
            ),
            indent=2,
        )
    )
    print("Saved", out)


if __name__ == "__main__":
    main()
