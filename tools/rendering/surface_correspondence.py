"""Ray-cast source mesh correspondences in the project's saved camera system."""
import json
import sys
from math import pi
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree


def main():
    mesh_path, framing_path, output_path, *camera_paths = sys.argv[sys.argv.index('--') + 1:]
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=mesh_path)
    framing = json.loads(Path(framing_path).read_text())
    rotation = Matrix.Rotation(pi / 2, 4, 'X')
    center = rotation.to_3x3() @ Vector(framing['center'])
    transform = Matrix.Scale(framing['scale'], 4) @ Matrix.Translation(-center)
    for obj in list(bpy.context.scene.objects):
        if obj.parent is None:
            obj.matrix_world = transform @ obj.matrix_world
    bpy.context.view_layer.update()
    vertices, triangles = [], []
    depsgraph = bpy.context.evaluated_depsgraph_get()
    for obj in bpy.context.scene.objects:
        if obj.type != 'MESH':
            continue
        evaluated = obj.evaluated_get(depsgraph)
        mesh = evaluated.to_mesh()
        mesh.calc_loop_triangles()
        offset = len(vertices)
        vertices.extend(evaluated.matrix_world @ v.co for v in mesh.vertices)
        triangles.extend(tuple(offset + i for i in t.vertices) for t in mesh.loop_triangles)
        evaluated.to_mesh_clear()
    if not triangles:
        raise ValueError('Source mesh has no triangles')
    bvh = BVHTree.FromPolygons(vertices, triangles, all_triangles=True)
    cameras = []
    for path in camera_paths:
        rows = Path(path).read_text().splitlines()
        extrinsic = Matrix([list(map(float, row.split())) for row in rows[1:5]])
        fx, fy, cx, cy, height, width = map(float, rows[-1].split())
        pose = rotation @ extrinsic.inverted()
        cameras.append(dict(pose=pose, world_to_camera=extrinsic @ rotation.inverted(),
                            fx=fx, fy=fy, cx=cx, cy=cy, height=int(height), width=int(width)))
    reference = cameras[0]
    camera_count, height, width = len(cameras), reference['height'], reference['width']
    positions = np.zeros((camera_count, height, width, 3), np.float32)
    depth = np.zeros((camera_count, height, width), np.float32)
    hit = np.zeros((camera_count, height, width), bool)
    visible = np.zeros_like(hit)
    uv = np.zeros((camera_count, height, width, 2), np.float32)
    reference_eye = reference['pose'].translation
    for view, camera in enumerate(cameras):
        eye = camera['pose'].translation
        for y in range(height):
            for x in range(width):
                direction = camera['pose'].to_3x3() @ Vector(
                    ((x + .5 - camera['cx']) / camera['fx'],
                     (y + .5 - camera['cy']) / camera['fy'], 1))
                location, normal, triangle, distance = bvh.ray_cast(eye, direction.normalized())
                if location is None:
                    continue
                hit[view, y, x] = True
                positions[view, y, x] = location
                depth[view, y, x] = (camera['world_to_camera'] @ location).z
                ref = reference['world_to_camera'] @ location
                if ref.z <= 0:
                    continue
                # uv uses image-array pixel-center coordinates (integer centers).
                u = reference['fx'] * ref.x / ref.z + reference['cx'] - .5
                v = reference['fy'] * ref.y / ref.z + reference['cy'] - .5
                uv[view, y, x] = (u, v)
                if not (0 <= u <= width - 1 and 0 <= v <= height - 1):
                    continue
                ray = location - reference_eye
                first, _, _, _ = bvh.ray_cast(reference_eye, ray.normalized(), ray.length + 1e-4)
                if first is not None and (first - location).length <= 1e-4:
                    visible[view, y, x] = True
        print('SURFACE', view, 'hits', int(hit[view].sum()),
              'reference-visible', int(visible[view].sum()), flush=True)
    np.savez_compressed(output_path, positions=positions, depth=depth, hit=hit,
                        reference_visible=visible, reference_uv=uv)


if __name__ == '__main__':
    main()
