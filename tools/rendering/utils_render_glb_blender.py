"""Render a GLB from saved GTR cameras inside Blender."""

import sys
import json
from math import pi
from pathlib import Path

import bpy
from mathutils import Matrix, Vector


def render(mesh_path, hdri_path, framing_path, camera_paths, mask_node=None):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=mesh_path)
    framing = json.loads(Path(framing_path).read_text())
    gltf_to_blender = Matrix.Rotation(pi / 2, 4, "X")
    center = gltf_to_blender.to_3x3() @ Vector(framing["center"])
    transform = Matrix.Scale(framing["scale"], 4) @ Matrix.Translation(-center)
    for obj in list(bpy.context.scene.objects):
        if obj.parent is None:
            obj.matrix_world = transform @ obj.matrix_world
    scene = bpy.context.scene
    if mask_node is not None:
        part = scene.objects.get(mask_node)
        if part is None or part.type != "MESH":
            raise ValueError(f"Missing mesh node: {mask_node}")
        for obj in scene.objects:
            if obj.type == "MESH" and obj != part:
                obj.hide_render = True
    scene.render.engine = "CYCLES"
    scene.cycles.samples = 24
    scene.cycles.use_denoising = True
    scene.cycles.max_bounces = scene.cycles.diffuse_bounces = scene.cycles.glossy_bounces = 12
    scene.cycles.transparent_max_bounces = scene.cycles.transmission_bounces = 12
    scene.render.film_transparent = True
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.world = bpy.data.worlds.new("Studio")
    scene.world.use_nodes = True
    nodes = scene.world.node_tree.nodes
    links = scene.world.node_tree.links
    coordinates = nodes.new("ShaderNodeTexCoord")
    environment = nodes.new("ShaderNodeTexEnvironment")
    environment.image = bpy.data.images.load(hdri_path)
    background = nodes["Background"]
    background.inputs["Strength"].default_value = 1.6
    links.new(coordinates.outputs["Generated"], environment.inputs["Vector"])
    links.new(environment.outputs["Color"], background.inputs["Color"])

    camera = bpy.data.cameras.new("Camera")
    camera.sensor_fit = "HORIZONTAL"
    camera.clip_start = 0.1
    camera.clip_end = 100.0
    scene.camera = bpy.data.objects.new("Camera", camera)
    scene.collection.objects.link(scene.camera)

    # Match Blender's glTF world-axis conversion and flip OpenCV camera Y/Z.
    opencv_to_blender = Matrix.Diagonal((1, -1, -1, 1))
    for path in map(Path, camera_paths):
        lines = path.read_text().splitlines()
        world_to_camera = Matrix([list(map(float, row.split())) for row in lines[1:5]])
        focal, _, _, _, height, width = map(float, lines[-1].split())
        scene.camera.matrix_world = gltf_to_blender @ world_to_camera.inverted() @ opencv_to_blender
        camera.lens = focal * camera.sensor_width / width
        scene.render.resolution_x = int(width)
        scene.render.resolution_y = int(height)
        scene.render.filepath = str(path.with_name(path.name.replace("cam_", "rgb_")).with_suffix(".png"))
        bpy.ops.render.render(write_still=True)


if __name__ == "__main__":
    mesh, hdri, framing, *cameras = sys.argv[sys.argv.index("--") + 1:]
    mask_node = None
    if cameras[:1] == ["--mask-node"]:
        _, mask_node, *cameras = cameras
    render(mesh, hdri, framing, cameras, mask_node)
