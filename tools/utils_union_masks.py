"""Render source/target part unions at the step-1 camera poses."""
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image, ImageChops, ImageFilter

MASK_NODES = {
    "figure_head_replace": "slot_head_hair",
    "plane_nose_replace": "slot_nose",
    "robot_cap_replace": "slot_head",
    "lantern_red_cap_replace": "slot_top_cap",
    "archer_shield_replace": "slot_shield",
    "lantern_shade_replace": "slot_globe",
    "car_leaf_replace": "slot_leaves",
    "robot_ring_replace": "slot_cyan_ring",
}


def prepare_union_masks(dataset, case, source_views):
    case_dir = source_views.parent.parent
    output = case_dir / "union_masks"
    names = [f"mask_{index:03d}.png" for index in range(4)]
    if all((output / name).is_file() for name in names):
        return output

    if dataset != "edithero" or case not in MASK_NODES:
        raise ValueError("No automatic part mapping for this case; pass an aligned mask directory")
    legacy = case_dir / "gt_masks"
    if all((legacy / name).is_file() for name in names):
        output.mkdir(exist_ok=True)
        for name in names:
            shutil.copyfile(legacy / name, output / name)
        return output

    blender = shutil.which("blender")
    if blender is None:
        raise ValueError("Blender is required to generate union masks")
    renderer = Path(__file__).with_name("utils_render_glb_blender.py").resolve()
    data_dir = renderer.parent.parent / "data"
    meshes = sorted((data_dir / dataset / case).glob("turn[0-9][0-9].glb"))
    if len(meshes) != 2:
        raise ValueError("Expected a source/target GLB pair; run step 0 first")
    hdri = data_dir / "edithero_lighting/studio.exr"
    framing = source_views / "framing.json"
    cameras = [source_views / f"cam_{index:03d}.txt" for index in range(4)]
    for path in [*meshes, hdri, framing, *cameras]:
        if not path.is_file():
            raise ValueError(f"Missing file needed to render union masks: {path}. Run steps 0 and 1 first.")

    with TemporaryDirectory(prefix="union-masks-") as tmp:
        renders = []
        for mesh in meshes:
            folder = Path(tmp) / mesh.stem
            folder.mkdir()
            for camera in cameras:
                shutil.copyfile(camera, folder / camera.name)
            try:
                subprocess.run([
                    blender, "-b", "-t", "8", "--python-exit-code", "1", "--python", str(renderer), "--",
                    str(mesh), str(hdri), str(framing.resolve()), "--mask-node", MASK_NODES[case],
                    *(str(folder / camera.name) for camera in cameras),
                ], check=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            except subprocess.CalledProcessError as error:
                raise ValueError(f"Blender failed rendering {mesh.name}:\n{error.stdout[-2000:]}") from error
            renders.append(folder)

        for index, name in enumerate(names):
            with Image.open(renders[0] / f"rgb_{index:03d}.png") as source, Image.open(renders[1] / f"rgb_{index:03d}.png") as target:
                alpha = ImageChops.lighter(source.getchannel("A"), target.getchannel("A"))
                alpha.point(lambda value: 255 if value > 16 else 0).filter(ImageFilter.MaxFilter(9)).save(Path(tmp) / name)
        output.mkdir(exist_ok=True)
        for name in names:
            shutil.copyfile(Path(tmp) / name, output / name)
    return output
