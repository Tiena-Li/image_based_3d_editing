"""Render aligned source/target part masks and cache soft evaluation regions."""
import argparse
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np
from PIL import Image
from tools.rendering.utils_union_masks import MASK_NODES
from tools.attention.utils_preview_query_masks import soft_query_regions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', required=True, choices=MASK_NODES)
    args = parser.parse_args()
    project = Path(__file__).resolve().parents[2]
    base = project/'results/edithero'/args.case
    output = base/'05_00_attention_part_masks'
    meshes = sorted((project/'data/edithero'/args.case).glob('turn[0-9][0-9].glb'))
    if len(meshes) != 2:
        raise ValueError('Expected one source/target pair')
    for state, mesh in zip(['source','target'], meshes):
        folder = output/state
        folder.mkdir(parents=True, exist_ok=True)
        cameras = [folder/f'cam_{i:03d}.txt' for i in range(4)]
        for camera in cameras:
            shutil.copyfile(base/'1_render_views/source'/camera.name, camera)
        if not all((folder/f'mask_{i:03d}.png').exists() for i in range(4)):
            command = [shutil.which('blender'), '-b', '-t', '8', '--python-exit-code', '1', '--python',
                str(project/'tools/rendering/utils_render_glb_blender.py'), '--', str(mesh),
                str(project/'data/edithero_lighting/studio.exr'),
                str(base/'1_render_views/source/framing.json'), '--mask-node', MASK_NODES[args.case],
                *map(str,cameras)]
            with (folder/'render.log').open('w') as log:
                subprocess.run(command, check=True, stdout=log, stderr=subprocess.STDOUT)
            for i in range(4):
                with Image.open(folder/f'rgb_{i:03d}.png') as im:
                    im.getchannel('A').save(folder/f'mask_{i:03d}.png')
    soft = output/'soft_query_masks'
    soft.mkdir(exist_ok=True)
    for view in range(4):
        paths = dict(source=str(output/f'source/mask_{view:03d}.png'),
                     target=str(output/f'target/mask_{view:03d}.png'),
                     source_image=str(base/f'1_render_views/source/rgb_{view:03d}.png'),
                     target_image=str(base/f'1_render_views/target/rgb_{view:03d}.png'))
        regions = soft_query_regions(paths,256)
        values = np.stack(list(regions.values()))
        assert np.allclose(values.sum(0),1,atol=1e-6) and values.min() >= -1e-6
        np.savez_compressed(soft/f'view{view}_256x256.npz', **regions)
    print(soft)


if __name__ == '__main__':
    main()
