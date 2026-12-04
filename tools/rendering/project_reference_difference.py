"""Transfer RGB reference differences through visible source mesh surfaces."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
from PIL import Image


def rgb(path):
    with Image.open(path) as image:
        rgba = image.convert('RGBA')
        if rgba.size != (256, 256):
            raise ValueError(f'Expected 256x256 aligned image: {path}')
        return np.asarray(Image.alpha_composite(Image.new('RGBA', rgba.size, 'white'), rgba)
                          .convert('RGB'), dtype=np.float32) / 255


def project(difference, uv, visible):
    """Backward-warp D from reference to each visible source surface pixel."""
    height, width = difference.shape
    u, v = uv[..., 0], uv[..., 1]
    valid = visible & (u >= 0) & (u <= width-1) & (v >= 0) & (v <= height-1)
    u, v = np.clip(u, 0, width-1), np.clip(v, 0, height-1)
    x0, y0 = np.floor(u).astype(int), np.floor(v).astype(int)
    x1, y1 = np.minimum(x0+1, width-1), np.minimum(y0+1, height-1)
    dx, dy = u-x0, v-y0
    values = ((1-dx)*(1-dy)*difference[y0,x0] + dx*(1-dy)*difference[y0,x1]
              + (1-dx)*dy*difference[y1,x0] + dx*dy*difference[y1,x1])
    return np.where(valid, values, 0).astype(np.float32), valid


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', default='plane_nose_replace')
    parser.add_argument('--blender', default=shutil.which('blender') or '/data1/test_user/envs/3d-editing/bin/blender')
    parser.add_argument('--out', type=Path)
    opts = parser.parse_args()
    if Path(opts.case).name != opts.case or opts.case in {'.', '..'}:
        parser.error('Use a case directory name')
    root = Path(__file__).resolve().parents[2]
    base = root / 'results/edithero' / opts.case
    output = opts.out or base / '05_06_geometry_difference'
    output.mkdir(parents=True, exist_ok=True)
    meshes = sorted((root / 'data/edithero' / opts.case).glob('turn[0-9][0-9].glb'))
    if len(meshes) != 2:
        parser.error('Expected source/target pair; only earlier source mesh is used')
    render = base / '1_render_views/source'
    sources = [rgb(render / f'rgb_{i:03d}.png') for i in range(4)]
    target = rgb(base / '1_render_views/target/rgb_000.png')
    difference = np.abs(sources[0] - target).mean(-1)
    cache = output / 'source_surfaces.npz'
    # Always ray-cast current mesh/cameras, avoiding silently stale geometry.
    with (output / 'raycast.log').open('w') as log:
        subprocess.run([opts.blender, '-b', '-t', '8', '--factory-startup',
                        '--python-exit-code', '1', '--python',
                        str(root / 'tools/rendering/utils_surface_correspondence_blender.py'), '--',
                        str(meshes[0]), str(render / 'framing.json'), str(cache),
                        *[str(render / f'cam_{i:03d}.txt') for i in range(4)]],
                       check=True, stdout=log, stderr=subprocess.STDOUT)
    with np.load(cache) as z:
        maps, valid = project(difference, z['reference_uv'], z['reference_visible'])
        hit = z['hit']
        uv = z['reference_uv']
    yy, xx = np.indices((256, 256))
    reprojection_error = np.linalg.norm(uv[0] - np.stack([xx, yy], -1), axis=-1)[valid[0]]
    if not len(reprojection_error) or reprojection_error.max() > .01:
        raise RuntimeError('Reference self-projection failed pixel-coordinate check')
    # Raycast silhouette vs existing render alpha checks GLB axes and camera convention.
    ious = []
    for view in range(4):
        with Image.open(render / f'rgb_{view:03d}.png') as image:
            silhouette = np.asarray(image.convert('RGBA').getchannel('A')) > 127
        union = (silhouette | hit[view]).sum()
        iou = float((silhouette & hit[view]).sum() / union) if union else 1.
        ious.append(iou)
        if iou < .95:
            raise RuntimeError(f'Geometry/render silhouette mismatch in view {view}: {iou}')
    if not np.allclose(maps[0][valid[0]], difference[valid[0]], atol=1e-4):
        raise RuntimeError('Reference D failed identity round trip')
    np.savez_compressed(output / 'projection.npz', D=difference, M=maps, valid=valid,
                        source_hit=hit, unsupported_reference=np.where(hit[0], 0, difference))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    images = [target, *sources]
    values = np.concatenate([difference[None], maps])
    known = np.concatenate([np.ones((1,256,256), bool), valid])
    # Share the same range across all D/M panels; no per-view normalization.
    vmax = max(float(difference.max()), 1e-8)
    fig, axes = plt.subplots(4, 5, figsize=(15, 12))
    cmap = plt.get_cmap('inferno').copy(); cmap.set_bad('#808080')
    for i in range(5):
        axes[0,i].imshow(images[i])
        axes[0,i].set_title('Target reference / D' if i == 0 else f'Source view {i-1} / projected D', fontsize=10)
        axes[1,i].imshow(images[i])
        heat = axes[1,i].imshow(np.ma.array(values[i], mask=~known[i]), cmap=cmap,
                                vmin=0, vmax=vmax, alpha=.7)
        axes[2,i].imshow(np.ma.array(values[i], mask=~known[i]), cmap=cmap, vmin=0, vmax=vmax)
        if i == 0:
            axes[3,i].imshow(np.where(hit[0], 0, difference), cmap='inferno', vmin=0, vmax=vmax)
            axes[3,i].set_title('D outside source silhouette (unmapped)', fontsize=9)
        else:
            axes[3,i].imshow(valid[i-1], cmap='gray', vmin=0, vmax=1)
            axes[3,i].set_title('White: visible in reference; black: unknown', fontsize=8)
        for row in range(4):axes[row,i].axis('off')
    fig.suptitle('RGB difference -> source mesh -> four cameras (visibility checked)\n'
                 'Rows: inputs / overlay / transferred difference (gray = unknown) / coverage\n'
                 'Old surfaces only; no attention, segmentation, dilation or inferred hidden/new geometry', fontsize=12)
    fig.subplots_adjust(left=.01,right=.94,top=.9,bottom=.02,wspace=.03,hspace=.1)
    fig.colorbar(heat,cax=fig.add_axes([.96,.38,.012,.3]),label='Direct RGB difference; shared scale')
    fig.savefig(output / 'overview.png', dpi=140, bbox_inches='tight');plt.close(fig)
    plt.imsave(output / 'D.png', difference,cmap='inferno',vmin=0,vmax=vmax)
    for view in range(4):
        plt.imsave(output / f'M_source_{view:03d}.png', np.ma.array(maps[view],mask=~valid[view]),
                   cmap=cmap,vmin=0,vmax=vmax)
        Image.fromarray(valid[view].astype('uint8')*255).save(output / f'visible_{view:03d}.png')
    config = dict(case=opts.case, source_mesh=str(meshes[0]), geometry='Raycast first mesh only; source framing and saved OpenCV cameras',
        operation='Backward projection of each target-view source surface into reference camera; bilinear D sampling',
        visibility='Reference ray first intersection must match surface within 1e-4 world units',
        pixel_centers='Ray uses x+.5,y+.5; projected array indices subtract .5',
        limitation='Only surfaces visible in reference receive values; hidden/new surfaces remain unknown',
        source_silhouette_iou=ious, reference_roundtrip_max_pixels=float(reprojection_error.max()),
        visible_pixels=[int(v.sum()) for v in valid], display_range=[0,vmax])
    (output / 'config.json').write_text(json.dumps(config,indent=2)+'\n')
    print(json.dumps(config,indent=2));print('Saved:',output / 'overview.png')

    from tools.analysis.utils_difference_masks import export_masks
    export_masks(output, difference, maps, valid)

if __name__ == '__main__':
    main()
