"""Propagate direct RGB differences through cached reference-to-source attention.

No segmentation, point selection, geometry, diffusion inference or output editing.
"""
import argparse
import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F


def propagate_difference(difference, reference_q, source_k):
    q, k = [torch.as_tensor(x).float() for x in (reference_q, source_k)]
    difference = torch.as_tensor(difference).float()
    if q.ndim != 3 or k.ndim != 3:
        raise ValueError('Expected Q/K with heads, spatial tokens, channels')
    heads, count, dim = q.shape
    side = math.isqrt(count)
    if side * side != count or k.shape != (heads, 4 * count, dim):
        raise ValueError('Expected one reference query frame and four source key frames')
    if difference.shape != (256, 256) or not torch.isfinite(difference).all():
        raise ValueError('Expected finite 256x256 image difference')
    if difference.min() < 0 or difference.max() > 1:
        raise ValueError('Image difference must lie in [0,1]')
    d = F.interpolate(difference[None, None], (side, side), mode='area').flatten()
    numerator = torch.zeros(4 * count)
    denominator = torch.zeros_like(numerator)
    for start in range(0, count, 32):
        stop = min(start + 32, count)
        scores = torch.einsum('hqd,hkd->hqk', q[:, start:stop], k) / math.sqrt(dim)
        # Average heads AFTER each head's softmax over all four views' keys.
        attention = scores.softmax(-1).mean(0)
        numerator += (attention * d[start:stop, None]).sum(0)
        denominator += attention.sum(0)
    m = numerator / denominator.clamp_min(torch.finfo(torch.float32).tiny)
    if not torch.isfinite(m).all() or m.min() < -1e-6 or m.max() > 1 + 1e-6:
        raise RuntimeError('Invalid propagated M')
    return dict(M=m.reshape(4, side, side).numpy(), D_grid=d.reshape(side, side).numpy(),
                weighted_sum=numerator.reshape(4, side, side).numpy(),
                incoming_mass=denominator.reshape(4, side, side).numpy())


def load_rgb(path):
    with Image.open(path) as image:
        # Same white background and RGB preprocessing as the cached model inputs.
        rgba = image.convert('RGBA')
        image = Image.alpha_composite(Image.new('RGBA', rgba.size, 'white'), rgba).convert('RGB')
        if image.size != (256, 256):
            raise ValueError(f'Expected aligned 256x256 input: {path}')
        return np.asarray(image, dtype=np.float32) / 255


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', default='plane_nose_replace')
    parser.add_argument('--cache', type=Path, help='Existing reference_query directory')
    parser.add_argument('--out', type=Path)
    opts = parser.parse_args()
    if Path(opts.case).name != opts.case or opts.case in {'.', '..'}:
        parser.error('Use a case directory name')
    base = Path('results/edithero') / opts.case
    cache = opts.cache or base / '05_04_reference_query'
    output = opts.out or base / '05_05_difference_propagation'
    manifest = json.loads((cache / 'manifest.json').read_text())
    if manifest['case'] != opts.case or not manifest['records']:
        parser.error('Cache case mismatch or empty cache')
    from tools.attention.reference_artifacts import artifact_path
    sources = [load_rgb(artifact_path(cache, f'inputs/source_{v}.png')) for v in range(4)]
    target = load_rgb(artifact_path(cache, 'inputs/reference.png'))
    difference = np.abs(sources[0] - target).mean(-1)
    output.mkdir(parents=True, exist_ok=True)
    np.save(output / 'D.npy', difference)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.imsave(output / 'D.png', difference, cmap='inferno', vmin=0, vmax=1)
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.5))
    for ax, image, title in zip(axes, [sources[0], target, difference],
                                 ['Source view 0', 'Target reference', 'D = mean RGB absolute difference']):
        heat = ax.imshow(image, cmap='inferno', vmin=0, vmax=1)
        ax.set_title(title, fontsize=10); ax.axis('off')
    fig.colorbar(heat, ax=axes[-1], shrink=.7, label='D [0,1]')
    fig.savefig(output / 'inputs_difference.png', dpi=140, bbox_inches='tight'); plt.close(fig)

    results = []
    for record in manifest['records']:
        with np.load(cache / 'features' / record['file']) as z:
            result = propagate_difference(difference, z['target_reference_q'], z['source_k'])
        np.savez_compressed(output / record['file'], **result)
        up = F.interpolate(torch.from_numpy(result['M'])[:, None], (256, 256),
                           mode='bilinear', align_corners=False)[:, 0].numpy()
        results.append((record, up))
    mean = np.mean([up for _, up in results], axis=0)
    vmax = max(float(np.percentile(np.stack([up for _, up in results]), 99)), 1e-8)

    def panel(maps, title, filename):
        fig, axes = plt.subplots(3, 5, figsize=(15, 9))
        for i in range(5):
            image = target if i == 0 else sources[i-1]
            value = difference if i == 0 else maps[i-1]
            maximum = 1 if i == 0 else vmax
            axes[0, i].imshow(image)
            axes[0, i].set_title('Target reference / D' if i == 0 else f'Source view {i-1} / M', fontsize=11)
            axes[1, i].imshow(image)
            heat = axes[1, i].imshow(value, cmap='inferno', vmin=0, vmax=maximum, alpha=.65)
            axes[2, i].imshow(value, cmap='inferno', vmin=0, vmax=maximum)
            for row in range(3):
                axes[row, i].axis('off')
        fig.suptitle(title + '\nTop: inputs | middle: overlays | bottom: continuous D and M (no threshold)', fontsize=12)
        fig.subplots_adjust(left=.01, right=.92, top=.9, bottom=.04, wspace=.03, hspace=.08)
        from matplotlib.cm import ScalarMappable
        from matplotlib.colors import Normalize
        fig.colorbar(ScalarMappable(norm=Normalize(0, 1), cmap='inferno'),
                     cax=fig.add_axes([.94, .57, .012, .25]), label='D: direct RGB difference')
        fig.colorbar(heat, cax=fig.add_axes([.94, .16, .012, .25]), extend='max',
                     label='M: attention-weighted difference')
        fig.savefig(output / filename, dpi=140, bbox_inches='tight'); plt.close(fig)

    for record, up in results:
        panel(up, f"D -> M | sampling step {record['step']}, t={record['timestep']} | {record['layer']}",
              Path(record['file']).stem + '.png')
    panel(mean, 'D -> M | equal mean over cached sampling steps and layers', 'overview.png')
    np.savez_compressed(output / 'aggregate.npz', D=difference, M=mean)
    for view in range(4):
        plt.imsave(output / f'M_source_{view:03d}.png', mean[view], cmap='inferno', vmin=0, vmax=vmax)
    config = dict(case=opts.case, cache=str(cache), records=manifest['records'],
        D='Mean-channel abs(source view0 RGB - target reference RGB), [0,1]; no threshold',
        A='softmax(Q_target_reference K_source_four_views.T / sqrt(dim)), then mean heads',
        M='sum_query(D_grid * A) / sum_query(A); D_grid uses area resize',
        aggregate='Bilinear resize each M, equal mean of cached layers/steps',
        display=dict(D_range=[0, 1], M_range=[0, vmax], M_upper='99th percentile across per-record M, display clipping only'),
        controls='No geometry, segmentation, selected points, Otsu or generation changes',
        assumption='Source view0 and target reference are aligned; cached reference Q is from target sampling')
    (output / 'config.json').write_text(json.dumps(config, indent=2) + '\n')
    print('Saved:', (output / 'overview.png').resolve())

    from tools.analysis.utils_difference_masks import export_masks
    export_masks(output, difference, mean)

if __name__ == '__main__':
    main()
