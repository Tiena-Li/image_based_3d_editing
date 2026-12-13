"""Compare verified matching SA runs with and without per-step latent blending."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from pathlib import Path
import json
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from tools.attn_analysis.utils import read_rgb as read

def main():
    b = Path('results/edithero/plane_nose_replace')
    r = b / '05_01_attention_all_layers'
    m = b / '03_1_target_pure_sa_gt_mask'
    out = r / 'mask_comparison'
    out.mkdir(exist_ok=True)
    (fig, axes) = plt.subplots(4, 6, figsize=(20, 13), layout='constrained')
    stats = []
    for v in range(4):
        source = read(r / f'reconstruction_{v:03d}.png')
        plain = read(r / f'edited_{v:03d}.png')
        masked = read(m / f'edited_masked_{v:03d}.png')
        im = Image.open(b / f'1_render_views/target/rgb_{v:03d}.png').convert('RGBA')
        bg = Image.new('RGBA', im.size, 'white')
        bg.alpha_composite(im)
        target = np.array(bg.convert('RGB'), dtype=np.float32) / 255
        masks = dict(np.load(b / f'05_00_attention_part_masks/soft_query_masks/view{v}_256x256.npz'))
        edit = masks['common'] + masks['source_only'] + masks['target_only']
        union = np.array(Image.open(b / f'00_union_masks/mask_{v:03d}.png').convert('L')) / 255
        d0 = abs(plain - source).mean(-1)
        d1 = abs(masked - source).mean(-1)
        for (j, (a, title)) in enumerate(zip([target, source, plain, masked, d0, d1], ['Target render', 'Source reconstruction', 'No blending', 'Per-step mask blending', 'No blend: |Edit-Recon|', 'Mask blend: |Edit-Recon|'])):
            ax = axes[v, j]
            if j < 4:
                ax.imshow(a)
            else:
                heat = ax.imshow(a, cmap='inferno', vmin=0, vmax=1)
            ax.contour(union, levels=[0.5], colors=['cyan'], linewidths=0.6)
            ax.set_title(f'View{v} | {title}', fontsize=10)
            ax.axis('off')
        row = {'view': v}
        for (name, img) in [('plain', plain), ('masked', masked)]:
            row[name] = {}
            for (region, w) in masks.items():
                row[name][region] = {'change_vs_reconstruction': float((abs(img - source).mean(-1) * w).sum() / w.sum()), 'error_vs_target': float((abs(img - target).mean(-1) * w).sum() / w.sum())}
        stats.append(row)
    fig.colorbar(heat, ax=axes[:, 4:].ravel().tolist(), shrink=0.6, label='Mean absolute RGB difference (0–1)')
    fig.suptitle('SA inversion | 27 steps | seed42 | Cyan: actual pixel blending-mask boundary\nSource trajectory reused outside mask at every step; decoded pixels need not be identical outside mask')
    fig.savefig(out / 'overview.png', dpi=150)
    plt.close(fig)
    (out / 'metrics.json').write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))

if __name__ == '__main__':
    main()
