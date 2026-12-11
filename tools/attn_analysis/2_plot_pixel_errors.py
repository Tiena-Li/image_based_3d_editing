"""Four-view pixel changes and render-reference errors; existing outputs only."""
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
    base = Path('results/edithero/plane_nose_replace')
    run = base / '05_01_attention_all_layers'
    out = run / 'pixel_errors'
    out.mkdir(exist_ok=True)
    (fig, axes) = plt.subplots(4, 7, figsize=(23, 13), layout='constrained')
    records = []
    raw = {}
    titles = ['Source render', 'Target render', 'Source reconstruction', 'Target edited', 'Change |Edited-Recon|', 'Source error |Recon-Source|', 'Target error |Edited-Target|']
    for v in range(4):
        s = read(run / f'source_{v:03d}.png')
        t = read(base / f'1_render_views/target/rgb_{v:03d}.png')
        r = read(run / f'reconstruction_{v:03d}.png')
        e = read(run / f'edited_{v:03d}.png')
        p = base / f'1_render_views/target/rgb_{v:03d}.png'
        im = Image.open(p).convert('RGBA')
        bg = Image.new('RGBA', im.size, 'white')
        bg.alpha_composite(im)
        t = np.asarray(bg.convert('RGB'), dtype=np.float32) / 255
        masks = dict(np.load(base / f'05_00_attention_part_masks/soft_query_masks/view{v}_256x256.npz'))
        edit = masks['common'] + masks['source_only'] + masks['target_only']
        diffs = [abs(e - r).mean(-1), abs(r - s).mean(-1), abs(e - t).mean(-1)]
        for (j, a) in enumerate([s, t, r, e] + diffs):
            ax = axes[v, j]
            if j < 4:
                ax.imshow(a)
            else:
                heat = ax.imshow(a, cmap='inferno', vmin=0, vmax=1)
            if edit.min() < 0.5 < edit.max():
                ax.contour(edit, levels=[0.5], colors=['cyan'], linewidths=0.6)
            ax.set_title(f'View {v} | {titles[j]}', fontsize=10)
            ax.axis('off')
        metrics = {name: {g: float((d * m).sum() / m.sum()) if m.sum() > 0 else None for (g, m) in masks.items()} for (name, d) in zip(['edit_change', 'source_reconstruction_error', 'target_render_error'], diffs)}
        records.append({'view': v, 'mae_0_1': metrics})
        raw[f'view{v}_change'] = diffs[0]
        raw[f'view{v}_source_error'] = diffs[1]
        raw[f'view{v}_target_error'] = diffs[2]
    fig.colorbar(heat, ax=axes[:, 4:].ravel().tolist(), label='Mean absolute RGB difference (0–1)', shrink=0.6)
    fig.suptitle('Pixel differences | Shared absolute scale | Cyan: edit-region union boundary\nRender-reference errors include reconstruction/generation differences; not attention attribution.')
    fig.savefig(out / 'overview.png', dpi=150)
    plt.close(fig)
    np.savez_compressed(out / 'error_maps.npz', **raw)
    (out / 'metrics.json').write_text(json.dumps(records, indent=2))
    print(json.dumps(records, indent=2))

if __name__ == '__main__':
    main()
