"""Display existing predicted-clean snapshots and drift relative to final Source reconstruction."""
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

def main():
    b = Path('results/edithero/plane_nose_replace')
    r = b / '04_1_target_pure_sa_gt_mask_every_step'
    out = b / '05_01_attention_all_layers/timestep_drift'
    out.mkdir(exist_ok=True)
    steps = [1, 9, 14, 27]
    metrics = []
    for (branch, final) in [('pure', 'edited'), ('masked', 'edited_masked')]:
        (fig, axes) = plt.subplots(4, 7, figsize=(21, 12), layout='constrained')
        (ef, ea) = plt.subplots(4, 5, figsize=(16, 12), layout='constrained')
        for v in range(4):
            src = np.array(Image.open(r / f'reconstruction_{v:03d}.png').convert('RGB'))
            ref = Image.open(b / f'1_render_views/target/rgb_{v:03d}.png').convert('RGBA')
            bg = Image.new('RGBA', ref.size, 'white')
            bg.alpha_composite(ref)
            ims = [src, np.array(bg.convert('RGB'))]
            labels = ['Source reconstruction', 'Target render']
            ts = []
            for step in steps:
                p = next((r / f'clean_steps/{branch}').glob(f'step_{step:02d}_t*.png'))
                im = Image.open(p)
                assert im.size == (1024, 256)
                ims.append(np.array(im.crop((v * 256, 0, (v + 1) * 256, 256))))
                t = int(p.stem.split('_t')[1])
                ts.append(t)
                labels.append(f'Predicted x0 | step{step}, t={t}')
            ims.append(np.array(Image.open(r / f'{final}_{v:03d}.png').convert('RGB')))
            labels.append('Final decoded output')
            mask = np.array(Image.open(b / f'00_union_masks/mask_{v:03d}.png').convert('L')) / 255
            regions = dict(np.load(b / f'05_00_attention_part_masks/soft_query_masks/view{v}_256x256.npz'))
            for (j, (im, label)) in enumerate(zip(ims, labels)):
                ax = axes[v, j]
                ax.imshow(im)
                ax.contour(mask, levels=[0.5], colors=['cyan'], linewidths=0.5)
                ax.set_title(f'View{v}: {label}', fontsize=8)
                ax.axis('off')
            for (j, im) in enumerate(ims[2:]):
                d = abs(im.astype(float) - src.astype(float)).mean(-1) / 255
                ax = ea[v, j]
                heat = ax.imshow(d, vmin=0, vmax=1, cmap='inferno')
                ax.contour(mask, levels=[0.5], colors=['cyan'], linewidths=0.5)
                ax.set_title(f'View{v}: {labels[j + 2]}', fontsize=8)
                ax.axis('off')
                metrics.append(dict(branch=branch, view=v, step=steps[j] if j < 4 else 'final', timestep=ts[j] if j < 4 else None, mae_vs_final_source_reconstruction={g: float((w * d).sum() / w.sum()) for (g, w) in regions.items()}))
        note = 'Predicted x0 saved BEFORE current scheduler update/blend; masked snapshots reflect previous blends. Final output is separate.'
        fig.suptitle(f'{branch}: SA 27 steps, seed42 | Cyan: blending-mask boundary\n' + note, fontsize=11)
        fig.savefig(out / f'{branch}_snapshots.png', dpi=140)
        plt.close(fig)
        ef.colorbar(heat, ax=ea.ravel().tolist(), label='RGB MAE vs final Source reconstruction (0–1)', shrink=0.6)
        ef.suptitle(f'{branch}: predicted-clean differences | Shared scale\nEarly differences include prediction/reconstruction error; not attention attribution.', fontsize=11)
        ef.savefig(out / f'{branch}_differences.png', dpi=140)
        plt.close(ef)
    (out / 'metrics.json').write_text(json.dumps(metrics, indent=2))
    print(out)

if __name__ == '__main__':
    main()
