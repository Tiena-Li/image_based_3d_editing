"""Compare saved P2P ablations."""
import argparse
import json
from pathlib import Path
import numpy as np
from PIL import Image
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', default='plane_nose_replace')
    parser.add_argument('--root', type=Path, help='Ablation output directory')
    args = parser.parse_args()
    base = Path('results/edithero') / args.case
    root = args.root or base / '05_03_p2p_ablation'
    config = json.loads((root / 'config.json').read_text())
    modes = config['modes']
    if 'baseline' not in modes:
        raise ValueError('Comparison requires baseline in modes')
    modes = ['baseline'] + [m for m in modes if m != 'baseline']
    artifact_name = 'sde_inversion.pt'

    def image(path):
        with Image.open(path) as im:
            rgba = im.convert('RGBA')
            return Image.alpha_composite(Image.new('RGBA', rgba.size, 'white'), rgba).convert('RGB')

    def array(path):
        return np.array(image(path)).astype(np.float32) / 255
    baseline = root / 'baseline'
    inv = torch.load(baseline / artifact_name, map_location='cpu')
    checks = {}
    for mode in modes[1:]:
        folder = root / mode
        artifact = torch.load(folder / artifact_name, map_location='cpu')
        checks[mode] = dict(inversion_equal=all((torch.equal(inv[k], artifact[k]) for k in inv)) if isinstance(inv, dict) else torch.equal(inv, artifact), reconstruction_equal=all((np.array_equal(np.array(image(folder / f'reconstruction_{v:03d}.png')), np.array(image(baseline / f'reconstruction_{v:03d}.png'))) for v in range(4))))
        assert all(checks[mode].values()), checks[mode]
        control = json.loads((folder / 'p2p_control.json').read_text())
        events = control['events']
        assert all((1 <= e['step'] <= control['replacement_steps'][e['kind']] for e in events))
        assert len({(e['step'], e['timestep'], e['layer'], e['kind']) for e in events}) == len(events)
        checks[mode]['replacement_calls'] = len(events)
        checks[mode]['self_sides'] = sorted({e['side'] for e in events if e['kind'] == 'self'})
    old = base / '05_01_attention_all_layers'
    if not (old / 'edited_000.png').exists():
        old = base / '02_1_target_pure_ddim_vs_sa/sa'
    if all(((old / f'edited_{view:03d}.png').exists() for view in range(4))):
        checks['historical_baseline'] = dict(edited_max_pixel_difference=max((int(np.abs(np.array(image(baseline / f'edited_{v:03d}.png')).astype(int) - np.array(image(old / f'edited_{v:03d}.png')).astype(int)).max()) for v in range(4))))
    else:
        checks['historical_baseline'] = dict(available=False)
    has_part_masks = all(((base / f'05_00_attention_part_masks/soft_query_masks/view{v}_256x256.npz').exists() for v in range(4)))
    metrics = []
    for mode in modes:
        for view in range(4):
            edited = array(root / mode / f'edited_{view:03d}.png')
            recon = array(baseline / f'reconstruction_{view:03d}.png')
            gt = array(base / f'1_render_views/target/rgb_{view:03d}.png')
            source_alpha = np.array(Image.open(base / f'1_render_views/source/rgb_{view:03d}.png').convert('RGBA').getchannel('A'), dtype=np.float32) / 255
            target_alpha = np.array(Image.open(base / f'1_render_views/target/rgb_{view:03d}.png').convert('RGBA').getchannel('A'), dtype=np.float32) / 255
            masks = {}
            if has_part_masks:
                masks = dict(np.load(base / f'05_00_attention_part_masks/soft_query_masks/view{view}_256x256.npz'))
                masks['edit_union'] = masks['common'] + masks['source_only'] + masks['target_only']
            masks['full_image'] = np.ones((256, 256), dtype=np.float32)
            masks['foreground'] = np.maximum(source_alpha, target_alpha)
            for (name, mask) in masks.items():
                metrics.append(dict(mode=mode, view=view, region=name, change_vs_reconstruction=float((abs(edited - recon).mean(-1) * mask).sum() / mask.sum()) if mask.sum() else None, error_vs_target=float((abs(edited - gt).mean(-1) * mask).sum() / mask.sum()) if mask.sum() else None))
    labels = [f"{config.get('backend', 'sa').upper()} / {mode}" for mode in modes]
    maps = np.empty((len(modes), 4, 256, 256), dtype=np.float32)
    (fig, axes) = plt.subplots(len(modes) + 1, 4, figsize=(16, 3.4 * (len(modes) + 1)))
    fig.subplots_adjust(left=0.25, right=0.9, top=0.94, bottom=0.055, hspace=0.22, wspace=0.06)
    axes[0, 0].text(-0.09, 0.5, 'Target GT', ha='right', va='center', fontsize=13, transform=axes[0, 0].transAxes)
    for view in range(4):
        axes[0, view].imshow(image(base / f'1_render_views/target/rgb_{view:03d}.png'))
        axes[0, view].set_title(f'View {view}', fontsize=14, pad=12)
    for (row, (mode, label)) in enumerate(zip(modes, labels), start=1):
        axes[row, 0].text(-0.09, 0.5, label, ha='right', va='center', fontsize=12, transform=axes[row, 0].transAxes)
        for view in range(4):
            edited = array(root / mode / f'edited_{view:03d}.png')
            target = array(base / f'1_render_views/target/rgb_{view:03d}.png')
            diff = abs(edited - target).mean(-1)
            maps[row - 1, view] = diff
            heat = axes[row, view].imshow(diff, cmap='inferno', vmin=0, vmax=1, interpolation='nearest')
            selected = {m['region']: m['error_vs_target'] for m in metrics if m['mode'] == mode and m['view'] == view}
            caption = f"Edit MAE: {selected['edit_union']:.4f} | Other MAE: {selected['unrelated']:.4f}" if has_part_masks else f"Full MAE: {selected['full_image']:.4f} | FG MAE: {selected['foreground']:.4f}"
            axes[row, view].text(0.5, -0.035, caption, ha='center', va='top', fontsize=9, transform=axes[row, view].transAxes)
    for ax in axes.ravel():
        ax.axis('off')
    colorbar_ax = fig.add_axes([0.925, 0.16, 0.018, 0.58])
    fig.colorbar(heat, cax=colorbar_ax, label='RGB MAE vs Target GT (0-1)')
    fig.suptitle(f'{args.case}: error relative to Target GT', fontsize=18, y=0.985)
    region_note = 'Edit: source/target part union | Other: non-edited object foreground' if has_part_masks else 'Full: whole image | FG: source/target foreground union; part masks unavailable'
    fig.text(0.575, 0.025, region_note + '\nLower MAE is better. Text attention unchanged; gt_masked selects source/target V at GT key positions.', ha='center', fontsize=11)
    filename = 'differences_vs_target.png'
    fig.savefig(root / filename, dpi=150)
    plt.close(fig)
    assert np.isfinite(maps).all() and maps.min() >= 0 and (maps.max() <= 1)
    np.savez_compressed(root / 'difference_maps.npz', modes=modes, target=maps)
    raw = dict(checks=checks, metrics=metrics, has_part_masks=has_part_masks)
    (root / 'metrics.json').write_text(json.dumps(raw, indent=2) + '\n')
    print(json.dumps(checks, indent=2))
    print(root / 'metrics.json')
    print(root / filename)

if __name__ == '__main__':
    main()
