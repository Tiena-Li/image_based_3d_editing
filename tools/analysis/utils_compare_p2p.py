"""Compare saved P2P ablations; no inference."""
import argparse
import base64
import json
from pathlib import Path
import numpy as np
from PIL import Image
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', default='plane_nose_replace')
    args = parser.parse_args()
    base = Path('results/edithero') / args.case
    root = base / '05_03_p2p_ablation'
    modes = ['baseline', 'self', 'cross', 'both']
    def image(path):
        with Image.open(path) as im:
            rgba = im.convert('RGBA')
            return Image.alpha_composite(Image.new('RGBA', rgba.size, 'white'), rgba).convert('RGB')
    def array(path):
        return np.array(image(path)).astype(np.float32) / 255
    baseline = root / 'baseline'
    inv = torch.load(baseline / 'sde_inversion.pt', map_location='cpu')
    checks = {}
    for mode in modes[1:]:
        folder = root / mode
        artifact = torch.load(folder / 'sde_inversion.pt', map_location='cpu')
        checks[mode] = dict(inversion_equal=all(torch.equal(inv[k],artifact[k]) for k in inv),
            reconstruction_equal=all(np.array_equal(np.array(image(folder/f'reconstruction_{v:03d}.png')),
                np.array(image(baseline/f'reconstruction_{v:03d}.png'))) for v in range(4)))
        assert all(checks[mode].values()), checks[mode]
        control = json.loads((folder/'p2p_control.json').read_text())
        events = control['events']
        expected = {'self':110, 'cross':336, 'both':446}[mode]
        assert len(events) == expected, (mode,len(events),expected)
        checks[mode]['replacement_calls'] = len(events)
        checks[mode]['self_sides'] = sorted({e['side'] for e in events if e['kind']=='self'})
    old = base/'05_01_attention_all_layers'
    if not (old/'edited_000.png').exists():
        old = base/'02_1_target_pure_ddim_vs_sa/sa'
    if all((old/f'edited_{view:03d}.png').exists() for view in range(4)):
        checks['historical_baseline'] = dict(edited_max_pixel_difference=max(
            int(np.abs(np.array(image(baseline/f'edited_{v:03d}.png')).astype(int)-
                       np.array(image(old/f'edited_{v:03d}.png')).astype(int)).max()) for v in range(4)))
    else:
        checks['historical_baseline'] = dict(available=False)
    has_part_masks = all((base/f'05_00_attention_part_masks/soft_query_masks/view{v}_256x256.npz').exists() for v in range(4))
    metrics = []
    for mode in modes:
        for view in range(4):
            edited = array(root/mode/f'edited_{view:03d}.png')
            recon = array(baseline/f'reconstruction_{view:03d}.png')
            gt = array(base/f'1_render_views/target/rgb_{view:03d}.png')
            source_alpha = np.array(Image.open(base/f'1_render_views/source/rgb_{view:03d}.png').convert('RGBA').getchannel('A'),dtype=np.float32)/255
            target_alpha = np.array(Image.open(base/f'1_render_views/target/rgb_{view:03d}.png').convert('RGBA').getchannel('A'),dtype=np.float32)/255
            masks = {}
            if has_part_masks:
                masks = dict(np.load(base/f'05_00_attention_part_masks/soft_query_masks/view{view}_256x256.npz'))
                masks['edit_union'] = masks['common'] + masks['source_only'] + masks['target_only']
            masks['full_image'] = np.ones((256,256),dtype=np.float32)
            masks['foreground'] = np.maximum(source_alpha,target_alpha)
            for name,mask in masks.items():
                metrics.append(dict(mode=mode, view=view, region=name,
                    change_vs_reconstruction=float((abs(edited-recon).mean(-1)*mask).sum()/mask.sum()) if mask.sum() else None,
                    error_vs_target=float((abs(edited-gt).mean(-1)*mask).sum()/mask.sum()) if mask.sum() else None))
    labels = [
        'Pure SA\nNo attention replacement',
        'SA + Self-attn replacement\n4x4 / 8x8 / 16x16\nSteps 1-10',
        'SA + Image cross-attn\nreplacement\nAll layers, steps 1-21',
        'SA + Self-attn +\nImage cross-attn replacement\nSelf: 1-10; cross: 1-21',
    ]
    maps = np.empty((4, 4, 256, 256), dtype=np.float32)
    fig, axes = plt.subplots(5, 4, figsize=(16, 17))
    fig.subplots_adjust(left=.25, right=.9, top=.94, bottom=.055, hspace=.22, wspace=.06)
    axes[0, 0].text(-.09, .5, 'Target GT', ha='right', va='center', fontsize=13,
                    transform=axes[0, 0].transAxes)
    for view in range(4):
        axes[0, view].imshow(image(base/f'1_render_views/target/rgb_{view:03d}.png'))
        axes[0, view].set_title(f'View {view}', fontsize=14, pad=12)
    for row, (mode, label) in enumerate(zip(modes, labels), start=1):
        axes[row, 0].text(-.09, .5, label, ha='right', va='center', fontsize=12,
                          transform=axes[row, 0].transAxes)
        for view in range(4):
            edited = array(root/mode/f'edited_{view:03d}.png')
            target = array(base/f'1_render_views/target/rgb_{view:03d}.png')
            diff = abs(edited-target).mean(-1)
            maps[row-1, view] = diff
            heat = axes[row, view].imshow(diff, cmap='inferno', vmin=0, vmax=1,
                                          interpolation='nearest')
            selected = {m['region']: m['error_vs_target'] for m in metrics
                        if m['mode'] == mode and m['view'] == view}
            caption = (f'Edit MAE: {selected["edit_union"]:.4f} | Other MAE: {selected["unrelated"]:.4f}' if has_part_masks else f'Full MAE: {selected["full_image"]:.4f} | FG MAE: {selected["foreground"]:.4f}')
            axes[row, view].text(.5, -.035, caption,
                ha='center', va='top', fontsize=9, transform=axes[row, view].transAxes)
    for ax in axes.ravel():
        ax.axis('off')
    colorbar_ax = fig.add_axes([.925, .16, .018, .58])
    fig.colorbar(heat, cax=colorbar_ax, label='RGB MAE vs Target GT (0-1)')
    fig.suptitle(f'{args.case}: error relative to Target GT', fontsize=18, y=.985)
    region_note = 'Edit: source/target part union | Other: non-edited object foreground' if has_part_masks else 'Full: whole image | FG: source/target foreground union; part masks unavailable'
    fig.text(.575, .025, region_note + '\n'
             'Lower MAE is better. All outputs use SA; text attention unchanged; no mask blending.',
             ha='center', fontsize=11)
    filename = 'differences_vs_target.png'
    fig.savefig(root/filename, dpi=150)
    plt.close(fig)
    assert np.isfinite(maps).all() and maps.min() >= 0 and maps.max() <= 1
    np.savez_compressed(root/'difference_maps.npz', modes=modes, target=maps)
    raw = dict(checks=checks, metrics=metrics, has_part_masks=has_part_masks)
    (root/'metrics.json').write_text(json.dumps(raw, indent=2)+'\n')
    encoded = base64.b64encode((root/filename).read_bytes()).decode()
    html = '''<!doctype html><html><meta charset="utf-8"><title>P2P target errors</title>
<style>body{font:16px system-ui;max-width:1400px;margin:24px auto}img{max-width:100%}</style>
<h1>P2P ablation: error relative to Target GT</h1>
<p>CASE_NAME, seed 42, 27 SA steps. Source-A / target-V replacement. Self uses 4x4, 8x8 and 16x16 layers for steps 1-10; image cross uses all layers for steps 1-21. Text attention unchanged. No mask blending. Only target view 0 conditions editing; views 1-3 are held-out comparisons. Single case and seed.</p>
''' + f'<img src="data:image/png;base64,{encoded}">' + '''
<p>Heatmaps share a fixed 0-1 RGB MAE scale. Edit MAE is evaluated on the source/target part union; Other MAE on non-edited object foreground, excluding background. These pixel errors do not measure 3D geometry or perceptual quality.</p>
<h2>Validation</h2><pre>''' + json.dumps(checks, indent=2) + '</pre><script type="application/json" id="raw-data">' + json.dumps(raw) + '</script></html>'
    summary = '<h2>Four-view mean RGB MAE</h2><table><tr><th>Mode</th><th>Edit vs target</th><th>Other object vs target</th><th>Other object vs source reconstruction</th></tr>'
    summary_keys = [('error_vs_target', 'edit_union'), ('error_vs_target', 'unrelated'), ('change_vs_reconstruction', 'unrelated')] if has_part_masks else [('error_vs_target', 'full_image'), ('error_vs_target', 'foreground'), ('change_vs_reconstruction', 'foreground')]
    if not has_part_masks:
        summary = summary.replace('Edit vs target', 'Full image vs target').replace('Other object vs target', 'Foreground vs target').replace('Other object vs source reconstruction', 'Foreground vs source reconstruction')
    for mode in modes:
        selected = [m for m in metrics if m['mode'] == mode]
        means = [np.mean([m[key] for m in selected if m['region'] == region])
                 for key, region in summary_keys]
        summary += '<tr><td>' + labels[modes.index(mode)].replace('\n', ' / ') + '</td>' + ''.join(f'<td>{value:.5f}</td>' for value in means) + '</tr>'
    summary += '</table>'
    html = html.replace('<h2>Validation</h2>', summary + '<h2>Validation</h2>')
    if not has_part_masks:
        html = html.replace('Edit MAE is evaluated on the source/target part union; Other MAE on non-edited object foreground, excluding background.', 'No aligned part masks are available for this case. Full MAE uses the whole image; FG MAE uses the source/target foreground union. Neither is an edit-region score.')
    html = html.replace('CASE_NAME', args.case)
    (root/'report.html').write_text(html)
    print(json.dumps(checks, indent=2))
    print(root/filename)


if __name__ == '__main__':
    main()
