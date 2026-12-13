"""Visualize target-reference Q querying source reconstruction K during SA sampling."""
import argparse
import json
from pathlib import Path
import sys
import shutil

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import numpy as np
from PIL import Image

from tools.attn_control_related.reference_query.utils import (
    ReferenceQueryProbe, query_differences, artifact_path,
)

DEFAULT_LAYERS = ['input_blocks.1.1.transformer_blocks.0',
                  'input_blocks.4.1.transformer_blocks.0',
                  'input_blocks.7.1.transformer_blocks.0']


def plot(output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import torch
    import torch.nn.functional as F
    import cv2

    manifest = json.loads((output / 'manifest.json').read_text())
    def load_input(name):
        with Image.open(artifact_path(output, 'inputs/' + name)) as image:
            rgba = image.convert('RGBA')
            return np.asarray(Image.alpha_composite(Image.new('RGBA', rgba.size, 'white'), rgba).convert('RGB').resize((256, 256), Image.Resampling.LANCZOS))
    images = [load_input(name) for name in
              ['reference.png', *[f'source_{v}.png' for v in range(4)]]]
    folder = output / 'queries'
    records = []
    for record in manifest['records']:
        with np.load(output / 'features' / record['file']) as z:
            ref, views = query_differences(z['source_reference_q'], z['target_reference_q'], z['source_k'])
        records.append((record, ref, views))
    if folder.exists():
        shutil.rmtree(folder)
    folder.mkdir()
    all_maps = []
    for record, ref, views in records:
        maps = np.concatenate([ref[None], views])
        up = F.interpolate(torch.from_numpy(maps[:, None]), size=(256, 256),
                           mode='bilinear', align_corners=False)[:, 0].numpy()
        all_maps.append(up)
    # One shared display range per case; raw JSD is always retained in [0,1].
    vmax = max(float(np.percentile(np.stack(all_maps), 99)), 1e-8)
    for (record, ref, views), up in zip(records, all_maps):
        stem = Path(record['file']).stem
        np.savez_compressed(folder / f'{stem}.npz', reference_jsd=ref, projected_jsd=views)
        for overlay in [True, False]:
            fig, axes = plt.subplots(1, 5, figsize=(15, 3.6))
            for i, ax in enumerate(axes):
                if overlay:
                    ax.imshow(images[i])
                heat = ax.imshow(up[i], cmap='inferno', vmin=0, vmax=vmax,
                                 alpha=.65 if overlay else 1)
                ax.set_title('Reference query change' if i == 0 else f'Projected to source view {i-1}', fontsize=10)
                ax.axis('off')
            fig.suptitle(f"No masks, no selected points | step {record['step']}, t={record['timestep']}\n{record['layer']} | query grid {record['side']}x{record['side']}", fontsize=11)
            fig.subplots_adjust(left=.01, right=.93, top=.78, bottom=.05, wspace=.03)
            fig.colorbar(heat, cax=fig.add_axes([.95,.15,.01,.55]), label='JSD / log(2)', extend='max')
            fig.savefig(folder / f'{stem}_{"overlay" if overlay else "heatmap"}.png', dpi=120, bbox_inches='tight')
            plt.close(fig)
    # Equal-weight mean of selected layers/steps, no segmentation or alpha inputs.
    mean = np.mean(all_maps, axis=0)
    candidate = []
    thresholds = []
    for i, values in enumerate(mean):
        scaled = np.clip(values / vmax, 0, 1)
        # Otsu operates on the full image; no foreground or GT filtering.
        level, binary = cv2.threshold(np.round(scaled * 255).astype('uint8'),
                                      0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        candidate.append(binary); thresholds.append(float(level / 255 * vmax))
        Image.fromarray(binary).save(folder / f'candidate_{"reference" if i == 0 else "source_"+str(i-1)}.png')
    fig, axes = plt.subplots(3, 5, figsize=(15, 9))
    for i in range(5):
        axes[0,i].imshow(images[i]);axes[0,i].set_title('Target reference' if i==0 else f'Source view {i-1}')
        axes[1,i].imshow(images[i]);heat=axes[1,i].imshow(mean[i],cmap='inferno',vmin=0,vmax=vmax,alpha=.65)
        axes[2,i].imshow(candidate[i],cmap='gray',vmin=0,vmax=255)
        for row in range(3):axes[row,i].axis('off')
    fig.suptitle('Mask-free query-distribution differences | mean over selected steps/layers\nTop: inputs | middle: continuous difference | bottom: automatic Otsu candidates (unvalidated)',fontsize=12)
    fig.subplots_adjust(left=.01,right=.93,top=.91,bottom=.03,wspace=.03,hspace=.12)
    fig.colorbar(heat,cax=fig.add_axes([.95,.35,.01,.3]),label='JSD / log(2)',extend='max')
    fig.savefig(output / 'overview.png',dpi=140,bbox_inches='tight');plt.close(fig)
    np.savez_compressed(folder / 'aggregate.npz', mean=mean, candidates=np.stack(candidate), thresholds=thresholds)
    manifest['analysis'] = dict(method='Per-head JSD of source/target reference queries against identical source K, then head mean',
        projection='Mean source/target attention weighted divergence, normalized by incoming attention mass',
        inputs='Only source-reference Q, target-reference Q, source K; no masks, alpha or selected points',
        assumption='Reference images share the same viewpoint and pixel framing',
        caveat='Source and target sampling contexts differ; responses include generation drift, not just intended edits',
        display_vmax=vmax, aggregation='Equal weight of selected steps and layers',
        candidates='Full-image Otsu threshold on aggregate maps; heuristic, not validated segmentation')
    (output / 'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print('Saved images:',folder.resolve())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', default='plane_nose_replace')
    parser.add_argument('--steps', type=int, default=27)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--record-steps', nargs='+', type=int, default=[5, 14, 23])
    parser.add_argument('--layers', nargs='+', default=DEFAULT_LAYERS)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--plot-only', action='store_true', help='Reuse saved spatial Q/K; no model or GPU required')
    parser.add_argument('--baseline', type=Path, help='Optional matched pure-SA output for exact sampling validation')
    parser.add_argument('--verify', action='store_true', help='Run a plain-SA baseline with the same loaded model first')
    opts = parser.parse_args()
    output = opts.out or Path('results/edithero') / opts.case / '05_04_reference_query'
    if opts.plot_only:
        plot(output)
        return
    if not 2 <= opts.steps <= 1000 or not opts.record_steps or any(not 1 <= s <= opts.steps for s in opts.record_steps):
        parser.error('Require 2..1000 steps and record steps within the sampling range')
    if len(set(opts.record_steps)) != len(opts.record_steps) or len(set(opts.layers)) != len(opts.layers):
        parser.error('Record steps and layers must be unique')
    if (output / 'manifest.json').exists() or (output / 'features').exists():
        parser.error('Output already has observations; use --plot-only or choose a new --out')

    import torch
    from edit_2d.imagedream_views import ImageDreamViews
    from edit_2d.sa_inversion import edit_rendered_views

    base = Path('results/edithero') / opts.case
    args = argparse.Namespace(dataset='edithero', case=opts.case,
        source_views=base / '1_render_views/source', new_image=base / '1_render_views/target/rgb_000.png',
        source_prompt='', inversion_steps=opts.steps, seed=opts.seed, out=output,
        imagedream_root=None, imagedream_checkpoint=None, attention_config=None,
        mask_start_step=1, w_gt_mask=None, mask_first_step_only=False, save_clean_steps=False)
    with torch.inference_mode():
        views = ImageDreamViews(args)
        if opts.verify:
            opts.baseline = output / 'baseline'
            args.out = views.out = opts.baseline
            edit_rendered_views(views, args)
            args.out = views.out = output
        if not opts.verify and not opts.baseline:
            # This observer only needs Q/K, not another full editing export.
            views.save = lambda *args, **kwargs: None
        probe = ReferenceQueryProbe(views.model, output / 'features', opts.record_steps, opts.layers)
        views.p2p = probe
        try:
            edit_rendered_views(views, args)
            records = probe.finish()
        finally:
            probe.detach(views.model)
            views.p2p = None
    import os
    input_refs = {'inputs/reference.png': os.path.relpath(args.new_image, output)}
    input_refs.update({f'inputs/source_{i}.png': os.path.relpath(args.source_views / f'rgb_{i:03d}.png', output) for i in range(4)})
    validation = dict(observation_only=True, matched_sampling_records=len(records))
    if opts.baseline:
        for prefix in ['source', 'reconstruction', 'edited']:
            equal = all(np.array_equal(np.asarray(Image.open(output / f'{prefix}_{i:03d}.png')),
                                       np.asarray(Image.open(opts.baseline / f'{prefix}_{i:03d}.png'))) for i in range(4))
            validation[prefix + '_pixels_equal'] = equal
        old = torch.load(opts.baseline / 'sde_inversion.pt', map_location='cpu', weights_only=True)
        new = torch.load(output / 'sde_inversion.pt', map_location='cpu', weights_only=True)
        validation['inversion_equal'] = old.keys() == new.keys() and all(torch.equal(old[k], new[k]) for k in old)
        if not all(validation.values()):
            raise RuntimeError(f'Observer changed sampling or baseline settings differ: {validation}')
        if opts.verify:
            shutil.rmtree(opts.baseline)
    manifest = dict(artifact_references=input_refs, case=opts.case, steps=opts.steps, seed=opts.seed,
                    operation='Compare softmax(Q_source_reference K_source.T) and softmax(Q_target_reference K_source.T)',
                    phase='sampling: source reconstruction and target editing at matching step/t/layer',
                    query_frame=4, key_frames=[0, 1, 2, 3], records=records, validation=validation,
                    baseline=('Same-model verification passed; duplicate baseline artifacts removed' if opts.verify
                              else str(opts.baseline) if opts.baseline else None),
                    torch_version=torch.__version__, gpu=torch.cuda.get_device_name(), artifact_policy='Q/K and analysis only; shared inputs referenced')
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps(validation, indent=2))
    if opts.baseline:
        # Verification exports are temporary; observations only retain Q/K.
        for prefix in ('source', 'reconstruction', 'edited'):
            for index in range(4):
                (output / f'{prefix}_{index:03d}.png').unlink()
        for name in ('sde_inversion.pt', 'target_reference.png', 'comparison.png'):
            (output / name).unlink(missing_ok=True)
    plot(output)


if __name__ == '__main__':
    main()
