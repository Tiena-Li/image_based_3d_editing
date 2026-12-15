"""Compare S1-S4/C1-C2 with matched baseline/original P2P over whole images."""
import argparse
import csv
import importlib
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import torch

PROJECT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(PROJECT))
runner = importlib.import_module('tools.attn_control_related.layer_timestep.p2p_ablation.0_run')
GROUPS = {'self': ['baseline', 'original_self', 'S1', 'S2', 'S3', 'S4'],
          'cross_img': ['baseline', 'original_cross', 'C1', 'C2']}
LABELS = {'baseline': 'No control', 'original_self': 'Original self\n4/8/16, steps 1-10',
          'original_cross': 'Original image-cross\nAll layers, steps 1-21',
          'S1': 'S1: Dec 16/32\nSteps 1-10', 'S2': 'S2: Dec 16/32\nSteps 11-20',
          'S3': 'S3: Dec 16/32\nSteps 18-27', 'S4': 'S4: Dec 16/32\nSteps 1-27',
          'C1': 'C1: Bottleneck only\nSteps 1-21', 'C2': 'C2: Except bottleneck\nSteps 1-21'}


def image(path):
    with Image.open(path) as im:
        rgba = im.convert('RGBA')
        return np.asarray(Image.alpha_composite(Image.new('RGBA', rgba.size, 'white'), rgba).convert('RGB'))


def tile(images):
    return np.concatenate([np.concatenate(images[:2], axis=1), np.concatenate(images[2:], axis=1)], axis=0)


def save_csv(path, rows):
    with path.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_case(case):
    base = PROJECT / 'results/edithero' / case
    root = base / runner.FOLDER
    target = np.stack([image(base / f'1_render_views/target/rgb_{v:03d}.png') for v in range(4)])
    pictures = {'Source': np.stack([image(base / f'1_render_views/source/rgb_{v:03d}.png') for v in range(4)]),
                'Target GT': target}
    errors, means, rows, checks = {}, {}, [], {}
    baseline = torch.load(root / 'baseline/sde_inversion.pt', map_location='cpu')
    for name in runner.EXPERIMENTS:
        folder = root / name
        pictures[name] = np.stack([image(folder / f'edited_{v:03d}.png') for v in range(4)])
        errors[name] = abs(pictures[name].astype(float) - target).mean(-1) / 255
        means[name] = float(errors[name].mean())
        for view in range(4):
            rows.append(dict(case=case, experiment=name, view=view, whole_mae=float(errors[name][view].mean())))
        if name != 'baseline':
            artifact = torch.load(folder / 'sde_inversion.pt', map_location='cpu')
            control = json.loads((folder / 'p2p_control.json').read_text())
            events = control['events']
            checks[name] = dict(
                inversion_equal=all(torch.equal(baseline[k], artifact[k]) for k in baseline),
                reconstruction_equal=all(np.array_equal(image(folder / f'reconstruction_{v:03d}.png'),
                    image(root / f'baseline/reconstruction_{v:03d}.png')) for v in range(4)),
                replacement_calls=len(events), steps=sorted({e['step'] for e in events}),
                layers=sorted({e['layer'] for e in events}), sides=sorted({e['side'] for e in events}),
                value_masked=control['value_masked'])
    save_csv(root / 'whole_metrics.csv', rows)
    (root / 'verification.json').write_text(json.dumps(checks, indent=2) + '\n')
    return dict(case=case, root=root, pictures=pictures, errors=errors, means=means, rows=rows)


def panel(records, group, output, error=False):
    names = GROUPS[group] if error else ['Source', 'Target GT'] + GROUPS[group]
    fig, axes = plt.subplots(len(records), len(names), figsize=(3*len(names), 3.3*len(records)),
                             squeeze=False, layout='constrained')
    for row, record in enumerate(records):
        limit = max(record['errors'][name].max() for name in GROUPS[group])
        for col, name in enumerate(names):
            ax = axes[row, col]
            if error:
                heat = ax.imshow(tile(record['errors'][name]), cmap='inferno', vmin=0, vmax=limit)
            else:
                ax.imshow(tile(record['pictures'][name]))
            if row == 0:
                ax.set_title(LABELS.get(name, name), fontsize=11)
            if name in record['means']:
                ax.set_xlabel(f"Whole MAE: {record['means'][name]:.5f}", fontsize=10)
            if col == 0:
                ax.set_ylabel(record['case'], fontsize=10)
            ax.set_xticks([])
            ax.set_yticks([])
        if error:
            fig.colorbar(heat, ax=axes[row].tolist(), label='RGB MAE vs Target GT', shrink=.8)
    fig.suptitle(f'{group} | {"Whole-image errors" if error else "Edited images"} | views per cell: 0 1 / 2 3\n'
                 '27 steps, seed 42; replacement covers all spatial positions including background', fontsize=13)
    fig.savefig(output, dpi=140)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cases', nargs='+', default=runner.CASES)
    args = parser.parse_args()
    output = PROJECT / 'results/2d_summary/layer_timestep/p2p_ablation'
    output.mkdir(parents=True, exist_ok=True)
    records = [read_case(case) for case in args.cases]
    save_csv(output / 'whole_metrics.csv', [r for record in records for r in record['rows']])
    summary = []
    for record in records:
        for group, names in GROUPS.items():
            original = names[1]
            for name in names:
                summary.append(dict(case=record['case'], group=group, experiment=name,
                    whole_mae=record['means'][name],
                    delta_vs_baseline=record['means'][name]-record['means']['baseline'],
                    delta_vs_original=record['means'][name]-record['means'][original]))
            panel([record], group, record['root'] / f'{group}_images.png')
            panel([record], group, record['root'] / f'{group}_errors.png', error=True)
    save_csv(output / 'whole_summary.csv', summary)
    for group in GROUPS:
        panel(records, group, output / f'{group}_images.png')
        panel(records, group, output / f'{group}_errors.png', error=True)
    fig, axes = plt.subplots(1, 2, figsize=(15, 5), layout='constrained')
    aggregates = {}
    for ax, (group, names) in zip(axes, GROUPS.items()):
        values = np.array([[r['means'][name] for name in names] for r in records])
        for row, record in enumerate(records):
            ax.plot(names, values[row], marker='o', label=record['case'])
        ax.set_title(group)
        ax.set_ylabel('Whole-image MAE vs Target GT (lower is better)')
        ax.tick_params(axis='x', rotation=20)
        ax.grid(alpha=.2)
        ax.legend(fontsize=7)
        aggregates[group] = {name: dict(mean_whole_mae=float(values[:, col].mean()),
            improved_vs_original=sum(r['means'][name] < r['means'][names[1]] for r in records),
            improved_vs_baseline=sum(r['means'][name] < r['means']['baseline'] for r in records))
            for col, name in enumerate(names)}
    fig.savefig(output / 'whole_metrics.png', dpi=150)
    plt.close(fig)
    (output / 'summary.json').write_text(json.dumps(dict(cases=args.cases, aggregates=aggregates,
        spatial_scope='Whole-image replacement and whole-image RGB MAE; no masks',
        interpretation='Single seed, six selected cases; S4 also changes intervention duration'), indent=2) + '\n')
    print(output)


if __name__ == '__main__':
    main()
