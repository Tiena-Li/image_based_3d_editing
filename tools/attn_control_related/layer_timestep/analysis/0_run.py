"""Compare A or AV layer/time changes; every case uses its own color scale."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

BASE = Path(__file__).resolve().parents[4] / 'results/edithero'
CASES = ['plane_nose_replace', 'archer_shield_replace', 'car_leaf_replace',
         'figure_head_replace', 'lantern_shade_replace', 'robot_ring_replace']
SCOPES = {
    'whole': ['common', 'source_only', 'target_only', 'unrelated', 'background'],
    'foreground': ['common', 'source_only', 'target_only', 'unrelated'],
    'edit_union': ['common', 'source_only', 'target_only'],
    'unrelated': ['unrelated'],
}
KINDS = {'self': 'attn1_attn1', 'cross_img': 'attn2_attn2_img'}
METRICS = {'a': 'Mean head-wise TV', 'av': 'AV relative L2'}


def write_csv(path, rows):
    with path.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def analyze(base, case, feature):
    out = base / case / '05_08_layer_timestep/analysis' / f'whole_{feature}'
    root = base / case / '05_01_attention_all_layers' if feature == 'a' else out
    config = json.loads((root / 'attention/config.json').read_text())['config']
    layers, steps = config['layers'], config['steps']
    scores = np.empty((2, len(SCOPES), len(layers), len(steps)))
    labels, timesteps = [], {}
    for li, layer in enumerate(layers):
        for si, step in enumerate(steps):
            for ki, suffix in enumerate(KINDS.values()):
                pair = []
                for branch, phase in [('source', 'reconstruction'), ('target', 'edit')]:
                    folder = root / 'attention/sampling' / branch / phase
                    path = next(folder.glob(f'step_{step:02d}_*/model.diffusion_model.{layer}.{suffix}.npz'))
                    cache = path if feature == 'a' else path.with_name(path.stem + '_features.npz')
                    with np.load(cache) as data:
                        pair.append(data['weights'] if feature == 'a' else data['av'].astype(float))
                        if feature == 'av':
                            regions = data['regions'].reshape(len(SCOPES['whole']), -1)
                meta = json.loads(path.with_suffix('.json').read_text())
                groups = list(meta['groups'])
                timesteps[step] = meta['timestep']
                for qi, selected in enumerate(SCOPES.values()):
                    indices = [groups.index(group) for group in selected]
                    masses = np.array([meta['total_query_weights'][group] for group in selected])
                    if feature == 'a':
                        # Pool queries by region mass; compute TV per head, then mean heads.
                        source, target = [np.nansum(a[indices] * masses[:, None, None], axis=0)
                                          / masses.sum() for a in pair]
                        value = (abs(target - source).sum(-1) / 2).mean()
                    else:
                        # Compare each query's output before averaging; concatenate heads.
                        source, target = pair
                        weights = regions[indices].sum(0)
                        numerator = (np.square(target - source).sum(-1) * weights).sum()
                        denominator = (np.square(source).sum(-1) * weights).sum()
                        value = np.sqrt(numerator / max(denominator, 1e-12))
                    scores[ki, qi, li, si] = value
        stage = 'Enc' if layer.startswith('input') else 'Dec' if layer.startswith('output') else 'Bottleneck'
        labels.append(f'{li+1:02d} {stage} {meta["side"]}x{meta["side"]}')

    out.mkdir(parents=True, exist_ok=True)
    metric = 'tv' if feature == 'a' else 'relative_l2'
    layer_rows, step_rows, cell_rows = [], [], []
    for ki, kind in enumerate(KINDS):
        fig, axes = plt.subplots(1, len(SCOPES), figsize=(22, 6), layout='constrained')
        for qi, scope in enumerate(SCOPES):
            z = scores[ki, qi]
            ax = axes[qi]
            im = ax.imshow(z, aspect='auto', vmin=0, vmax=scores[ki].max(), cmap='magma')
            ax.set_title(scope)
            ax.set_xticks(range(0, len(steps), 3), steps[::3])
            ax.set_yticks(range(len(layers)), labels, fontsize=8)
            ax.set_xlabel('Denoising step')
            for rank, li in enumerate(np.argsort(-z.mean(1)), 1):
                peak = z[li].argmax()
                layer_rows.append(dict(kind=kind, scope=scope, rank=rank, layer=layers[li],
                                       **{f'mean_{metric}': float(z[li].mean()),
                                          f'peak_{metric}': float(z[li, peak])}, peak_step=steps[peak]))
            for rank, si in enumerate(np.argsort(-z.mean(0)), 1):
                step_rows.append(dict(kind=kind, scope=scope, rank=rank, step=steps[si],
                                      timestep=timesteps[steps[si]],
                                      **{f'mean_{metric}': float(z[:, si].mean())},
                                      peak_layer=layers[z[:, si].argmax()]))
            for rank, index in enumerate(np.argsort(-z.ravel()), 1):
                li, si = np.unravel_index(index, z.shape)
                cell_rows.append(dict(kind=kind, scope=scope, rank=rank, layer=layers[li],
                                      step=steps[si], timestep=timesteps[steps[si]],
                                      **{metric: float(z[li, si])}))
        fig.colorbar(im, ax=axes, label=METRICS[feature], shrink=.8)
        fig.suptitle(f'{case} | {feature.upper()} | {kind} | color scale for this case only')
        fig.savefig(out / f'{kind}_layer_timestep.png', dpi=150)
        plt.close(fig)
    write_csv(out / 'layer_ranking.csv', layer_rows)
    write_csv(out / 'timestep_ranking.csv', step_rows)
    write_csv(out / 'layer_timestep_ranking.csv', cell_rows)
    (out / 'statistics.json').write_text(json.dumps(dict(
        case=case, layers=layers, steps=steps, query_view=config['view'],
        feature=feature.upper(),
        metric=('TV of region-pooled key distributions per head, then mean over heads' if feature == 'a'
                else 'sqrt(sum_query weight*||AV_target-AV_source||^2 / sum_query weight*||AV_source||^2); heads concatenated'),
        av_location='Before output projection and image branch weighting',
        self_keys='All spatial keys of five frames', cross_keys='Image-condition tokens',
        ranking='Within this case and scope; layers averaged over steps, steps over layers',
        color_scale='Independent for each case and attention kind; raw metric values retained',
    ), indent=2) + '\n')
    print(out, flush=True)
    np.savez_compressed(out / 'scores.npz', scores=scores, layers=layers, steps=steps,
                        scopes=list(SCOPES), kinds=list(KINDS), metric=metric)
    return dict(case=case, scores=scores, labels=labels, steps=steps, feature=feature)


def plot_cases(records, output):
    """One region per figure: cases in rows, self/image-cross in columns."""
    output.mkdir(parents=True, exist_ok=True)
    feature = records[0]['feature']
    for qi, scope in enumerate(SCOPES):
        fig, axes = plt.subplots(len(records), 2, figsize=(16, 3.5 * len(records)),
                                 squeeze=False, layout='constrained')
        for row, record in enumerate(records):
            for ki, kind in enumerate(KINDS):
                z = record['scores'][ki, qi]
                ax = axes[row, ki]
                im = ax.imshow(z, aspect='auto', vmin=0, vmax=z.max(), cmap='magma')
                ax.set_title(f'{record["case"]} | {kind}')
                ax.set_xticks(range(0, len(record['steps']), 3), record['steps'][::3])
                ax.set_yticks(range(len(record['labels'])), record['labels'], fontsize=7)
                ax.set_xlabel('Denoising step')
                fig.colorbar(im, ax=ax, label=METRICS[feature], shrink=.8)
        fig.suptitle(f'{feature.upper()} | {scope} | layer x timestep | independent scale per case and attention kind')
        fig.savefig(output / f'{scope}.png', dpi=150)
        plt.close(fig)


def plot_a_av(records, base, output):
    for qi, scope in enumerate(SCOPES):
        fig, axes = plt.subplots(len(records), 4, figsize=(25, 3.5 * len(records)),
                                 squeeze=False, layout='constrained')
        for row, record in enumerate(records):
            with np.load(base / record['case'] / '05_08_layer_timestep/analysis/whole_a/scores.npz') as data:
                a = data['scores']
            for ki, kind in enumerate(KINDS):
                for fi, (feature, scores) in enumerate([('a', a), ('av', record['scores'])]):
                    z = scores[ki, qi]
                    ax = axes[row, 2 * ki + fi]
                    im = ax.imshow(z, aspect='auto', vmin=0, vmax=z.max(), cmap='magma')
                    ax.set_title(f'{record["case"]} | {kind} | {feature.upper()}')
                    ax.set_xticks(range(0, len(record['steps']), 3), record['steps'][::3])
                    ax.set_yticks(range(len(record['labels'])), record['labels'], fontsize=7)
                    ax.set_xlabel('Denoising step')
                    fig.colorbar(im, ax=ax, label=METRICS[feature], shrink=.8)
        fig.suptitle(f'{scope} | A: region-pooled TV; AV: query-wise relative L2 | independent scale per panel')
        fig.savefig(output / f'{scope}_a_vs_av.png', dpi=130)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cases', nargs='+', default=CASES)
    parser.add_argument('--results-root', type=Path, default=BASE)
    parser.add_argument('--comparison-out', type=Path)
    parser.add_argument('--feature', choices=['a', 'av'], default='a')
    args = parser.parse_args()
    records = [analyze(args.results_root, case, args.feature) for case in args.cases]
    output = args.results_root.parent / '2d_summary/layer_timestep/analysis' / f'whole_{args.feature}'
    plot_cases(records, args.comparison_out or output)
    if args.feature == 'av':
        plot_a_av(records, args.results_root, (args.comparison_out or output).parent)


if __name__ == '__main__':
    main()
