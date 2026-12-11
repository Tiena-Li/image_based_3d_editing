"""Visualize all-layer self/image-cross attention from cached records."""
import argparse
from pathlib import Path


# ---- plot cross attention ----
def plot_cross_attention(root):
    import argparse
    import json
    from pathlib import Path
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    config = json.loads((root / 'config.json').read_text())['config']
    layers = config['layers']
    colors = ['#9467bd', '#d95f02', '#1b9e77', '#377eb8', '#777777']
    records = []
    for (number, layer) in enumerate(layers, 1):
        (source, target) = ([], [])
        for step in range(1, 28):
            pair = []
            for (branch, phase) in [('source', 'reconstruction'), ('target', 'edit')]:
                f = next((root / 'sampling' / branch / phase).glob(f'step_{step:02d}_*/model.diffusion_model.{layer}.attn2_attn2_img.npz'))
                data = np.load(f)
                metadata = json.loads(f.with_suffix('.json').read_text())
                values = data['weights']
                assert values.shape == (5, metadata['heads'], 16)
                valid = data['counts'] > 0
                assert np.isfinite(values[valid]).all() and np.isnan(values[~valid]).all()
                assert np.allclose(values[valid].sum(-1), 1, atol=1e-05)
                pair.append((values, metadata))
            for key in ['groups', 'step', 'timestep', 'side', 'counts']:
                assert pair[0][1][key] == pair[1][1][key], key
            source.append(pair[0][0].mean(1))
            target.append(pair[1][0].mean(1))
        stage = 'Encoder' if layer.startswith('input_blocks.') else 'Decoder' if layer.startswith('output_blocks.') else 'Middle'
        side = metadata['side']
        label = f'{number:02d} {stage} {side}x{side}'
        record = dict(layer=layer, label=label, groups=list(metadata['groups']), counts=list(metadata['counts'].values()), total_weights=list(metadata['total_query_weights'].values()), side=metadata['side'], source=np.array(source), target=np.array(target))
        record['delta'] = (record['target'] - record['source']) * 100
        records.append(record)
    limit = max((float(np.nanmax(abs(r['delta']))) for r in records))
    out = root.parent / 'cross_img'
    out.mkdir(exist_ok=True)
    summary = []
    for (number, r) in enumerate(records):
        (fig, axes) = plt.subplots(4, 4, figsize=(16, 11), sharex=True, sharey=True, layout='constrained')
        for (token, ax) in enumerate(axes.ravel()):
            for (group, (name, count)) in enumerate(zip(r['groups'], r['counts'])):
                if count:
                    ax.plot(range(1, 28), r['delta'][:, group, token], color=colors[group], label=f"{name} (weight={r['total_weights'][group]:.2f})")
            ax.axhline(0, color='black', linewidth=0.5)
            ax.set_title(f'Token {token}')
            ax.set_ylim(-limit, limit)
            ax.set_xticks([1, 7, 14, 21, 27])
            ax.grid(alpha=0.2)
        (handles, legend_labels) = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, legend_labels, loc='outside lower center', ncol=5)
        for ax in axes[-1]:
            ax.set_xlabel('Sampling step (1–27)')
        fig.supylabel('Target − Source attention (percentage points)')
        fig.suptitle(f"{r['label']}\nSoft-region weighted mean over queries, mean over heads | Shared vertical scale across all layers/tokens")
        fig.savefig(out / f'{number + 1:02d}_token_curves.png', dpi=140)
        plt.close(fig)
        summary.append(dict(layer=r['layer'], label=r['label'], resolution=r['side'], counts=dict(zip(r['groups'], r['counts'])), total_query_weights=dict(zip(r['groups'], r['total_weights'])), peak_step=int(np.nanargmax(np.nanmax(abs(r['delta']), axis=(1, 2)))) + 1, max_difference_pp=float(np.nanmax(abs(r['delta'])))))
    (fig, axes) = plt.subplots(len(records), 5, figsize=(20, 2.5 * len(records)), layout='constrained')
    for (row, r) in enumerate(records):
        for (group, name) in enumerate(r['groups']):
            ax = axes[row, group]
            if r['counts'][group]:
                image = ax.imshow(r['delta'][:, group].T, cmap='RdBu_r', vmin=-limit, vmax=limit, aspect='auto', extent=(0.5, 27.5, 15.5, -0.5), interpolation='nearest')
            else:
                ax.text(0.5, 0.5, 'No query tokens', transform=ax.transAxes, ha='center', va='center')
            ax.set_title(f"{r['label']}\n{name} (weight={r['total_weights'][group]:.2f})", fontsize=9)
            ax.set_xticks([1, 14, 27])
            ax.set_yticks([0, 5, 10, 15])
    fig.colorbar(image, ax=axes.ravel().tolist(), label='Target − Source (percentage points)', shrink=0.6)
    fig.supxlabel('Sampling step')
    fig.supylabel('Image-condition token index')
    fig.suptitle('All layers × five query regions | All 27 sampling steps | Shared symmetric scale')
    fig.savefig(out / 'overview.png', dpi=150)
    plt.close(fig)
    np.savez_compressed(out / 'regional_attention.npz', source=np.stack([r['source'] for r in records]), target=np.stack([r['target'] for r in records]), delta_pp=np.stack([r['delta'] for r in records]))
    (out / 'summary.json').write_text(json.dumps(dict(layers=summary, groups=records[0]['groups'], axes=['layer', 'sampling_step', 'region', 'image_token'], scale_pp=[-limit, limit], note='Empty resized query groups remain NaN, not zero. Actual trajectories differ in latent and conditioning; not causal.'), indent=2) + '\n')
    print(out)
    print(json.dumps(summary, indent=2))

# ---- plot self attention ----
def plot_self_attention(root):
    import argparse
    import json
    from pathlib import Path
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    layers = json.loads((root / 'config.json').read_text())['config']['layers']
    frames = ['View 0', 'View 1', 'View 2', 'View 3', 'Reference']
    colors = ['#9467bd', '#d95f02', '#1b9e77', '#377eb8', '#777777']
    records = []
    for layer in layers:
        (source, target) = ([], [])
        for step in range(1, 28):
            pair = []
            for (branch, phase) in [('source', 'reconstruction'), ('target', 'edit')]:
                f = next((root / 'sampling' / branch / phase).glob(f'step_{step:02d}_*/model.diffusion_model.{layer}.attn1_attn1.npz'))
                data = np.load(f)
                meta = json.loads(f.with_suffix('.json').read_text())
                a = data['weights']
                side = meta['side']
                assert a.shape == (5, meta['heads'], 5 * side * side)
                assert np.isfinite(a).all() and np.allclose(a.sum(-1), 1, atol=1e-05)
                pair.append((a.reshape(5, meta['heads'], 5, side * side).sum(-1).mean(1), meta))
            for key in ['groups', 'side', 'total_query_weights', 'timestep']:
                assert pair[0][1][key] == pair[1][1][key]
            source.append(pair[0][0])
            target.append(pair[1][0])
        records.append(dict(layer=layer, side=side, heads=meta['heads'], groups=list(meta['groups']), masses=list(meta['total_query_weights'].values()), source=np.array(source), target=np.array(target)))
    for r in records:
        r['delta'] = (r['target'] - r['source']) * 100
    limit = max((float(abs(r['delta']).max()) for r in records))
    out = root.parent / 'self'
    out.mkdir(exist_ok=True)
    summary = []
    for (number, r) in enumerate(records):
        (fig, axes) = plt.subplots(1, 5, figsize=(21, 4), sharey=True, layout='constrained')
        for (group, ax) in enumerate(axes):
            for (key, frame) in enumerate(frames):
                ax.plot(range(1, 28), r['delta'][:, group, key], label=frame, color=colors[key])
            ax.axhline(0, color='black', linewidth=0.5)
            ax.grid(alpha=0.2)
            ax.set_ylim(-limit, limit)
            ax.set_xticks([1, 7, 14, 21, 27])
            ax.set_xlabel('Sampling step')
            ax.set_title(f"{r['groups'][group]} | weight={r['masses'][group]:.2f}")
        axes[0].set_ylabel('Target − Source attention mass (pp)')
        fig.suptitle(f"{number + 1:02d} {r['layer']} | {r['side']}x{r['side']}, {r['heads']} heads\nSoft query-weighted mean; summed keys per frame; mean over heads")
        (handles, labels) = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc='outside lower center', ncol=5)
        fig.savefig(out / f'{number + 1:02d}_frame_mass_curves.png', dpi=140)
        plt.close(fig)
        summary.append(dict(layer=r['layer'], side=r['side'], heads=r['heads'], total_query_weights=dict(zip(r['groups'], r['masses'])), max_difference_pp=float(abs(r['delta']).max()), peak_step=int(np.argmax(np.max(abs(r['delta']), axis=(1, 2)))) + 1))
    (fig, axes) = plt.subplots(len(records), 5, figsize=(19, 2 * len(records)), layout='constrained')
    for (row, r) in enumerate(records):
        for (group, ax) in enumerate(axes[row]):
            im = ax.imshow(r['delta'][:, group].T, aspect='auto', cmap='RdBu_r', vmin=-limit, vmax=limit, extent=(0.5, 27.5, 4.5, -0.5), interpolation='nearest')
            ax.set_title(f"{row + 1:02d} {r['side']}x{r['side']} | {r['groups'][group]}", fontsize=9)
            ax.set_xticks([1, 14, 27])
            ax.set_yticks(range(5), frames, fontsize=8)
    fig.colorbar(im, ax=axes.ravel().tolist(), label='Target − Source attention mass (pp)', shrink=0.6)
    fig.suptitle('16 self-attention blocks | Five Query regions → five key frames | All27sampling steps')
    fig.savefig(out / 'overview.png', dpi=130)
    plt.close(fig)
    np.savez_compressed(out / 'frame_mass.npz', source=np.stack([r['source'] for r in records]), target=np.stack([r['target'] for r in records]), delta_pp=np.stack([r['delta'] for r in records]))
    (out / 'summary.json').write_text(json.dumps(dict(layers=summary, groups=records[0]['groups'], key_frames=frames, axes=['layer', 'step', 'query_region', 'key_frame'], scale_pp=[-limit, limit], note='Actual Source/Target trajectories; within-branch self-attention, not mutual attention or causal intervention. Regional spatial key distributions retained in raw NPZs.'), indent=2) + '\n')
    print(out)
    print('Shared limit pp', limit)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('results/edithero/plane_nose_replace/05_01_attention_all_layers/attention'))
    parser.add_argument('--kind', choices=['self', 'cross', 'both'], default='both')
    args = parser.parse_args()
    if args.kind in ('self', 'both'):
        plot_self_attention(args.root)
    if args.kind in ('cross', 'both'):
        plot_cross_attention(args.root)


if __name__ == '__main__':
    main()
