"""plot values from cached attention."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

def main():
    import json
    from pathlib import Path
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    root = Path('results/edithero/plane_nose_replace/05_02_attention_values')
    layers = json.loads((root / 'attention/config.json').read_text())['config']['layers']
    groups = ['common', 'source_only', 'target_only', 'unrelated', 'background']
    results = {}

    def metrics(s, t, m):
        assert s.shape == t.shape and np.isfinite(s).all() and np.isfinite(t).all()
        den = np.sum(s * s, axis=-1)
        diff = np.sum((t - s) ** 2, axis=-1)
        rel = np.sqrt(np.sum(diff * m) / max(np.sum(den * m), 1e-12))
        norms = np.sqrt(den * np.sum(t * t, axis=-1))
        cosine = 1 - np.clip(np.sum(s * t, axis=-1) / np.maximum(norms, 1e-12), -1, 1)
        mass = max(m.sum(), 1e-12)
        absolute = np.sum(np.sqrt(diff) * m) / mass
        source = np.sum(np.sqrt(den) * m) / mass
        target = np.sum(np.linalg.norm(t, axis=-1) * m) / mass
        return [rel, np.sum(cosine * m) / mass, absolute, source, target]
    for kind in ['attn1', 'attn2_img']:
        vv = []
        aa = []
        labels = []
        for (i, layer) in enumerate(layers):
            vsteps = []
            asteps = []
            for step in range(1, 28):
                pair = []
                for (branch, phase) in [('source', 'reconstruction'), ('target', 'edit')]:
                    suffix = 'attn1' if kind == 'attn1' else 'attn2'
                    f = next((root / 'attention/sampling' / branch / phase).glob(f'step_{step:02d}_*/model.diffusion_model.{layer}.{suffix}_{kind}_features.npz'))
                    pair.append(dict(np.load(f)))
                (s, t) = pair
                assert np.array_equal(s['regions'], t['regions'])
                masks = s['regions'].reshape(5, -1)
                astep = np.array([metrics(s['av'], t['av'], m) for m in masks])
                if kind == 'attn1':
                    vstep = np.array([[metrics(s['v'][frame], t['v'][frame], m) for frame in range(5)] for m in masks])
                else:
                    vstep = np.array([metrics(a[None], b[None], np.ones(1)) for (a, b) in zip(s['v'], t['v'])])[None]
                vsteps.append(vstep)
                asteps.append(astep)
            vv.append(vsteps)
            aa.append(asteps)
            side = int(np.sqrt(masks.shape[1]))
            stage = 'Encoder' if layer.startswith('input') else 'Decoder' if layer.startswith('output') else 'Middle'
            labels.append(f'{i + 1:02d} {stage} {side}x{side}')
        for (feature, array) in [('v', np.array(vv)), ('av', np.array(aa))]:
            results[kind + '_' + feature] = array
            for (metric, name) in enumerate(['relative_l2', 'cosine_distance', 'absolute_l2', 'source_norm', 'target_norm']):
                data = array[..., metric]
                columns = 1 if feature == 'v' and kind != 'attn1' else 5
                (fig, axes) = plt.subplots(16, columns, figsize=(5 * columns, 32), squeeze=False, layout='constrained')
                limit = float(array[..., 3:5].max()) if name in ['source_norm', 'target_norm'] else float(data.max())
                for i in range(16):
                    for j in range(columns):
                        ax = axes[i, j]
                        z = data[i, :, j].T if feature == 'v' else data[i, :, j][None]
                        im = ax.imshow(z, aspect='auto', vmin=0, vmax=limit, cmap='magma', extent=(0.5, 27.5, z.shape[0] - 0.5, -0.5), interpolation='nearest')
                        ax.set_title(labels[i] + (' | ' + groups[j] if columns == 5 else ''), fontsize=9)
                        ax.set_xticks([1, 9, 18, 27])
                        if feature == 'v' and kind == 'attn1':
                            ax.set_yticks(range(5), ['View0', 'View1', 'View2', 'View3', 'Reference'], fontsize=7)
                        elif feature == 'v':
                            ax.set_yticks([0, 5, 10, 15])
                        else:
                            ax.set_yticks([])
                fig.colorbar(im, ax=axes.ravel().tolist(), label=name, shrink=0.6)
                fig.suptitle(f'{kind} | {feature.upper()} | {name} | Source vs Target\n' + ('V: key-frame regions' if kind == 'attn1' and feature == 'v' else 'V: image condition tokens (shared across query regions)' if feature == 'v' else 'AV: actual xFormers output, before output projection / image branch weighting'))
                fig.supxlabel('Sampling step')
                fig.savefig(root / f'{kind}_{feature}_{name}.png', dpi=120)
                plt.close(fig)
    np.savez_compressed(root / 'feature_metrics.npz', **results)
    (root / 'metrics_definition.json').write_text(json.dumps({'relative_l2': 'sqrt(sum_position weight*||Target-Source||² / sum_position weight*||Source||²); concatenate heads, denominator floor 1e-12', 'cosine_distance': 'weighted mean of pointwise 1-cosine; norm floor 1e-12', 'absolute_l2': 'weighted mean of pointwise ||Target-Source||2 (not RMS)', 'source_norm': 'weighted mean of pointwise ||Source||2', 'target_norm': 'weighted mean of pointwise ||Target||2; source/target share color scale', 'metric_axis': ['relative_l2', 'cosine_distance', 'absolute_l2', 'source_norm', 'target_norm'], 'self_v': 'same 2D region applied in each key frame; not correspondence-aligned across viewpoints', 'cross_v': 'one curve per image token, query independent', 'av': 'actual xformers output before to_out; cross image branch before ip_weight', 'layers': labels}, indent=2))
    print('saved', root)

if __name__ == '__main__':
    main()
