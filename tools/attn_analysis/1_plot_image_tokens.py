"""plot image tokens from cached attention."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

def main():
    from pathlib import Path
    import json, numpy as np
    from PIL import Image
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import argparse
    parser = argparse.ArgumentParser(description='Plot recorded image-token spatial attention with shared scales')
    parser.add_argument('--root', type=Path, default=Path('results/edithero/plane_nose_replace/05_01_attention_all_layers/image_token_spatial/attention'))
    root = parser.parse_args().root
    files = sorted(root.rglob('*.npz'))
    assert files, 'No recorded NPZ files found'
    vmax = 1.0
    for f in files:
        d = json.loads(f.with_suffix('.json').read_text())
        a = np.load(f)
        maps = a['maps']
        assert maps.shape == (len(a['tokens']), 5, 4, 32, 32)
        assert np.isfinite(maps).all() and (maps >= 0).all() and (maps <= 1).all()
        for (i, token) in enumerate(a['tokens']):
            (fig, axes) = plt.subplots(6, 4, figsize=(12, 15), layout='constrained')
            for view in range(4):
                with Image.open(d['images'][view]) as im:
                    rgba = im.convert('RGBA')
                    rgb = Image.alpha_composite(Image.new('RGBA', rgba.size, 'white'), rgba).convert('RGB')
                axes[0, view].imshow(rgb)
                axes[0, view].set_title(f'View {view} coordinate guide')
                axes[0, view].axis('off')
                for head in range(5):
                    image = axes[head + 1, view].imshow(maps[i, head, view], vmin=0, vmax=vmax, cmap='hot', interpolation='nearest')
                    axes[head + 1, view].set_title(f'Head {head} / View {view}')
                    axes[head + 1, view].axis('off')
            fig.colorbar(image, ax=axes[1:].ravel().tolist(), shrink=0.6)
            fig.suptitle(f"{d['branch']} {d['phase']} | step {d['step']}, t={d['timestep']} | image token {token} (0-based)\nAll query positions | Fixed attention scale 0–1\nTop row: Source renders as coordinate guides, not current predictions")
            fig.savefig(f.with_name(f.stem + f'_token_{token}.png'), dpi=120)
            plt.close(fig)
    print('Saved spatial panels with shared scale', vmax)
    for f in files:
        d = json.loads(f.with_suffix('.json').read_text())
        a = np.load(f)
        maps = a['maps'].mean(axis=1)
        for view in range(4):
            (fig, axes) = plt.subplots(4, 4, figsize=(12, 11), layout='constrained')
            for ax in axes.ravel():
                ax.axis('off')
            for (i, token) in enumerate(a['tokens']):
                ax = axes.ravel()[i]
                image = ax.imshow(maps[i, view], vmin=0, vmax=vmax, cmap='hot', interpolation='nearest')
                ax.set_title(f'Token {token}')
                ax.axis('off')
            fig.colorbar(image, ax=axes.ravel().tolist(), shrink=0.6)
            fig.suptitle(f"{d['branch']} {d['phase']} | step {d['step']} t={d['timestep']} | View {view}\nMean over 5 heads | Fixed scale 0–1 | Brighter = larger attention weight")
            fig.savefig(f.with_name(f.stem + f'_all_tokens_view{view}.png'), dpi=120)
            plt.close(fig)

if __name__ == '__main__':
    main()
