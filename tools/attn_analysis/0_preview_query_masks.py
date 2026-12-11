"""preview query masks from cached attention."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import argparse
import json
from pathlib import Path
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from tools.attn_analysis.utils import soft_query_regions, load_attention_config

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=Path('tools/attn_analysis/attention_config.json'))
    args = parser.parse_args()
    config = load_attention_config(args.config, 'all_layers')
    paths = config['query_groups']
    output = Path(paths['source']).parents[1] / 'soft_query_masks'
    output.mkdir(exist_ok=True)
    summary = []
    for view in range(4):
        inputs = {key: str(Path(path).with_name(Path(path).name.replace('000', f'{view:03d}'))) for (key, path) in paths.items()}
        sides = [256, 32, 16, 8, 4]
        (fig, axes) = plt.subplots(len(sides), 5, figsize=(15, 14), layout='constrained')
        original = soft_query_regions(inputs)
        for (row, side) in enumerate(sides):
            groups = soft_query_regions(inputs, side)
            stack = np.stack(list(groups.values()))
            assert np.isfinite(stack).all() and stack.min() >= -1e-06 and (stack.max() <= 1 + 1e-06)
            assert np.allclose(stack.sum(0), 1, atol=1e-05)
            np.savez_compressed(output / f'view{view}_{side}x{side}.npz', **groups)
            for (col, (name, mask)) in enumerate(groups.items()):
                assert np.isclose(mask.mean(), original[name].mean(), atol=1e-06)
                im = axes[row, col].imshow(mask, cmap='gray', vmin=0, vmax=1, interpolation='nearest')
                axes[row, col].set_title(f'{name} | {side}x{side}\ncoverage={mask.mean() * 100:.2f}% | max={mask.max():.3f}', fontsize=10)
                axes[row, col].axis('off')
                Image.fromarray(np.round(mask * 255).astype(np.uint8)).save(output / f'view{view}_{name}_{side}.png')
                summary.append(dict(view=view, side=side, region=name, mean=float(mask.mean()), total_weight=float(mask.sum()), max=float(mask.max())))
        fig.colorbar(im, ax=axes.ravel().tolist(), label='Region coverage weight (0–1)', shrink=0.6)
        fig.suptitle(f'View {view}: partition at 256x256, then area resize | No threshold, pooling dilation or binary conversion\nWhite = full coverage; gray = partial coverage; black = no coverage')
        fig.savefig(output / f'view{view}_overview.png', dpi=140)
        plt.close(fig)
    (output / 'summary.json').write_text(json.dumps(dict(method='Full-resolution alpha min/max partition, area resize', results=summary, note='Preview only; existing attention recorder and sampling masks unchanged. NPZ preserves float32 weights; PNG previews quantized to 8bit.'), indent=2) + '\n')
    print(output)

if __name__ == '__main__':
    main()
