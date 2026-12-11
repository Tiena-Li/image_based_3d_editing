"""Shared white-background RGB loading for model inputs and analysis."""

from pathlib import Path

import numpy as np
from PIL import Image


def load_rgb(source, size=None):
    if isinstance(source, Image.Image):
        rgba = source.convert("RGBA")
    else:
        with Image.open(Path(source).expanduser()) as image:
            rgba = image.convert("RGBA")
    result = Image.alpha_composite(Image.new("RGBA", rgba.size, "white"), rgba).convert("RGB")
    return result.resize(size, Image.Resampling.LANCZOS) if size else result


def rgb_array(source):
    return np.asarray(load_rgb(source), dtype=np.float32) / 255


# ---- Exploratory masks from continuous difference maps ----
"""Export exploratory Otsu masks from continuous difference maps (no inference)."""
import argparse
import json
from pathlib import Path
import numpy as np
from PIL import Image

def export_masks(output, difference, maps, valid=None):
    import cv2
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    values = np.concatenate([difference[None], maps])
    known = np.ones_like(values, dtype=bool)
    if valid is not None:
        known[1:] = valid
    folder = output / 'masks'
    folder.mkdir(exist_ok=True)
    masks = np.zeros_like(values, dtype=bool)
    thresholds = []
    for (i, value) in enumerate(values):
        samples = value[known[i]]
        maximum = max(float(samples.max()) if samples.size else 0.0, 1e-08)
        scaled = np.round(np.clip(value / maximum, 0, 1) * 255).astype('uint8')
        threshold = cv2.threshold(scaled[known[i]].reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[0] if samples.size else 0
        masks[i] = (scaled > threshold) & known[i]
        thresholds.append(float(threshold / 255 * maximum))
        name = 'reference' if i == 0 else f'source_{i - 1:03d}'
        Image.fromarray(masks[i].astype('uint8') * 255).save(folder / f'mask_{name}.png')
        Image.fromarray(known[i].astype('uint8') * 255).save(folder / f'valid_{name}.png')
    np.savez_compressed(folder / 'masks.npz', masks=masks, valid=known, thresholds=thresholds)
    (fig, axes) = plt.subplots(1, 5, figsize=(15, 3.5))
    cmap = plt.get_cmap('gray').copy()
    cmap.set_bad('#808080')
    for (i, ax) in enumerate(axes):
        ax.imshow(np.ma.array(masks[i].astype(float), mask=~known[i]), cmap=cmap, vmin=0, vmax=1)
        ax.set_title('Reference difference' if i == 0 else f'Source view {i - 1}')
        ax.axis('off')
    fig.suptitle('Exploratory Otsu masks | white: candidate change; black: below threshold; gray: unknown\nIndependent per-map thresholds; not validated segmentation', fontsize=11)
    fig.tight_layout()
    fig.savefig(output / 'masks_overview.png', dpi=140)
    plt.close(fig)
    (folder / 'config.json').write_text(json.dumps(dict(method='Per-map Otsu, linear uint8 quantization over known pixels only', thresholds=thresholds, unknown='Read valid PNG or NPZ; mask=0 alone does not imply unchanged', status='Exploratory; not used for generation'), indent=2))
