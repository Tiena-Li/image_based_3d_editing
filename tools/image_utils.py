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
