"""Helpers for RGB-difference propagation through cached attention."""
import math
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F


def propagate_difference(difference, reference_q, source_k):
    q, k = [torch.as_tensor(x).float() for x in (reference_q, source_k)]
    difference = torch.as_tensor(difference).float()
    if q.ndim != 3 or k.ndim != 3:
        raise ValueError('Expected Q/K with heads, spatial tokens, channels')
    heads, count, dim = q.shape
    side = math.isqrt(count)
    if side * side != count or k.shape != (heads, 4 * count, dim):
        raise ValueError('Expected one reference query frame and four source key frames')
    if difference.shape != (256, 256) or not torch.isfinite(difference).all():
        raise ValueError('Expected finite 256x256 image difference')
    if difference.min() < 0 or difference.max() > 1:
        raise ValueError('Image difference must lie in [0,1]')
    d = F.interpolate(difference[None, None], (side, side), mode='area').flatten()
    numerator = torch.zeros(4 * count)
    denominator = torch.zeros_like(numerator)
    for start in range(0, count, 32):
        stop = min(start + 32, count)
        scores = torch.einsum('hqd,hkd->hqk', q[:, start:stop], k) / math.sqrt(dim)
        # Average heads AFTER each head's softmax over all four views' keys.
        attention = scores.softmax(-1).mean(0)
        numerator += (attention * d[start:stop, None]).sum(0)
        denominator += attention.sum(0)
    m = numerator / denominator.clamp_min(torch.finfo(torch.float32).tiny)
    if not torch.isfinite(m).all() or m.min() < -1e-6 or m.max() > 1 + 1e-6:
        raise RuntimeError('Invalid propagated M')
    return dict(M=m.reshape(4, side, side).numpy(), D_grid=d.reshape(side, side).numpy(),
                weighted_sum=numerator.reshape(4, side, side).numpy(),
                incoming_mass=denominator.reshape(4, side, side).numpy())


def load_rgb(path):
    with Image.open(path) as image:
        # Same white background and RGB preprocessing as the cached model inputs.
        rgba = image.convert('RGBA')
        image = Image.alpha_composite(Image.new('RGBA', rgba.size, 'white'), rgba).convert('RGB')
        if image.size != (256, 256):
            raise ValueError(f'Expected aligned 256x256 input: {path}')
        return np.asarray(image, dtype=np.float32) / 255


