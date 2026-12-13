"""Observe reference-frame queries against source reconstruction spatial keys."""
import math
from collections import Counter
from pathlib import Path

import numpy as np
import torch


def query_differences(source_q, target_q, source_k):
    """Mask-free per-position Jensen-Shannon divergence on shared source keys.

    Compare corresponding reference query positions per head, then average heads.
    Project each head's divergence to source keys using its mean source/target
    attention, normalized by incoming attention mass (not by a region mask).
    """
    qs, qt, k = [torch.as_tensor(v).float() for v in (source_q, target_q, source_k)]
    if qs.ndim != 3 or qt.shape != qs.shape or k.ndim != 3:
        raise ValueError('Expected matched reference Q and spatial source K')
    heads, count, dim = qs.shape
    side = math.isqrt(count)
    if side * side != count or k.shape != (heads, 4 * count, dim):
        raise ValueError('Expected one reference grid and four source key grids')
    divergence = torch.zeros(count)
    numerator, denominator = torch.zeros(4 * count), torch.zeros(4 * count)
    for start in range(0, count, 32):
        stop = start + 32
        logits_s = torch.einsum('hqd,hkd->hqk', qs[:, start:stop], k) / math.sqrt(dim)
        logits_t = torch.einsum('hqd,hkd->hqk', qt[:, start:stop], k) / math.sqrt(dim)
        log_s, log_t = logits_s.log_softmax(-1), logits_t.log_softmax(-1)
        log_m = torch.logaddexp(log_s, log_t) - math.log(2)
        ps, pt = log_s.exp(), log_t.exp()
        d = (.5 * (ps * (log_s - log_m) + pt * (log_t - log_m)).sum(-1) / math.log(2)).clamp(0, 1)
        divergence[start:stop] = d.mean(0)
        weights = .5 * (ps + pt)
        numerator += (weights * d[..., None]).sum((0, 1))
        denominator += weights.sum((0, 1))
    projected = numerator / denominator.clamp_min(1e-12)
    if not torch.isfinite(divergence).all() or not torch.isfinite(projected).all():
        raise RuntimeError('Nonfinite attention differences')
    return divergence.reshape(side, side).numpy(), projected.reshape(4, side, side).numpy()


class ReferenceQueryProbe:
    """Uses the existing attention observer hook and always returns None."""

    def __init__(self, model, output, steps, layers):
        self.output = Path(output)
        self.output.mkdir(parents=True, exist_ok=True)
        self.steps = set(steps)
        self.layers = set(layers)
        self.modules = {}
        for name, module in model.named_modules():
            if name.startswith('model.diffusion_model.') and name.endswith('.attn1'):
                layer = name.removeprefix('model.diffusion_model.').removesuffix('.attn1')
                if layer in self.layers:
                    if getattr(module, '_p2p_control', None) is not None:
                        raise ValueError('Detach the existing P2P controller first')
                    self.modules[id(module)] = layer
                    module._p2p_control = self
        if set(self.modules.values()) != self.layers:
            self.detach(model)
            raise ValueError('Unknown or duplicate self-attention layers')
        self.phase = 'inversion'
        self.counts = Counter()
        self.current = None
        self.source_keys = {}
        self.records = []

    def begin_prediction(self, timestep, branch):
        key = (self.phase, branch)
        self.counts[key] += 1
        self.current = (self.counts[key], int(timestep), branch)

    def __call__(self, module, q, k, v, path):
        if path != 'main' or self.phase not in {'reconstruction', 'edit'}:
            return None
        index, timestep, branch = self.current
        if index not in self.steps:
            return None
        layer = self.modules[id(module)]
        count, remainder = divmod(q.shape[1], 5)
        side = math.isqrt(count)
        if remainder or side * side != count or q.shape != k.shape:
            raise ValueError('Expected five spatial frames in self-attention')
        key = (index, timestep, layer)
        if self.phase == 'reconstruction' and branch == 'source':
            if key in self.source_keys:
                raise RuntimeError('Duplicate source reconstruction key')
            # Exclude the fifth source-reference frame from the key bank.
            self.source_keys[key] = (k[:, :4 * count].detach().cpu().clone(),
                                     q[:, 4 * count:].detach().cpu().clone())
        elif self.phase == 'edit' and branch == 'target':
            if key not in self.source_keys:
                raise RuntimeError(f'Missing matched source sampling keys: {key}')
            source_k, source_q = self.source_keys.pop(key)
            # Only the fifth frame supplies queries: the target reference image.
            reference_q = q[:, 4 * count:].detach().cpu().clone()
            filename = f'step_{index:02d}_t{timestep:04d}_{layer}.npz'
            np.savez_compressed(self.output / filename,
                                target_reference_q=reference_q.numpy(),
                                source_reference_q=source_q.numpy(), source_k=source_k.numpy())
            self.records.append(dict(step=index, timestep=timestep, layer=layer,
                                     side=side, heads=q.shape[0], dim=q.shape[2], file=filename))
        # Observation only: never replace attention outputs, Q/K/V or latents.
        return None

    def finish(self):
        expected = {(step, layer) for step in self.steps for layer in self.layers}
        actual = {(r['step'], r['layer']) for r in self.records}
        if self.source_keys or actual != expected or len(self.records) != len(expected):
            raise RuntimeError('Incomplete matched reference/source sampling observations')
        return sorted(self.records, key=lambda r: (r['step'], r['layer']))

    def detach(self, model):
        for module in model.modules():
            if getattr(module, '_p2p_control', None) is self:
                del module._p2p_control


# ---- Shared input paths ----
import json


def artifact_path(output, relative):
    manifest = json.loads((output / 'manifest.json').read_text())
    return (output / manifest['artifact_references'][relative]).resolve()
