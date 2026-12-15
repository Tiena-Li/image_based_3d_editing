"""Source-A / target-V replacement for ImageDream's five-frame attention."""
import json
import math
from pathlib import Path


class P2PControl:
    def __init__(self, model, steps, mode, self_fraction=0.4, cross_fraction=0.8, value_masks=None,
                 layers=None, step_range=None, self_max_side=16):
        if mode not in {"self", "cross", "both"}:
            raise ValueError("P2P mode must be self, cross or both")
        if not all(0 <= x <= 1 for x in (self_fraction, cross_fraction)):
            raise ValueError("P2P fractions must be in [0, 1]")
        if any(getattr(module, "_attention_recorder", None) is not None for module in model.modules()):
            raise ValueError("Record unmodified attention separately from P2P interventions")
        if value_masks is not None and mode != "self":
            raise ValueError("GT value masks require self attention")
        self.value_masks = value_masks
        self.value_mask_cache = {}
        self.mode = mode
        self.layers = layers
        self.self_max_side = self_max_side
        self.start_step = 1 if step_range is None else step_range[0]
        self.limits = {"self": int(steps * self_fraction), "cross": int(steps * cross_fraction)}
        if step_range is not None:
            self.limits = {"self": step_range[1], "cross": step_range[1]}
        self.modules = {}
        for name, module in model.named_modules():
            if module.__class__.__name__ == "MemoryEfficientCrossAttention":
                self.modules[id(module)] = name
                module._p2p_control = self
        self.cache = {}
        self.events = []
        self.phase = "inversion"
        self.counts = {}
        self.current = None

    def begin_prediction(self, timestep, branch):
        key = (self.phase, branch)
        self.counts[key] = self.counts.get(key, 0) + 1
        self.current = (self.counts[key], int(timestep), branch)

    def __call__(self, module, q, k, v, path):
        if self.current is None or self.phase not in {"reconstruction", "edit"}:
            return None
        index, timestep, branch = self.current
        name = self.modules[id(module)]
        if self.layers is not None and not any(layer in name for layer in self.layers):
            return None
        if path == "image":
            kind = "cross"
            side = math.isqrt(q.shape[1])
        elif name.rsplit(".", 1)[-1] == "attn1":
            kind = "self"
            count, remainder = divmod(q.shape[1], 5)
            side = math.isqrt(count)
            if remainder or side * side != count:
                raise ValueError("Expected five-frame square spatial self attention")
            if self.self_max_side is not None and side > self.self_max_side:
                return None
        else:
            return None  # Text attention is unchanged.
        if (self.mode != "both" and self.mode != kind) or not self.start_step <= index <= self.limits[kind]:
            return None
        key = (index, timestep, name, kind)
        if self.phase == "reconstruction" and branch == "source":
            if key in self.cache:
                raise RuntimeError("Duplicate source attention call")
            self.cache[key] = (q.detach().cpu().clone(), k.detach().cpu().clone())
            if self.value_masks is not None:
                self.cache[key] += (v.detach().cpu().clone(),)
            return None
        if self.phase != "edit" or branch != "target":
            return None
        if key not in self.cache:
            raise RuntimeError(f"Missing matched source attention: {key}")
        source = self.cache.pop(key)
        source_q, source_k = source[:2]
        if source_q.shape != q.shape or source_k.shape != k.shape:
            raise ValueError("Source/target attention shapes differ")
        if self.value_masks is not None:
            v = self.masked_values(v, source[2], side)
        import xformers.ops

        # Exactly softmax(Q_source K_source^T / sqrt(d)) @ V_target.
        # Reusing Q/K avoids storing the full five-frame attention matrix.
        output = xformers.ops.memory_efficient_attention(
            source_q.to(q), source_k.to(k), v, attn_bias=None, op=module.attention_op)
        self.events.append(dict(step=index, timestep=timestep, layer=name, kind=kind, side=side))
        return output

    def masked_values(self, target, source, side):
        """Choose V at key positions; fifth reference shares view-0 mask."""
        import torch
        import torch.nn.functional as F
        if source.shape != target.shape:
            raise ValueError("Source/target value shapes differ")
        if side not in self.value_mask_cache:
            masks = self.value_masks.to(device=target.device, dtype=target.dtype)
            masks = F.adaptive_max_pool2d(masks[:, None], (side, side)) > 0
            self.value_mask_cache[side] = torch.cat((masks, masks[:1])).reshape(1, 5 * side * side, 1)
        return torch.where(self.value_mask_cache[side], target, source.to(target))

    def save(self, output):
        if self.cache:
            raise RuntimeError(f"Unconsumed source records: {len(self.cache)}")
        output = Path(output)
        output.mkdir(parents=True, exist_ok=True)
        (output / "p2p_control.json").write_text(json.dumps(dict(
            mode=self.mode, replacement_steps=self.limits, start_step=self.start_step,
            layers=self.layers, self_max_side=self.self_max_side,
            frames=5, text="unchanged", operation=("A_source @ (M * V_target + (1-M) * V_source)"
                       if self.value_masks is not None else "A_source @ V_target"),
            value_masked=self.value_masks is not None,
            events=self.events), indent=2) + "\n")

    def detach(self, model):
        for module in model.modules():
            if getattr(module, "_p2p_control", None) is self:
                del module._p2p_control
