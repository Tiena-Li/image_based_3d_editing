"""Inspect folded ImageDream Q/K automatically or at debugger breakpoints."""
import json
import math
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw


def query_indices(side, *, point=None, box=None, mask=None, image_size=(256, 256)):
    """Return local row-major token indices; point/box use image-pixel x/y coordinates."""
    if side < 1 or sum(value is not None for value in (point, box, mask)) != 1:
        raise ValueError("Choose exactly one of point=(x,y), box=(left,top,right,bottom), mask=path")
    width, height = image_size
    if width < 1 or height < 1:
        raise ValueError("Image size must be positive")
    if point is not None:
        horizontal, vertical = point
        if not (0 <= horizontal < width and 0 <= vertical < height):
            raise ValueError("Query point is outside the image")
        return [int(vertical * side / height) * side + int(horizontal * side / width)]
    if mask is not None:
        with Image.open(mask) as image:
            if image.size != image_size:
                raise ValueError("Mask must match image_size and the queried frame's camera")
            pixels = np.array(image.convert("L")) > 127
    else:
        left, top, right, bottom = box
        if not (0 <= left < right <= width and 0 <= top < bottom <= height):
            raise ValueError("Box must be within the image; right/bottom are exclusive")
        horizontal = np.arange(width) + 0.5
        vertical = np.arange(height) + 0.5
        pixels = ((vertical[:, None] >= top) & (vertical[:, None] < bottom)
                  & (horizontal[None] >= left) & (horizontal[None] < right))
    pooled = torch.nn.functional.adaptive_max_pool2d(
        torch.from_numpy(pixels.astype(np.float32))[None, None], (side, side)
    )
    indices = pooled.flatten().nonzero().flatten().tolist()
    if not indices:
        raise ValueError("Query mask/box selects no tokens")
    return indices


def _image(path, indices=None, side=None):
    with Image.open(path) as image:
        rgba = image.convert("RGBA")
    result = Image.alpha_composite(Image.new("RGBA", rgba.size, "white"), rgba).convert("RGB")
    if indices is not None:
        overlay = Image.new("RGBA", result.size)
        draw = ImageDraw.Draw(overlay)
        for index in indices:
            row, column = divmod(index, side)
            draw.rectangle((column * result.width / side, row * result.height / side,
                            (column + 1) * result.width / side - 1,
                            (row + 1) * result.height / side - 1), fill=(0, 255, 0, 110))
        result = Image.alpha_composite(result.convert("RGBA"), overlay).convert("RGB")
    return result


@torch.inference_mode()
def save_attention(q, k, *, kind, heads, images, view=0, point=None, box=None,
                   mask=None, indices=None, out="results/debug_attention/attention.png",
                   label="", chunk_size=32):
    """Read Q/K AFTER head folding; kind is attn1, attn2_txt or attn2_img."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if kind not in ("attn1", "attn2_txt", "attn2_img"):
        raise ValueError("kind must be attn1, attn2_txt or attn2_img")
    if len(images) != 5 or not 0 <= view < 5 or heads < 1 or chunk_size < 1:
        raise ValueError("Supply five image paths, view 0..4, positive heads and chunk_size")
    if q.ndim != 3 or k.ndim != 3 or q.shape[0] != k.shape[0] or q.shape[-1] != k.shape[-1]:
        raise ValueError("Expected folded Q/K with matching batch-head and feature dimensions")
    if q.device != k.device:
        raise ValueError("Q and K must be on the same device")
    spatial = kind == "attn1"
    if spatial:
        if q.shape[0] != heads or q.shape[1] != k.shape[1] or q.shape[1] % 5:
            raise ValueError("attn1 expects one joint five-frame sample: [heads,5*H*W,D]")
        count = q.shape[1] // 5
        selected_q, selected_k = q, k
    else:
        if q.shape[0] != 5 * heads:
            raise ValueError("attn2 expects [5*heads,H*W,D]; image K must also be head-folded")
        count = q.shape[1]
        selected_q = q.reshape(5, heads, count, q.shape[-1])[view]
        selected_k = k.reshape(5, heads, k.shape[1], k.shape[-1])[view]
    side = math.isqrt(count)
    if side * side != count:
        raise ValueError("Expected square spatial feature maps")
    with Image.open(images[view]) as image:
        image_size = image.size
    if indices is None:
        indices = query_indices(side, point=point, box=box, mask=mask, image_size=image_size)
    elif any(value is not None for value in (point, box, mask)):
        raise ValueError("Use indices or point/box/mask, not both")
    indices = sorted(set(int(index) for index in indices))
    if not indices or indices[0] < 0 or indices[-1] >= count:
        raise ValueError("indices must be nonempty local token indices for the selected frame")
    global_indices = [index + view * count for index in indices] if spatial else indices
    totals = torch.zeros((heads, selected_k.shape[1]), device=q.device, dtype=torch.float32)
    for start in range(0, len(indices), chunk_size):
        queries = selected_q[:, global_indices[start:start + chunk_size]].float()
        scores = queries @ selected_k.float().transpose(-2, -1)
        totals += (scores / math.sqrt(q.shape[-1])).softmax(dim=-1).sum(dim=1)
    weights = (totals / len(indices)).cpu()
    titles = ["View 0", "View 1", "View 2", "View 3", "Reference"]
    columns = 5 if spatial else 2
    rows = heads + 1 if spatial else heads
    fig, axes = plt.subplots(rows, columns, figsize=(3 * columns, 2.8 * rows), squeeze=False)
    if spatial:
        for frame, path in enumerate(images):
            axes[0, frame].imshow(_image(path, indices if frame == view else None, side))
            axes[0, frame].set_title(titles[frame] + (" (query)" if frame == view else ""))
            axes[0, frame].axis("off")
        maps = weights.reshape(heads, 5, side, side).numpy()
        for head in range(heads):
            for frame in range(5):
                heatmap = axes[head + 1, frame].imshow(
                    maps[head, frame], vmin=0, vmax=float(weights.max()), cmap="hot", interpolation="nearest"
                )
                axes[head + 1, frame].set_title(f"Head {head} → {titles[frame]}")
                axes[head + 1, frame].axis("off")
        fig.colorbar(heatmap, ax=axes[1:].ravel().tolist(), shrink=0.6)
    else:
        for head in range(heads):
            axes[head, 0].imshow(_image(images[view], indices, side))
            axes[head, 0].set_title(f"{titles[view]} query region")
            axes[head, 0].axis("off")
            axes[head, 1].bar(np.arange(weights.shape[1]), weights[head].numpy())
            axes[head, 1].set_ylim(0, float(weights.max()) * 1.05)
            axes[head, 1].set_title(f"Head {head}: {kind}")
            axes[head, 1].set_xlabel("Condition token index (not image coordinates)")
    fig.suptitle(f"{kind} | {titles[view]} | {len(indices)} query tokens | {label}")
    output = Path(out)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, bbox_inches="tight", dpi=140)
    plt.close(fig)
    metadata = dict(kind=kind, view=view, side=side, indices=indices, heads=heads,
                    q_shape=list(q.shape), k_shape=list(k.shape), images=[str(path) for path in images],
                    label=label, weights=weights.tolist())
    output.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Saved {output.resolve()}")
    return weights


class AttentionRecorder:
    def __init__(self, config_path, model, source_paths, target_path, output, *, dataset=None, case=None):
        with Path(config_path).open() as stream:
            config = json.load(stream)
        allowed = {"layers", "steps", "phases", "branches", "kinds", "view", "point", "box", "mask"}
        if set(config) - allowed:
            raise ValueError(f"Unknown attention options: {sorted(set(config) - allowed)}")
        self.layers = config.get("layers", ["middle_block"])
        self.steps = config.get("steps", [1, 14, 27])
        self.phases = config.get("phases", ["edit"])
        self.branches = config.get("branches", ["source", "target"])
        self.kinds = config.get("kinds", ["attn1"])
        self.view = config.get("view", 0)
        if not isinstance(self.layers, list) or not self.layers or not all(isinstance(name, str) and name for name in self.layers):
            raise ValueError("layers must be a nonempty list of module-name substrings")
        if not isinstance(self.steps, list) or not self.steps or not all(type(step) is int and step > 0 for step in self.steps):
            raise ValueError("steps must contain positive, one-based prediction indices")
        if not isinstance(self.phases, list) or not self.phases or not set(self.phases) <= {"inversion", "reconstruction", "edit", "masked_edit"}:
            raise ValueError("Invalid attention phases")
        if not isinstance(self.branches, list) or not self.branches or not set(self.branches) <= {"source", "target"}:
            raise ValueError("branches must select source and/or target")
        if not isinstance(self.kinds, list) or not self.kinds or not set(self.kinds) <= {"attn1", "attn2_txt", "attn2_img"}:
            raise ValueError("Invalid attention kinds")
        if type(self.view) is not int or not 0 <= self.view < 5:
            raise ValueError("view must be 0..4; 4 means reference queries")
        self.selection = {key: config[key] for key in ("point", "box", "mask") if key in config}
        if len(self.selection) != 1:
            raise ValueError("Choose exactly one attention query selector: point, box or mask")
        if self.selection.get("mask") == "union":
            from tools.utils_union_masks import prepare_union_masks

            folder = prepare_union_masks(dataset, case, Path(source_paths[0]).parent)
            self.selection["mask"] = folder / f"mask_{self.view if self.view < 4 else 0:03d}.png"
        query_path = source_paths[self.view] if self.view < 4 else target_path or source_paths[0]
        with Image.open(query_path) as image:
            query_indices(32, **self.selection, image_size=image.size)
        self.sources = list(source_paths)
        self.target = target_path
        self.output = Path(output)
        self.phase = "inversion"
        self.counts = {}
        self.current = None
        self.modules = {}
        for name, module in model.named_modules():
            if module.__class__.__name__ == "MemoryEfficientCrossAttention" and any(layer in name for layer in self.layers):
                if name.endswith((".attn1", ".attn2")):
                    self.modules[id(module)] = name
                    module._attention_recorder = self
        if not self.modules:
            raise ValueError(f"No attention modules matched {self.layers}")
        self.output.mkdir(parents=True, exist_ok=True)
        manifest = dict(config=config, matched_modules=list(self.modules.values()),
                        query_direction="selected frame Q -> all frame K/V (attn1); condition K/V (attn2)",
                        image_warning="Rendered images are coordinate guides, not current-step predictions")
        (self.output / "config.json").write_text(json.dumps(manifest, indent=2) + "\n")

    def begin_prediction(self, timestep, branch):
        self.current = None
        if branch not in ("source", "target"):
            return
        counter = (self.phase, branch)
        self.counts[counter] = self.counts.get(counter, 0) + 1
        index = self.counts[counter]
        if self.phase in self.phases and branch in self.branches and index in self.steps:
            self.current = (index, int(timestep), branch)

    def __call__(self, module, q, k, path):
        if self.current is None:
            return
        name = self.modules[id(module)]
        kind = "attn2_img" if path == "image" else "attn1" if name.endswith(".attn1") else "attn2_txt"
        if kind not in self.kinds:
            return
        index, timestep, branch = self.current
        images = self.sources + [self.sources[0] if branch == "source" else self.target]
        stage = "inversion" if self.phase == "inversion" else "sampling"
        blending = self.phase == "masked_edit"
        label = f"stage={stage}, branch={branch}, phase={self.phase}, blend={blending}, step={index}, t={timestep}, {name}"
        folder = self.output / stage / branch
        if stage == "sampling":
            folder = folder / self.phase
        output = folder / f"step_{index:02d}_t{timestep:04d}" / f"{name}_{kind}.png"
        save_attention(q, k, kind=kind, heads=module.heads, images=images, view=self.view,
                       out=output, label=label, **self.selection)
        metadata_path = output.with_suffix(".json")
        metadata = json.loads(metadata_path.read_text())
        metadata.update(stage=stage, phase=self.phase, branch=branch, latent_blending=blending,
                        step=index, timestep=timestep, layer=name)
        if kind == "attn1":
            weights = np.asarray(metadata["weights"]).reshape(module.heads, 5, -1)
            metadata["attention_mass_per_frame"] = weights.sum(axis=-1).tolist()
        metadata_path.write_text(json.dumps(metadata, indent=2) + "\n")
