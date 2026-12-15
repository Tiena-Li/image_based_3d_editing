"""Inspect folded ImageDream Q/K automatically or at debugger breakpoints."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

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
                   label="", chunk_size=32, query_weights=None):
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
    region_weights = np.ones(count, dtype=np.float32) if query_weights is None else np.asarray(query_weights, dtype=np.float32).reshape(-1)
    if region_weights.shape != (count,) or not np.isfinite(region_weights).all() or (region_weights < 0).any() or region_weights[indices].sum() <= 0:
        raise ValueError("Invalid soft query weights")
    global_indices = [index + view * count for index in indices] if spatial else indices
    totals = torch.zeros((heads, selected_k.shape[1]), device=q.device, dtype=torch.float32)
    for start in range(0, len(indices), chunk_size):
        queries = selected_q[:, global_indices[start:start + chunk_size]].float()
        scores = queries @ selected_k.float().transpose(-2, -1)
        fractions = torch.as_tensor(region_weights[indices[start:start + chunk_size]], device=q.device)
        totals += ((scores / math.sqrt(q.shape[-1])).softmax(dim=-1) * fractions[None, :, None]).sum(dim=1)
    weights = (totals / float(region_weights[indices].sum())).cpu()
    def guide(path, selected=False):
        image = _image(path)
        if not selected:
            return image
        mask = Image.fromarray(np.round(region_weights.reshape(side, side) * 110).astype(np.uint8)).resize(image.size, Image.Resampling.NEAREST)
        return Image.composite(Image.new("RGB", image.size, "lime"), image, mask)
    titles = ["View 0", "View 1", "View 2", "View 3", "Reference"]
    columns = 5 if spatial else 2
    rows = heads + 1 if spatial else heads
    fig, axes = plt.subplots(rows, columns, figsize=(3 * columns, 2.8 * rows), squeeze=False)
    if spatial:
        for frame, path in enumerate(images):
            axes[0, frame].imshow(guide(path, frame == view))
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
            axes[head, 0].imshow(guide(images[view], True))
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
                    label=label, weights=weights.tolist(), query_weights=region_weights[indices].tolist(), total_query_weight=float(region_weights[indices].sum()))
    output.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Saved {output.resolve()}")
    return weights


def grouped_query_indices(side, paths):
    """Resize first, then partition token masks; foreground excludes background."""
    def read(path, alpha=False):
        with Image.open(path) as image:
            plane = image.convert("RGBA").getchannel("A") if alpha else image.convert("L")
            return np.array(plane.resize((side, side), Image.Resampling.NEAREST)) > 127
    source, target = read(paths["source"]), read(paths["target"])
    foreground = read(paths["source_image"], True) | read(paths["target_image"], True)
    masks = dict(common=source & target, source_only=source & ~target,
                 target_only=target & ~source, unrelated=foreground & ~(source | target),
                 background=~(foreground | source | target))
    return {name: np.flatnonzero(mask).tolist() for name, mask in masks.items()}


def save_image_token_maps(q, k, heads, tokens, output, metadata):
    """Keep every query position; image-condition keys are not spatial patches."""
    count = q.shape[1]
    side = math.isqrt(count)
    if q.shape[0] != 5 * heads or side * side != count:
        raise ValueError("Expected five-frame folded image cross-attention")
    if any(type(token) is not int or not 0 <= token < k.shape[1] for token in tokens):
        raise ValueError("Image token index is outside conditioning sequence")
    scores = (q.float() @ k.float().transpose(-2, -1)) / math.sqrt(q.shape[-1])
    weights = scores.softmax(-1).reshape(5, heads, count, k.shape[1])
    maps = weights[:4, :, :, tokens].permute(3, 1, 0, 2).reshape(len(tokens), heads, 4, side, side).cpu()
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output.with_suffix(".npz"), maps=maps.numpy(), tokens=tokens)
    metadata.update(tokens=tokens, map_axes=["token", "head", "view", "y", "x"],
                    side=side, note="Softmax over all image-condition tokens; no head/query averaging")
    output.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n")


def regional_attention_means(queries, keys, regions, chunk_size=64):
    """Aggregate soft-region queries without materializing the full Q-by-K matrix."""
    masks = torch.as_tensor(np.stack(list(regions.values())).reshape(len(regions), -1), device=queries.device)
    totals = queries.new_zeros((len(regions), queries.shape[0], keys.shape[1]), dtype=torch.float32)
    for start in range(0, queries.shape[1], chunk_size):
        scores = queries[:, start:start + chunk_size].float() @ keys.float().transpose(-2, -1)
        attention = (scores / math.sqrt(queries.shape[-1])).softmax(-1)
        totals += torch.einsum("rq,hqk->rhk", masks[:, start:start + chunk_size], attention)
    mass = masks.sum(-1)
    return torch.where(mass[:, None, None] > 0, totals / mass[:, None, None], float("nan"))


def load_attention_config(path, mode=None):
    """Resolve one recording mode into the flat options saved with the cache."""
    data = json.loads(Path(path).read_text())
    selected = mode or data['mode']
    if selected not in data['modes']:
        raise ValueError(f"Unknown attention mode: {selected}; choose from {list(data['modes'])}")
    config = {**data['defaults'], **data['modes'][selected]}
    return {key: value for key, value in config.items() if value is not None}


class AttentionRecorder:
    def __init__(self, config_path, model, source_paths, target_path, output, *, dataset=None, case=None, mode=None):
        config = load_attention_config(config_path, mode)
        if 'query_groups' in config:
            config['query_groups'] = {key: path.format(dataset=dataset, case=case)
                                      for key, path in config['query_groups'].items()}
        allowed = {"layers", "steps", "phases", "branches", "kinds", "view", "point", "box", "mask", "query_groups", "image_tokens", "statistics_only", "record_values", "save_results"}
        if set(config) - allowed:
            raise ValueError(f"Unknown attention options: {sorted(set(config) - allowed)}")
        self.save_results = config.get("save_results", True)
        if type(self.save_results) is not bool:
            raise ValueError("save_results must be a boolean")
        self.layers = config.get("layers", ["middle_block"])
        self.steps = config.get("steps", [1, 14, 27])
        self.phases = config.get("phases", ["edit"])
        self.branches = config.get("branches", ["source", "target"])
        self.kinds = config.get("kinds", ["attn1"])
        self.image_tokens = config.get("image_tokens")
        self.record_values = config.get("record_values", False)
        self.statistics_only = config.get("statistics_only", False)
        if self.statistics_only and (not set(self.kinds) <= {"attn1", "attn2_img"} or "query_groups" not in config):
            raise ValueError("statistics_only requires grouped attn1/attn2_img recording")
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
        self.query_groups = config.get("query_groups")
        if self.query_groups is not None:
            if self.selection or set(self.query_groups) != {"source", "target", "source_image", "target_image"}:
                raise ValueError("query_groups requires source/target masks and source_image/target_image, without other selectors")
            for path in self.query_groups.values():
                if not Path(path).is_file():
                    raise ValueError(f"Missing grouped-query input: {path}")
        elif len(self.selection) != 1:
            raise ValueError("Choose exactly one attention query selector: point, box or mask")
        if self.selection.get("mask") == "union":
            from tools.rendering.utils import prepare_union_masks

            folder = prepare_union_masks(dataset, case, Path(source_paths[0]).parent)
            self.selection["mask"] = folder / f"mask_{self.view if self.view < 4 else 0:03d}.png"
        query_path = source_paths[self.view] if self.view < 4 else target_path or source_paths[0]
        if self.query_groups is None:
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

    def __call__(self, module, q, k, path, *, v=None, av=None):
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
        if kind == "attn2_img" and self.image_tokens is not None:
            save_image_token_maps(q, k, module.heads, self.image_tokens, output,
                                  dict(stage=stage, phase=self.phase, branch=branch, step=index,
                                       timestep=timestep, layer=name, images=[str(p) for p in images]))
            return
        if self.query_groups is not None:
            side = math.isqrt(q.shape[1] // 5 if kind == "attn1" else q.shape[1])
            regions = soft_query_regions(self.query_groups, side)
            groups = {key: np.flatnonzero(mask).tolist() for key, mask in regions.items()}
            summary = dict(side=side, resize="area", partition="256x256 alpha min/max", groups=groups,
                           counts={key: len(value) for key, value in groups.items()},
                           total_query_weights={key: float(mask.sum()) for key, mask in regions.items()})
            output.parent.mkdir(parents=True, exist_ok=True)
            if self.statistics_only:
                heads, count = module.heads, side * side
                if kind == "attn1":
                    queries = q[:, self.view * count:(self.view + 1) * count]
                    keys = k
                else:
                    queries = q.reshape(5, heads, count, -1)[self.view]
                    keys = k.reshape(5, heads, k.shape[1], -1)[self.view]
                if self.record_values:
                    if v is None or av is None:
                        raise ValueError("V/AV recording requires actual attention output")
                    if kind == "attn1":
                        values = v.reshape(heads, 5, count, -1).permute(1, 2, 0, 3).flatten(2)
                        outputs = av[:, self.view * count:(self.view + 1) * count].permute(1, 0, 2).flatten(1)
                    else:
                        values = v.reshape(5, heads, k.shape[1], -1)[self.view].permute(1, 0, 2).flatten(1)
                        outputs = av.reshape(5, heads, count, -1)[self.view].permute(1, 0, 2).flatten(1)
                    np.savez_compressed(output.with_name(output.stem + "_features.npz"),
                                        v=values.detach().float().cpu().numpy(),
                                        av=outputs.detach().float().cpu().numpy(),
                                        regions=np.stack(list(regions.values())))
                means = regional_attention_means(queries, keys, regions)
                np.savez_compressed(output.with_suffix(".npz"), weights=means.cpu().numpy(),
                                    groups=list(groups), counts=[len(v) for v in groups.values()], total_query_weights=[float(m.sum()) for m in regions.values()])
                summary.update(stage=stage, phase=self.phase, branch=branch, step=index,
                               timestep=timestep, layer=name, heads=heads,
                               axes=["region", "head", "joint_spatial_key" if kind == "attn1" else "image_token"],
                               kind=kind)
                output.with_suffix(".json").write_text(json.dumps(summary, indent=2) + "\n")
                return
            (output.parent / "query_groups.json").write_text(json.dumps(summary, indent=2) + "\n")
            for group, indices in groups.items():
                if not indices:
                    continue
                group_output = output.parent / group / output.name
                save_attention(q, k, kind=kind, heads=module.heads, images=images, view=self.view,
                               indices=indices, query_weights=regions[group], out=group_output, label=f"{label}, group={group} | soft area-weighted")
                path = group_output.with_suffix(".json")
                metadata = json.loads(path.read_text())
                metadata.update(stage=stage, phase=self.phase, branch=branch, latent_blending=blending,
                                step=index, timestep=timestep, layer=name, query_group=group, resize="area", partition="256x256 alpha min/max")
                if kind == "attn1":
                    metadata["attention_mass_per_frame"] = np.asarray(metadata["weights"]).reshape(module.heads, 5, -1).sum(-1).tolist()
                path.write_text(json.dumps(metadata, indent=2) + "\n")
            return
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


# ---- Soft query regions shared with part-mask rendering ----
def soft_query_regions(paths, side=256):
    import torch.nn.functional as F

    def read(path, alpha=False):
        with Image.open(path) as image:
            plane = image.convert('RGBA').getchannel('A') if alpha else image.convert('L')
            if plane.size != (256, 256):
                raise ValueError(f'Expected aligned 256x256 input: {path}')
            return np.asarray(plane, dtype=np.float32) / 255
    (source, target) = (read(paths['source']), read(paths['target']))
    edit = np.maximum(source, target)
    foreground = np.maximum.reduce([read(paths['source_image'], True), read(paths['target_image'], True), edit])
    regions = dict(common=np.minimum(source, target), source_only=np.maximum(source - target, 0), target_only=np.maximum(target - source, 0), unrelated=foreground - edit, background=1 - foreground)
    values = torch.from_numpy(np.stack(list(regions.values())))[None]
    resized = F.interpolate(values, size=(side, side), mode='area')[0].numpy()
    return dict(zip(regions, resized))
# ---- RGB helpers for image comparisons ----
def read_rgb(path):
    with Image.open(path) as image:
        return np.asarray(image.convert('RGB'), dtype=np.float32) / 255
