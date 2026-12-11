"""Extract DINOv2 patch features for four source inputs and target reference."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from tools.utils import load_rgb

import argparse
import hashlib
import json
import numpy as np
import torch
from PIL import Image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", default="plane_nose_replace")
    parser.add_argument("--code", type=Path, required=True, help="Local DINOv2 repository")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Local ViT-S/14 weights")
    opts = parser.parse_args()
    if Path(opts.case).name != opts.case or opts.case in {".", ".."}:
        parser.error("Use a case directory name")
    base = Path(__file__).resolve().parents[3] / "results/edithero" / opts.case
    out = base / "05_07_dino_features"
    out.mkdir(parents=True, exist_ok=True)
    code = opts.code.expanduser().resolve()
    checkpoint = opts.checkpoint.expanduser().resolve()
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    model = torch.hub.load(str(code), "dinov2_vits14", source="local", pretrained=False)
    model.load_state_dict(
        torch.load(checkpoint, map_location="cpu", weights_only=True), strict=True
    )
    model = model.cuda().eval()
    paths = [base / f"1_render_views/source/rgb_{i:03d}.png" for i in range(4)] + [
        base / "1_render_views/target/rgb_000.png"
    ]
    names = [f"source_{i}" for i in range(4)] + ["target_reference"]
    tensors = []
    for path in paths:
        image = load_rgb(path)
        resized = image.resize((448, 448), Image.Resampling.BICUBIC)
        tensors.append(torch.tensor(np.asarray(resized).copy()).permute(2, 0, 1).float() / 255)
    batch = torch.stack(tensors).cuda()
    mean = torch.tensor([0.485, 0.456, 0.406], device="cuda")[None, :, None, None]
    std = torch.tensor([0.229, 0.224, 0.225], device="cuda")[None, :, None, None]
    with torch.inference_mode():
        features = (
            model.forward_features((batch - mean) / std)["x_norm_patchtokens"]
            .cpu()
            .numpy()
            .reshape(5, 32, 32, 384)
        )
    assert np.isfinite(features).all()
    np.savez_compressed(out / "features.npz", patch_features=features, names=names)
    config = dict(
        model="dinov2_vits14",
        checkpoint=str(checkpoint),
        sha256=digest,
        code=str(code),
        input_paths=[str(p.resolve()) for p in paths],
        input_size=448,
        feature_shape=list(features.shape),
        feature_key="x_norm_patchtokens",
        scope="Feature extraction/visualization only; no masks, matching, diffusion or generation",
    )
    (out / "config.json").write_text(json.dumps(config, indent=2))
    from importlib import import_module
    plot_difference = import_module('tools.attn_control_related.extract_dino_features.1_plot_dino_difference').plot_difference

    plot_difference(out)
    print(json.dumps(config, indent=2))


if __name__ == "__main__":
    main()
