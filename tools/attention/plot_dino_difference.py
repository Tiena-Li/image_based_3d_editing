"""Compare aligned source0/target DINO patch features without PCA."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.image_utils import load_rgb

import argparse
import json
import numpy as np


def plot_difference(out):
    config = json.loads((out / "config.json").read_text())
    with np.load(out / "features.npz") as z:
        features = z["patch_features"]
        names = z["names"].tolist()
    source = features[names.index("source_0")].astype("float64")
    target = features[names.index("target_reference")].astype("float64")

    def normalize(x):
        return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)

    difference = np.clip(1 - (normalize(source) * normalize(target)).sum(-1), 0, 2)
    assert np.isfinite(difference).all()
    images = []
    for index in [0, 4]:
        images.append(np.asarray(load_rgb(config["input_paths"][index])))
    if images[0].shape != images[1].shape:
        raise ValueError("Source view 0 and target reference must have aligned image sizes")
    rgb = np.abs(images[0].astype(float) - images[1].astype(float)).mean(-1) / 255
    maximum = max(float(difference.max()), 1e-8)
    np.savez_compressed(out / "difference.npz", cosine_distance=difference, rgb_difference=rgb)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 5, figsize=(17, 4.7))
    axes[0].imshow(images[0])
    axes[0].set_title("Source view 0")
    axes[1].imshow(images[1])
    axes[1].set_title("Target reference")
    heat = axes[2].imshow(rgb, cmap="inferno", vmin=0, vmax=1)
    axes[2].set_title("RGB absolute difference")
    fig.colorbar(heat, ax=axes[2], fraction=0.046, pad=0.03)
    heat = axes[3].imshow(difference, cmap="inferno", vmin=0, vmax=maximum, interpolation="nearest")
    axes[3].set_title("DINO cosine distance (32x32)")
    fig.colorbar(heat, ax=axes[3], fraction=0.046, pad=0.03)
    axes[4].imshow(images[1])
    heat = axes[4].imshow(
        difference,
        extent=(-0.5, images[1].shape[1] - 0.5, images[1].shape[0] - 0.5, -0.5),
        cmap="inferno",
        vmin=0,
        vmax=maximum,
        alpha=0.7,
        interpolation="nearest",
    )
    axes[4].set_title("DINO difference overlay")
    fig.colorbar(heat, ax=axes[4], fraction=0.046, pad=0.03)
    for ax in axes:
        ax.axis("off")
    fig.suptitle(
        "Aligned source0 vs target | DINO difference = 1 - cosine similarity\nNo PCA, no mask, no threshold. DINO panels share 0-to-observed-max scale; RGB has a separate scale."
    )
    fig.tight_layout(rect=[0, 0, 1, 0.88])
    fig.savefig(out / "overview.png", dpi=170)
    plt.close(fig)
    config.pop("pca", None)
    config.pop("explained_variance_ratio", None)
    config["visualization"] = dict(
        method="Aligned source0 vs target patch cosine distance",
        display_range=[0, maximum],
        raw_range=[float(difference.min()), float(difference.max())],
        mean=float(difference.mean()),
        pca=False,
    )
    (out / "config.json").write_text(json.dumps(config, indent=2))
    print(json.dumps(config["visualization"], indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="Directory containing features.npz and config.json")
    args = parser.parse_args()
    plot_difference(args.out)
