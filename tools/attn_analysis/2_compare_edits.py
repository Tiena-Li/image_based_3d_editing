"""Compare rendered GT, reconstructions and editing baselines."""
import argparse
from pathlib import Path

from PIL import Image, ImageDraw


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--case", required=True)
    args = parser.parse_args()
    base = Path("results") / args.dataset / args.case
    rows = [
        ("Source GT", "1_render_views/source/rgb"),
        ("Target GT", "1_render_views/target/rgb"),
        ("Union mask (white = edit)", "00_union_masks/mask"),
        ("01: SA round trip (CFG 1.6)", "01_4_source_roundtrip/sa/reconstruction"),
        ("02: DDIM reconstruction (CFG 1)", "02_1_target_pure_ddim_vs_sa/ddim/reconstruction"),
        ("02: DDIM edit", "02_1_target_pure_ddim_vs_sa/ddim/edited"),
        ("02: SA reconstruction (CFG 1)", "02_1_target_pure_ddim_vs_sa/sa/reconstruction"),
        ("02: Pure SA edit", "02_1_target_pure_ddim_vs_sa/sa/edited"),
        ("03: SA + union mask", "03_1_target_pure_sa_gt_mask/edited_masked"),
        ("Target-only SA from noise", "baseline_target_only_sa_from_noise/gen"),
    ]
    panel = Image.new("RGB", (1024, len(rows) * 280), "white")
    draw = ImageDraw.Draw(panel)
    for row, (label, prefix) in enumerate(rows):
        draw.text((4, row * 280 + 4), label, fill="black")
        for index in range(4):
            with Image.open(base / f"{prefix}_{index:03d}.png") as image:
                rgba = image.convert("RGBA")
                white = Image.new("RGBA", rgba.size, "white")
                white.alpha_composite(rgba)
                panel.paste(white.convert("RGB"), (index * 256, row * 280 + 24))
    output = base / "experiments_comparison.png"
    panel.save(output)
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
