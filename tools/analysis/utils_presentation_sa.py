"""Build compact SA-only presentation panels from saved experiment images."""

import argparse
import json
from pathlib import Path

from PIL import Image, ImageChops, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
ROWS = [
    ("Source", "Original model", "1_render_views/source/rgb"),
    ("Target GT", "Edited model", "1_render_views/target/rgb"),
    ("Union mask", "White = editable", "00_union_masks/mask"),
    ("SA reconstruction", "Source condition | CFG 1.6", "01_4_source_roundtrip/sa/reconstruction"),
    ("02 / Reconstruction", "Source condition | CFG 1", "02_1_target_pure_ddim_vs_sa/sa/reconstruction"),
    ("02 / Pure SA", "1 target reference | No mask", "02_1_target_pure_ddim_vs_sa/sa/edited"),
    ("03 / SA + mask", "Union-mask latent blending", "03_1_target_pure_sa_gt_mask/edited_masked"),
    ("Target-only SA", "Random noise | No source", "baseline_target_only_sa_from_noise/gen"),
    ("VAE reconstruction", "Encode / decode only", "01_4_source_roundtrip/sa/vae_baseline"),
]


def load(path):
    with Image.open(path) as image:
        rgba = image.convert("RGBA")
        if rgba.size != (256, 256):
            raise ValueError(f"Expected 256x256 image: {path}")
        return Image.alpha_composite(Image.new("RGBA", rgba.size, "white"), rgba).convert("RGB")


def font(size, bold=False):
    return ImageFont.truetype("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf", size)


def panel(images, crop, selected, title, subtitle, output, footer_text=None):
    margin, label_width, tile_width, tile_height, gap = 24, 340, 310, 224, 6
    header, footer = 116, 52
    side_reference = 1 in selected and len(images[1]) == 1
    if side_reference:
        selected = [index for index in selected if index != 1]
    width = margin * 2 + label_width + (5 if side_reference else 4) * tile_width
    height = header + len(selected) * (tile_height + gap) + footer
    canvas = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(canvas)
    draw.text((margin, 10), title, font=font(32, True), fill="#172033")
    draw.text((margin, 54), subtitle, font=font(20), fill="#536174")
    for view in range(4):
        center = margin + label_width + (view + 0.5) * tile_width
        draw.text((center, 99), f"View {view}", font=font(21, True), anchor="mm", fill="#536174")
    if side_reference:
        center = margin + label_width + 4.5 * tile_width
        draw.text((center, 99), "Target reference (View 0)", font=font(21, True), anchor="mm", fill="#536174")
    scale = min((tile_width - 12) / (crop[2] - crop[0]), (tile_height - 8) / (crop[3] - crop[1]))
    size = (round((crop[2] - crop[0]) * scale), round((crop[3] - crop[1]) * scale))
    for row, index in enumerate(selected):
        label, detail, _ = ROWS[index]
        if index == 1 and len(images[index]) == 1:
            label, detail = "Target reference", "Only View 0 is provided"
        top = header + row * (tile_height + gap)
        draw.text((margin, top + tile_height // 2 - 26), label, font=font(27, True), fill="#172033")
        draw.text((margin, top + tile_height // 2 + 14), detail, font=font(17), fill="#536174")
        for view, image in enumerate(images[index]):
            tile = image.crop(crop).resize(size, Image.Resampling.LANCZOS)
            canvas.paste(tile, (margin + label_width + view * tile_width + (tile_width - size[0]) // 2,
                                top + (tile_height - size[1]) // 2))
        if side_reference and index == 0:
            tile = images[1][0].crop(crop).resize(size, Image.Resampling.LANCZOS)
            canvas.paste(tile, (margin + label_width + 4 * tile_width + (tile_width - size[0]) // 2,
                                top + (tile_height - size[1]) // 2))
        draw.line((margin, top + tile_height + 3, width - margin, top + tile_height + 3), fill="#e4e8ee")
    draw.text((margin, height - 31),
              footer_text or "ImageDream | SA: 27 steps, seed 42 | Target reference: View 0 | Shared crop and scale",
              font=font(18), fill="#536174")
    canvas.save(output, dpi=(200, 200))
    print(f"Saved {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="edithero")
    parser.add_argument("--case", default="car_leaf_replace")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--reconstruction-only", action="store_true", help="Show Source / VAE / SA reconstruction only.")
    mode.add_argument("--editing-only", action="store_true", help="Show four source views / one target reference / Pure SA.")
    parser.add_argument("--with-mask", action="store_true", help="Add SA + mask to the editing panel.")
    args = parser.parse_args()
    if args.with_mask and not args.editing_only:
        parser.error("--with-mask requires --editing-only")
    if any(Path(name).name != name or name in (".", "..") for name in (args.dataset, args.case)):
        parser.error("Use dataset and case directory names, not paths")
    base = ROOT / "results" / args.dataset / args.case
    selected = [0, 8, 3] if args.reconstruction_only else [0, 1, 5] if args.editing_only else list(range(8))
    if args.with_mask:
        selected.append(6)
    images = {index: [load(base / f"{ROWS[index][2]}_{view:03d}.png")
                      for view in range(1 if args.editing_only and index == 1 else 4)]
              for index in selected}
    bounds = []
    for index, row in images.items():
        if index == 2:
            continue
        for image in row:
            channels = image.split()
            foreground = ImageChops.darker(ImageChops.darker(channels[0], channels[1]), channels[2])
            bounds.append(foreground.point(lambda value: 255 if value < 235 else 0).getbbox())
    bounds = [box for box in bounds if box is not None]
    if not bounds:
        parser.error("No foreground found in the saved results")
    crop = (max(0, min(box[0] for box in bounds) - 6), max(0, min(box[1] for box in bounds) - 6),
            min(256, max(box[2] for box in bounds) + 6), min(256, max(box[3] for box in bounds) + 6))
    output = base / "presentation"
    output.mkdir(exist_ok=True)
    title = args.case.replace("_", " ").capitalize()
    if args.reconstruction_only:
        panel(images, crop, selected, title, "Four source views | VAE baseline vs. SA round-trip reconstruction",
              output / "sa_reconstruction.png",
              "ImageDream | SA: 27 steps, seed 42, CFG 1.6 | Source condition only | No target or mask")
    elif args.editing_only:
        subtitle = ("Four source views + one target reference | Pure SA vs. union-mask blending" if args.with_mask else
                    "Four source views + one target reference | Pure SA editing (no mask)")
        panel(images, crop, selected, title, subtitle,
              output / ("sa_editing_with_mask.png" if args.with_mask else "sa_editing.png"))
    else:
        panel(images, crop, selected, title,
          "SA inversion and editing | Complete comparison (DDIM omitted)", output / "sa_overview.png")
        panel(images, crop, [0, 1, 5, 6], title,
          "Four source views + one edited reference | Pure SA vs. union-mask blending", output / "sa_main.png")
    layout_name = ("reconstruction_layout.json" if args.reconstruction_only else
                   "editing_with_mask_layout.json" if args.with_mask else
                   "editing_layout.json" if args.editing_only else "layout.json")
    (output / layout_name).write_text(json.dumps({
        "shared_crop_xyxy": crop, "input_size": [256, 256],
        "source_prefixes": [ROWS[index][2] for index in selected],
        "note": "Identical crop and scale for every method/view; no alignment, reordering or image retouching. "
                "04 is omitted because it repeats 03 with diagnostic exports only.",
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
