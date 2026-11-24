"""Compact presentation panels for the two-case inversion notebook."""
import argparse
import json
from pathlib import Path

from PIL import Image, ImageChops, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]


def load_views(folder):
    images = []
    for i in range(4):
        with Image.open(folder / f"rgb_{i:03d}.png") as image:
            rgba = image.convert("RGBA")
            images.append(Image.alpha_composite(Image.new("RGBA", rgba.size, "white"), rgba).convert("RGB"))
    return images


def panel(rows, output, title, subtitle, reference=None):
    margin, label_width, tile_width, tile_height, gap = 24, 340, 310, 224, 6
    header, footer = 116, 52
    font = lambda size, bold=False: ImageFont.truetype("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf", size)
    images = [image for _, _, views in rows for image in views] + ([reference] if reference else [])
    boxes = []
    for image in images:
        diff = ImageChops.difference(image, Image.new("RGB", image.size, "white"))
        box = diff.convert("L").point(lambda value: 255 if value > 20 else 0).getbbox()
        if box:
            boxes.append(box)
    crop = (max(0, min(b[0] for b in boxes) - 6), max(0, min(b[1] for b in boxes) - 6),
            min(256, max(b[2] for b in boxes) + 6), min(256, max(b[3] for b in boxes) + 6))
    scale = min((tile_width - 12) / (crop[2] - crop[0]), (tile_height - 8) / (crop[3] - crop[1]))
    size = (round((crop[2] - crop[0]) * scale), round((crop[3] - crop[1]) * scale))
    width = 2 * margin + label_width + (5 if reference else 4) * tile_width
    height = header + len(rows) * (tile_height + gap) + footer
    canvas = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(canvas)
    draw.text((margin, 10), title, font=font(32, True), fill="#172033")
    draw.text((margin, 54), subtitle, font=font(20), fill="#536174")
    for i in range(4 + bool(reference)):
        label = f"View {i}" if i < 4 else "Target reference (View 0)"
        draw.text((margin + label_width + (i + .5) * tile_width, 99), label,
                  font=font(21, True), anchor="mm", fill="#536174")
    for row, (label, detail, views) in enumerate(rows):
        top = header + row * (tile_height + gap)
        draw.text((margin, top + tile_height // 2 - 26), label, font=font(27, True), fill="#172033")
        draw.text((margin, top + tile_height // 2 + 14), detail, font=font(17), fill="#536174")
        for i, image in enumerate(views + ([reference] if reference and row == 0 else [])):
            tile = image.crop(crop).resize(size, Image.Resampling.LANCZOS)
            canvas.paste(tile, (margin + label_width + i * tile_width + (tile_width - size[0]) // 2,
                                top + (tile_height - size[1]) // 2))
        draw.line((margin, top + tile_height + 3, width - margin, top + tile_height + 3), fill="#e4e8ee")
    draw.text((margin, height - 31), "ImageDream | Seed 42 | Azimuth 15/105/195/285 | Elevation 40 | Shared crop and scale",
              font=font(18), fill="#536174")
    if output is not None:
        canvas.save(output, dpi=(200, 200))
    return canvas


def render_case(dataset, case):
    base = ROOT / "results" / dataset / case
    run = base / "4view_notebook_no_text"
    settings = json.loads((run / "settings.json").read_text())
    if any(settings.get(key) for key in ("source_prompt", "target_prompt", "negative_prompt", "text_suffix")):
        raise ValueError("Presentation requires verified empty-text run settings")
    output = run / "presentation"
    output.mkdir(exist_ok=True)
    source = load_views(base / "1_render_views/source")
    target = load_views(base / "1_render_views/target")
    specs = [
        ("reconstruction", [("Source", "Original model", source),
         ("DDIM reconstruction", "100 steps | CFG 1", load_views(run / "ddim/source_roundtrip")),
         ("Edit-Friendly DDPM", "Reconstruction | 100 steps | CFG 1", load_views(run / "edit_friendly_ddpm/source_roundtrip"))],
         "Four-source inversion and roundtrip reconstruction", None),
        ("editing", [("Source", "Original model", source), ("Target GT", "Edited model | Evaluation only", target),
         ("DDIM editing", "1 target reference | 100 steps | CFG 1", load_views(run / "ddim/target_edit")),
         ("Edit-Friendly DDPM", "1 target reference | 100 steps | CFG 1", load_views(run / "edit_friendly_ddpm/target_edit"))],
         "Four source views + one target reference | No mask", target[0]),
        ("generation", [("Target GT", "Edited model | Evaluation only", target),
         ("DDIM generation", "Random noise | 200 steps | CFG 5", load_views(run / "ddim/target_only")),
         ("DDPM generation", "Random noise | 200 steps | CFG 5", load_views(run / "ddpm/target_only"))],
         "Target-only generation baseline | No inversion", target[0]),
    ]
    paths = []
    for name, rows, subtitle, reference in specs:
        path = output / f"{name}.png"
        panel(rows, path, case.replace("_", " ").capitalize(), subtitle, reference)
        paths.append(path)
        print(path)
    return paths


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="edithero")
    parser.add_argument("--case", nargs="+", default=["snowman_hat_removal", "car_leaf_replace"])
    args = parser.parse_args()
    for case in args.case:
        render_case(args.dataset, case)
