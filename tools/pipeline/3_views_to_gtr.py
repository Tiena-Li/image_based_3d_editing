"""
Convert generated views (gen_000..003, 1_render_views imagedream order, opaque background) into GTR input:
upsample, build alpha, and write matching cam_*.txt.

Alpha:
  default:              rembg on the whole view
  --orig_dir/--mask_dir: outside the edit mask, copy the original render (RGBA) as is;
                         inside, foreground = pixels whose color differs from the generation background
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import importlib
import sys
from pathlib import Path

import click
import numpy as np
import rembg
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "snap_gtr" / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from prepare_mv import pad_and_remove_background, prepare_cameras  # noqa: E402
PRESETS = importlib.import_module("tools.pipeline.1_render_views").PRESETS  # module name starts with a digit


def composite_with_original(gen, orig_file, mask_file, res, bg, thr):
    orig = np.array(Image.open(orig_file).convert("RGBA").resize((res, res), Image.LANCZOS))
    mask = np.array(Image.open(mask_file).convert("L").resize((res, res), Image.NEAREST)) > 127
    gen = np.array(gen)
    foreground = np.abs(gen.astype(np.float32) - bg).max(-1) > thr
    rgba = orig.copy()
    rgba[mask, :3] = gen[mask]
    rgba[mask, 3] = np.where(foreground[mask], 255, 0)
    return Image.fromarray(rgba, mode="RGBA")


@click.command()
@click.option("--in_dir", type=str, required=True, help="Dir with gen_000.png .. in 1_render_views order")
@click.option("--out_dir", type=str, required=True)
@click.option("--orig_dir", type=str, default=None, help="Original renders rgb_*.png (RGBA), same order")
@click.option("--mask_dir", type=str, default=None, help="Edit masks mask_*.png (white = edit), same order")
@click.option("--bg", type=int, default=128, help="Background gray used during generation")
@click.option("--thr", type=float, default=30.0, help="Foreground threshold on max |rgb - bg| inside the mask")
@click.option("--preset", type=click.Choice(list(PRESETS)), default="imagedream")
@click.option("--res", type=int, default=512, help="GTR input resolution (256 inputs reconstruct washed-out colors)")
@click.option("--fov", type=float, default=30.0)
@click.option("--radius", type=float, default=4.0)
def main(in_dir, out_dir, orig_dir, mask_dir, bg, thr, preset, res, fov, radius):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    elevation, azimuth = PRESETS[preset]["elevation"], PRESETS[preset]["azimuth"]
    use_orig = orig_dir is not None and mask_dir is not None
    session = None if use_orig else rembg.new_session()
    for i in range(len(azimuth)):
        view = Image.open(Path(in_dir) / f"gen_{i:03d}.png").convert("RGB").resize((res, res), Image.LANCZOS)
        if use_orig:
            view = composite_with_original(
                view, Path(orig_dir) / f"rgb_{i:03d}.png", Path(mask_dir) / f"mask_{i:03d}.png", res, bg, thr)
        else:
            view = pad_and_remove_background(view, int(res * 0.15), session)
        view.save(out_dir / f"rgb_{i:03d}.png")
    prepare_cameras(
        str(out_dir), fov, (res, res),
        theta_list=[90 - e for e in elevation],
        phi_list=[90 - a for a in azimuth],
        radius_list=[radius] * len(azimuth),
    )
    print(f"Saved GTR input to {out_dir}")


if __name__ == "__main__":
    main()
