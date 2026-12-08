"""Run from the repository root: python tools/pipeline/4_generate_and_invert.py ref.png 'a toy robot'"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import argparse
import importlib.util
import os
from pathlib import Path
import sys


def locate_imagedream():
    explicit = os.environ.get("IMAGEDREAM_ROOT")
    if explicit:
        root = Path(explicit).expanduser().resolve()
        if not (root / "imagedream" / "camera_utils.py").is_file():
            raise SystemExit("IMAGEDREAM_ROOT must contain imagedream/camera_utils.py")
        sys.path.insert(0, str(root))
        return
    if importlib.util.find_spec("imagedream") is not None:
        return
    for parent in Path(__file__).resolve().parents:
        for relative in (".", "extern/ImageDream", "ImageDream/extern/ImageDream",
                         "third_party/ImageDream/extern/ImageDream",
                         "external/ImageDream/extern/ImageDream"):
            root = parent / relative
            if (root / "imagedream" / "camera_utils.py").is_file():
                sys.path.insert(0, str(root))
                return
    raise SystemExit(
        "ImageDream package not found. Set IMAGEDREAM_ROOT to the directory "
        "containing imagedream/camera_utils.py (usually ImageDream/extern/ImageDream)."
    )


locate_imagedream()

import numpy as np
import torch
from PIL import Image
from edit_2d.ddim_inversion import ImageDreamDDIMInversion

from imagedream.camera_utils import get_camera
from imagedream.model_zoo import build_model
from imagedream.ldm.models.diffusion.ddim import DDIMSampler



@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("image")
    parser.add_argument("prompt", help="Short description of the reference")
    parser.add_argument("--out", default="generated-inversion")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(42)

    model = build_model("sd-v2.1-base-4view-ipmv").cuda().eval()
    model.device = "cuda"

    # White background for transparency; the object should be centered.
    rgba = Image.open(args.image).convert("RGBA")
    image = Image.alpha_composite(
        Image.new("RGBA", rgba.size, "white"), rgba
    ).convert("RGB").resize((256, 256), Image.Resampling.LANCZOS)
    pixels = torch.from_numpy(np.array(image).astype("float32") / 127.5 - 1)
    pixels = pixels.permute(2, 0, 1)[None].cuda()
    reference_z = model.encode_first_stage(pixels).mode() * model.scale_factor
    ip = model.get_learned_image_conditioning(image).repeat(5, 1, 1)
    camera = get_camera(4, elevation=5, extra_view=True).cuda()

    cond = dict(
        context=model.get_learned_conditioning([args.prompt]).repeat(5, 1, 1),
        camera=camera, num_frames=5, ip=ip, ip_img=reference_z,
    )
    uncond = dict(
        context=model.get_learned_conditioning([""]).repeat(5, 1, 1),
        camera=camera, num_frames=5,
        ip=torch.zeros_like(ip), ip_img=torch.zeros_like(reference_z),
    )
    guidance = 5.0

    # 1. Official ImageDream DDIM generation: four views + reference slot.
    samples, _ = DDIMSampler(model).sample(
        S=50, batch_size=5, shape=[4, 32, 32],
        conditioning=cond, unconditional_conditioning=uncond,
        unconditional_guidance_scale=guidance, eta=0.0, verbose=False,
    )
    z0 = samples[:4].clone()

    def save_views(z, prefix):
        rgb = ((model.decode_first_stage(z).clamp(-1, 1) + 1) * 127.5)
        rgb = rgb.round().byte().permute(0, 2, 3, 1).cpu().numpy()
        for i, view in enumerate(rgb):
            Image.fromarray(view).save(out / f"{prefix}_{i}.png")
        Image.fromarray(np.concatenate(list(rgb), axis=1)).save(out / f"{prefix}.png")

    save_views(z0, "views")

    # 2. Approximate inversion of the generated latents; no extra VAE encode.
    inverter = ImageDreamDDIMInversion(model, steps=100)
    zT, _ = inverter.invert(z0, cond, uncond, guidance=guidance)
    cpu = lambda c: {k: v.cpu() if torch.is_tensor(v) else v for k, v in c.items()}
    torch.save(dict(z0=z0.cpu(), zT=zT.cpu(), cond=cpu(cond), uncond=cpu(uncond),
                    guidance=guidance, timesteps=inverter.timesteps,
                    clean_endpoint_alpha=1.0), out / "inversion.pt")

    # 3. Check inversion using its matching DDIM grid, not the generation grid.
    restored = inverter.reconstruct(zT, cond, uncond, guidance=guidance)
    save_views(restored, "reconstructed")
    print("Latent MSE:", (restored - z0).square().mean().item())
    print("Saved to:", out.resolve())


if __name__ == "__main__":
    main()
