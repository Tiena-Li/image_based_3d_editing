"""
ImageDream (pixel mode) multi-view generation with optional masked inpainting.

Known views (renders of the source mesh) are blended into the latent at every DDIM step
outside the edit mask (LDM `mask` / `x0` in DDIMSampler.sample), so only masked regions are generated.
Without --mask_dir this is plain ImageDream generation (used to check the view order).
"""
import sys
from pathlib import Path

import click
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
IMAGEDREAM_ROOT = ROOT / "ImageDream" / "extern" / "ImageDream"
sys.path.insert(0, str(IMAGEDREAM_ROOT))

from imagedream.camera_utils import get_camera  # noqa: E402
from imagedream.ldm.models.diffusion.ddim import DDIMSampler  # noqa: E402
from imagedream.ldm.util import set_seed  # noqa: E402
from imagedream.model_zoo import build_model  # noqa: E402

NEG_TEXT = "uniform low no texture ugly, boring, bad anatomy, blurry, pixelated,  obscure, unnatural colors, poor lighting, dull, and unclear."
SIZE = 256


def load_rgb(path, bg):
    """RGBA -> RGB on a solid background, as float tensor in [-1, 1], shape (3, SIZE, SIZE)"""
    im = Image.open(path).convert("RGBA").resize((SIZE, SIZE), Image.LANCZOS)
    rgba = np.array(im).astype(np.float32) / 255.0
    rgb = rgba[..., :3] * rgba[..., 3:] + bg / 255.0 * (1 - rgba[..., 3:])
    return torch.from_numpy(rgb).permute(2, 0, 1) * 2 - 1, Image.fromarray((rgb * 255).astype(np.uint8))


def load_edit_mask(path):
    """Edit mask (white = edit) -> latent-resolution keep mask (1 = keep x0); any edited pixel marks its latent cell"""
    m = torch.from_numpy(np.array(Image.open(path).convert("L").resize((SIZE, SIZE), Image.NEAREST)) > 127).float()
    m = F.max_pool2d(m[None, None], kernel_size=8)[0]  # (1, 32, 32)
    return 1.0 - m


@click.command()
@click.option("--ref", type=str, required=True, help="Reference RGBA image (image prompt)")
@click.option("--text", type=str, required=True)
@click.option("--out_dir", type=str, required=True)
@click.option("--views_dir", type=str, default=None, help="Known views rgb_000..003 in 1_render_views imagedream order (needed with --mask_dir)")
@click.option("--mask_dir", type=str, default=None, help="Edit masks mask_000..003 (white = edit), same order as views")
@click.option("--order", type=str, default="0,1,2,3", help="1_render_views index used for each ImageDream frame")
@click.option("--seed", type=int, default=23)
@click.option("--steps", type=int, default=50)
@click.option("--scale", type=float, default=5.0)
@click.option("--bg", type=int, default=255, help="Background gray level for ref and known views")
@click.option("--ckpt_path", type=str, default=str(IMAGEDREAM_ROOT / "release_models/ImageDream/sd-v2.1-base-4view-ipmv.pt"))
@click.option("--config_path", type=str, default=str(IMAGEDREAM_ROOT / "imagedream/configs/sd_v2_base_ipmv.yaml"))
def main(ref, text, out_dir, views_dir, mask_dir, order, seed, steps, scale, bg, ckpt_path, config_path):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    order = [int(x) for x in order.split(",")]
    num_views = len(order)
    num_frames = num_views + 1  # last frame is the pixel-conditioned reference
    device = "cuda"
    set_seed(seed)

    model = build_model("sd-v2.1-base-4view-ipmv", config_path=config_path, ckpt_path=ckpt_path)
    model.device = device
    model.to(device)
    model.eval()
    sampler = DDIMSampler(model)

    ref_tensor, ref_pil = load_rgb(ref, bg)
    camera = get_camera(num_views, elevation=5, azimuth_start=0, azimuth_span=360, extra_view=True).to(device)

    with torch.no_grad(), torch.autocast(device_type=device, dtype=torch.float32):
        uc = model.get_learned_conditioning([NEG_TEXT]).to(device)
        c = model.get_learned_conditioning([text + ", 3d asset"]).to(device)
        ip_embed = model.get_learned_image_conditioning(ref_pil).to(device)
        ip_img = model.get_first_stage_encoding(model.encode_first_stage(ref_tensor[None].to(device)))
        cond = {"context": c.repeat(num_frames, 1, 1), "camera": camera, "num_frames": num_frames,
                "ip": ip_embed.repeat(num_frames, 1, 1), "ip_img": ip_img}
        uncond = {"context": uc.repeat(num_frames, 1, 1), "camera": camera, "num_frames": num_frames,
                  "ip": torch.zeros_like(cond["ip"]), "ip_img": torch.zeros_like(ip_img)}

        x0, keep = None, None
        if mask_dir is not None:
            assert views_dir is not None, "--mask_dir needs --views_dir"
            views = torch.stack([load_rgb(Path(views_dir) / f"rgb_{i:03d}.png", bg)[0] for i in order] + [ref_tensor])
            x0 = model.get_first_stage_encoding(model.encode_first_stage(views.to(device)))
            masks = [load_edit_mask(Path(mask_dir) / f"mask_{i:03d}.png") for i in order]
            keep = torch.stack(masks + [torch.ones_like(masks[0])]).to(device)  # (num_frames, 1, 32, 32)

        samples, _ = sampler.sample(
            S=steps, conditioning=cond, batch_size=num_frames, shape=[4, SIZE // 8, SIZE // 8],
            verbose=False, unconditional_guidance_scale=scale, unconditional_conditioning=uncond,
            eta=0.0, x_T=None, mask=keep, x0=x0,
        )
        out = model.decode_first_stage(samples)
        out = ((out.clamp(-1, 1) + 1) / 2 * 255).permute(0, 2, 3, 1).cpu().numpy().astype(np.uint8)

    for frame, view_idx in enumerate(order):
        Image.fromarray(out[frame]).save(out_dir / f"gen_{view_idx:03d}.png")
    Image.fromarray(np.concatenate(list(out[:num_views]), 1)).save(out_dir / "frames.png")
    print(f"Saved {num_views} views to {out_dir} (frame order -> view index {order})")


if __name__ == "__main__":
    main()
