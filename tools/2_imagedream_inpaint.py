"""Generate four ImageDream views, optionally preserving regions of the source views."""
import sys
import json
import time
from pathlib import Path

import click
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms as T

ROOT = Path(__file__).resolve().parent.parent
IMAGEDREAM_ROOT = ROOT / "ImageDream" / "extern" / "ImageDream"
sys.path.insert(0, str(IMAGEDREAM_ROOT))

from imagedream.camera_utils import get_camera  # noqa: E402
from imagedream.ldm.models.diffusion.ddim import DDIMSampler  # noqa: E402
from imagedream.ldm.util import set_seed  # noqa: E402
from imagedream.ldm.util import add_random_background  # noqa: E402
from imagedream.model_zoo import build_model  # noqa: E402

NEG_TEXT = "uniform low no texture ugly, boring, bad anatomy, blurry, pixelated,  obscure, unnatural colors, poor lighting, dull, and unclear."
SIZE = 256
NUM_VIEWS = 4
MODEL_NAME = "sd-v2.1-base-4view-ipmv"
CONFIG_PATH = IMAGEDREAM_ROOT / "imagedream/configs/sd_v2_base_ipmv.yaml"
CKPT_PATH = IMAGEDREAM_ROOT / "release_models/ImageDream" / f"{MODEL_NAME}.pt"
IMAGE_TRANSFORM = T.Compose([
    T.Resize((SIZE, SIZE)),
    T.ToTensor(),
    T.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
])


def load_rgb(path):
    """Keep the demo's CLIP/VAE preprocessing, but fix the background to white."""
    image = add_random_background(Image.open(path).convert("RGBA"), bg_color=255)
    return IMAGE_TRANSFORM(image), image


def load_edit_mask(path):
    """Edit mask (white = edit) -> latent-resolution keep mask (1 = keep x0); any edited pixel marks its latent cell"""
    m = torch.from_numpy(np.array(Image.open(path).convert("L").resize((SIZE, SIZE), Image.NEAREST)) > 127).float()
    m = F.max_pool2d(m[None, None], kernel_size=8)[0]  # (1, 32, 32)
    return 1.0 - m


@click.command()
@click.option("--dataset", type=click.Choice(["edithero", "realworld", "imagedream"]), required=True)
@click.option("--case", "case_name", required=True)
@click.option("--ref_source", type=click.Choice(["own_render", "default_dataset"]), default="own_render", show_default=True)
@click.option("--text", type=str, required=True)
@click.option("--camera_elev", type=float, default=40.0, show_default=True)
@click.option("--name", default="view0_w_text", show_default=True, help="Output subdirectory under 2_imagedream")
@click.option("--views_dir", type=click.Path(path_type=Path), help="Source views rgb_000..003 for masked editing")
@click.option("--mask_dir", type=click.Path(path_type=Path), help="Edit masks mask_000..003 (white = edit)")
def main(dataset, case_name, ref_source, text, camera_elev, name, views_dir, mask_dir):
    started = time.perf_counter()
    if Path(case_name).name != case_name or case_name == "..":
        raise click.BadParameter("use a case directory name, not a path", param_hint="--case")
    if Path(name).name != name or name == "..":
        raise click.BadParameter("use a directory name, not a path", param_hint="--name")
    if (views_dir is None) != (mask_dir is None):
        raise click.UsageError("Pass --views_dir and --mask_dir together, or omit both.")
    case_dir = Path("results") / dataset / case_name
    ref = (case_dir / "1_render_views/target/rgb_000.png" if ref_source == "own_render"
           else Path("data") / dataset / case_name / "target_views/view0_cond.png")
    if dataset in ("realworld", "imagedream"):
        ref = Path("data") / dataset / f"{case_name}.png"
    if not ref.is_file():
        raise click.ClickException(f"Reference image not found: {ref}")
    out_dir = case_dir / "2_imagedream" / name
    out_dir.mkdir(parents=True, exist_ok=True)
    num_frames = NUM_VIEWS + 1  # The last frame holds the reference, not an output view.
    device = "cuda"
    set_seed(23)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    load_started = time.perf_counter()

    model = build_model(MODEL_NAME, config_path=CONFIG_PATH, ckpt_path=CKPT_PATH)
    model.device = device
    model.to(device).eval()
    sampler = DDIMSampler(model)
    torch.cuda.synchronize()
    load_seconds = time.perf_counter() - load_started
    inference_started = time.perf_counter()
    uc = model.get_learned_conditioning([NEG_TEXT]).to(device)

    ref_tensor, ref_pil = load_rgb(ref) # ref_tensor for VAE encoding, ref_pil for ImageDream conditioning
    camera = get_camera(NUM_VIEWS, elevation=camera_elev, azimuth_start=15, azimuth_span=360, extra_view=True).to(device)

    with torch.no_grad(), torch.autocast(device_type=device, dtype=torch.float32):
        c = model.get_learned_conditioning([text + ", 3d asset"]).to(device) # text condition embedding
        ip_embed = model.get_learned_image_conditioning(ref_pil).to(device) # ip=image prompt, image condition embedding
        ip_img = model.get_first_stage_encoding(model.encode_first_stage(ref_tensor[None].to(device))) # use VAE to get ref image latent [1, 4, 32, 32], `encode_first_stage` get mean and var, `get_first_stage_encoding` sample from the distrubition
        cond = {"context": c.repeat(num_frames, 1, 1), "camera": camera, "num_frames": num_frames,
                "ip": ip_embed.repeat(num_frames, 1, 1), "ip_img": ip_img}
        uncond = {"context": uc.repeat(num_frames, 1, 1), "camera": camera, "num_frames": num_frames,
                  "ip": torch.zeros_like(cond["ip"]), "ip_img": torch.zeros_like(ip_img)}

        x0, keep = None, None
        if mask_dir is not None:
            source_views = [load_rgb(views_dir / f"rgb_{index:03d}.png")[0] for index in range(NUM_VIEWS)]
            views = torch.stack(source_views + [ref_tensor])
            x0 = model.get_first_stage_encoding(model.encode_first_stage(views.to(device)))
            masks = [load_edit_mask(mask_dir / f"mask_{index:03d}.png") for index in range(NUM_VIEWS)]
            keep = torch.stack(masks + [torch.ones_like(masks[0])]).to(device)

        samples, _ = sampler.sample(
            S=50, conditioning=cond, batch_size=num_frames, shape=[4, SIZE // 8, SIZE // 8],
            verbose=False, unconditional_guidance_scale=5.0, unconditional_conditioning=uncond,
            eta=0.0, x_T=None, mask=keep, x0=x0,
        )
        out = model.decode_first_stage(samples)
        out = (255 * ((out + 1) / 2).clamp(0, 1).permute(0, 2, 3, 1)).cpu().numpy().astype(np.uint8)

    torch.cuda.synchronize()
    inference_seconds = time.perf_counter() - inference_started
    views = out[:NUM_VIEWS]
    for index, view in enumerate(views):
        Image.fromarray(view).save(out_dir / f"gen_{index:03d}.png")
    Image.fromarray(np.concatenate(views, axis=1)).save(out_dir / "frames.png")
    metrics = {
        "gpu": torch.cuda.get_device_name(),
        "torch_version": torch.__version__,
        "reference": str(ref),
        "prompt": text + ", 3d asset",
        "seed": 23,
        "camera_elevation": camera_elev,
        "masked_editing": mask_dir is not None,
        "model_load_seconds": round(load_seconds, 3),
        "inference_seconds": round(inference_seconds, 3),
        "total_seconds": round(time.perf_counter() - started, 3),
        "peak_allocated_gib": round(torch.cuda.max_memory_allocated() / 1024**3, 3),
        "peak_reserved_gib": round(torch.cuda.max_memory_reserved() / 1024**3, 3),
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(f"Saved {NUM_VIEWS} views to {out_dir}")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
