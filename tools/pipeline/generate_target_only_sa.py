
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from edit_2d.imagedream_views import IMAGEDREAM_MODEL, resolve_imagedream_checkpoint, resolve_imagedream_root
from MIEdit.scheduling_MIEdit_SD3_5 import SASolverScheduler


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description='Generate four views from one target image with SA-Solver.')
    parser.add_argument('--dataset', required=True)
    parser.add_argument('--case', required=True)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    case_dir = Path('results') / args.dataset / args.case
    target_image = case_dir / '1_render_views/target/rgb_000.png'
    if not target_image.is_file():
        parser.error(f'Missing target render: {target_image}')
    out = args.out or case_dir / 'baseline_target_only_sa_from_noise'
    root = resolve_imagedream_root()
    sys.path.insert(0, str(root))
    from imagedream.camera_utils import get_camera
    from imagedream.model_zoo import build_model

    model = build_model(IMAGEDREAM_MODEL, ckpt_path=str(resolve_imagedream_checkpoint(root))).cuda().float().eval()
    model.device = 'cuda:0'
    with Image.open(target_image) as image:
        rgba = image.convert('RGBA')
    ref = Image.alpha_composite(Image.new('RGBA', rgba.size, 'white'), rgba).convert('RGB').resize((256, 256), Image.Resampling.LANCZOS)
    pixels = torch.from_numpy(np.asarray(ref, dtype=np.float32) / 127.5 - 1).permute(2, 0, 1)[None].cuda()
    ref_latent = model.encode_first_stage(pixels).mode() * model.scale_factor
    cond = dict(context=model.get_learned_conditioning(['']).repeat(5, 1, 1),
                camera=get_camera(4, elevation=40, azimuth_start=15, extra_view=True).cuda(), num_frames=5,
                ip=model.get_learned_image_conditioning(ref).repeat(5, 1, 1), ip_img=ref_latent)
    betas = model.betas.cpu().numpy()
    scheduler = SASolverScheduler(trained_betas=betas, num_train_timesteps=len(betas),
                                  use_flow_sigmas=False, prediction_type='epsilon')
    scheduler.set_timesteps(27, device=ref_latent.device)
    generator = torch.Generator(device=ref_latent.device).manual_seed(42)
    def draw_noise():
        return torch.randn((4, *ref_latent.shape[1:]), device=ref_latent.device, dtype=ref_latent.dtype, generator=generator)

    value = scheduler.init_noise_sigma * draw_noise()
    previous_noise = 0
    for step in scheduler.timesteps:
        batch = torch.cat((value, torch.zeros_like(ref_latent)))
        prediction = model.apply_model(batch, step.repeat(5).cuda(), cond)[:4]
        noise = draw_noise()
        value = scheduler.step(prediction, step, value, generator=generator, noise1=noise, noise2=previous_noise).prev_sample
        previous_noise = noise
    assert torch.isfinite(value).all()
    images = model.decode_first_stage(value).clamp(-1, 1).add(1).mul(127.5).round().byte().permute(0, 2, 3, 1).cpu().numpy()
    out.mkdir(parents=True, exist_ok=True)
    for index, image in enumerate(images):
        Image.fromarray(image).save(out / f'gen_{index:03d}.png')
    ref.save(out / 'target_reference.png')
    Image.fromarray(np.concatenate(images, axis=1)).save(out / 'frames.png')
    print(f'Saved four views to {out}')


if __name__ == '__main__':
    main()
