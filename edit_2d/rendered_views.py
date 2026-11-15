"""Joint editing of rendered source views with ImageDream."""
import torch

from edit_2d.ddim_inversion import (
    IMAGEDREAM_MODEL, resolve_imagedream_checkpoint, resolve_imagedream_root,
)


@torch.inference_mode()
def edit_rendered_views(views_dir, target_path, out, root=None, steps=100, prompt="",
                        perturb_mask_dir=None, perturb_seed=42, miedit_sde=False,
                        mask_first_step_only=False, save_clean_steps=False, mask_start_step=1,
                        checkpoint=None):
    """Invert step-1 renders jointly and swap only the image reference."""
    import sys

    import numpy as np
    from diffusers import DDIMInverseScheduler, DDIMScheduler
    from PIL import Image, ImageDraw

    paths = [views_dir / f"rgb_{index:03d}.png" for index in range(4)]
    for path in paths:
        if not path.is_file():
            raise ValueError(f"Missing source render: {path}")
    if not 2 <= steps <= 1000:
        raise ValueError("Inversion steps must be between 2 and 1000")
    if not 1 <= mask_start_step <= steps:
        raise ValueError("Mask start step must be within the denoising steps")
    root = resolve_imagedream_root(root)
    checkpoint = resolve_imagedream_checkpoint(root, checkpoint)
    sys.path.insert(0, str(root))
    from imagedream.camera_utils import get_camera
    from imagedream.model_zoo import build_model

    def load(path):
        with Image.open(path) as image:
            rgba = image.convert("RGBA")
        return Image.alpha_composite(Image.new("RGBA", rgba.size, "white"), rgba).convert("RGB").resize((256, 256), Image.Resampling.LANCZOS)

    model = build_model(IMAGEDREAM_MODEL, ckpt_path=str(checkpoint)).cuda().float().eval()
    model.device = "cuda:0"
    images = [load(path) for path in paths]
    target = load(target_path) if target_path is not None else None

    def encode(frames):
        pixels = torch.from_numpy(np.asarray(frames, dtype=np.float32) / 127.5 - 1).permute(0, 3, 1, 2).cuda()
        return model.encode_first_stage(pixels).mode() * model.scale_factor

    latent = encode(images)
    common = dict(context=model.get_learned_conditioning([prompt]).repeat(5, 1, 1),
                  camera=get_camera(4, elevation=40, azimuth_start=15, extra_view=True).cuda(),
                  num_frames=5)

    def condition(image, reference):
        return dict(common, ip=model.get_learned_image_conditioning(image).repeat(5, 1, 1), ip_img=reference)

    options = dict(trained_betas=model.betas.cpu().numpy(), num_train_timesteps=model.num_timesteps,
                   clip_sample=False, prediction_type="epsilon")

    def predict(value, step, conditioning):
        batch = torch.cat((value, torch.zeros_like(value[:1])))
        return model.apply_model(batch, step.repeat(5).cuda(), conditioning)[:4]

    def sample(scheduler_type, value, conditioning):
        scheduler = scheduler_type(**options)
        scheduler.set_timesteps(steps)
        for step in scheduler.timesteps:
            prediction = predict(value, step, conditioning)
            value = scheduler.step(prediction, int(step), value).prev_sample
        if not torch.isfinite(value).all():
            raise RuntimeError("Non-finite DDIM output")
        return value

    def decode(value):
        return model.decode_first_stage(value).clamp(-1, 1).add(1).mul(127.5).round().byte().permute(0, 2, 3, 1).cpu().numpy()

    def save_clean_prediction(branch, index, timestep, clean):
        folder = out / "clean_steps" / branch
        folder.mkdir(parents=True, exist_ok=True)
        panel = np.concatenate(decode(clean), axis=1)
        Image.fromarray(panel).save(folder / f"step_{index:02d}_t{timestep:04d}.png")

    source_cond = condition(images[0], latent[:1])
    target_cond = condition(target, encode([target])) if target is not None else None
    mask = None
    if perturb_mask_dir is not None:
        masks = []
        for index in range(4):
            path = perturb_mask_dir / f"mask_{index:03d}.png"
            if not path.is_file():
                raise ValueError(f"Missing perturbation mask: {path}")
            with Image.open(path) as image:
                if image.size != (256, 256):
                    raise ValueError(f"Expected a 256x256 aligned mask: {path}")
                masks.append(np.asarray(image.convert("L")) > 127)
        pixel_mask = torch.from_numpy(np.stack(masks)).to(latent.device)[:, None]
        mask = torch.nn.functional.adaptive_max_pool2d(pixel_mask.float(), latent.shape[-2:]).bool()
        if not mask.flatten(1).any(dim=1).all():
            raise ValueError("Each perturbation mask must cover at least one latent cell")
    if miedit_sde:
        from edit_2d.sa_inversion import invert_and_edit

        source_predict = predict
        if target is None:
            negative = dict(source_cond, context=model.get_learned_conditioning([""]).repeat(5, 1, 1),
                            ip=torch.zeros_like(source_cond["ip"]), ip_img=torch.zeros_like(source_cond["ip_img"]))

            def source_predict(value, step, conditioning):
                baseline = predict(value, step, negative)
                conditional = predict(value, step, conditioning)
                return baseline + 1.6 * (conditional - baseline)

        reconstruction, edit, masked_edit, inversion = invert_and_edit(
            latent, source_predict, source_cond, target_cond,
            options["trained_betas"], steps, perturb_seed, mask=mask,
            mask_first_step_only=mask_first_step_only,
            mask_start_step=mask_start_step,
            on_clean_prediction=save_clean_prediction if save_clean_steps else None,
        )
        reconstructed, edited = decode(reconstruction), decode(edit) if edit is not None else None
    else:
        noise = sample(DDIMInverseScheduler, latent, source_cond)
        reconstructed = decode(sample(DDIMScheduler, noise, source_cond))
        edited = decode(sample(DDIMScheduler, noise, target_cond))
    rows = [("source", images), ("reconstruction", reconstructed)]
    if edited is not None:
        rows.append(("edited", edited))
    else:
        rows.insert(1, ("vae_baseline", decode(latent)))
    if miedit_sde and masked_edit is not None:
        rows.append(("edited_masked", decode(masked_edit)))
    print("Reconstruction MAE vs VAE:", np.abs(reconstructed.astype(float) - decode(latent)).mean(axis=(1, 2, 3)))
    out.mkdir(parents=True, exist_ok=True)
    if miedit_sde:
        torch.save(inversion, out / "sde_inversion.pt")
    else:
        torch.save(noise.cpu(), out / "inverted_latents.pt")
    panel = Image.new("RGB", (1280 if target is not None else 1024, 280 * len(rows)), "white")
    draw = ImageDraw.Draw(panel)
    if target is not None:
        target.save(out / "target_reference.png")
        draw.text((1028, 4), "Target reference", fill="black")
        panel.paste(target, (1024, 24))
    for row, (label, frames) in enumerate(rows):
        draw.text((4, row * 280 + 4), label, fill="black")
        for index, frame in enumerate(frames):
            image = frame if isinstance(frame, Image.Image) else Image.fromarray(frame)
            image.save(out / f"{label}_{index:03d}.png")
            panel.paste(image, (index * 256, row * 280 + 24))
    panel.save(out / "comparison.png")
    return out / "comparison.png"
