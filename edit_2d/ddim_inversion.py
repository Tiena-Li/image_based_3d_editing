"""Paired deterministic DDIM inversion/sampling for ImageDream pixel mode.

One object, four target views. Uses its own matched time grid and a clean
endpoint alpha=1. Do not pass its output to stock DDIMSampler.sample with
a different grid. Inversion is approximate, not an exact numerical inverse.
"""
from pathlib import Path

import torch
from tqdm.auto import tqdm


from edit_2d.imagedream_views import IMAGEDREAM_MODEL, resolve_imagedream_checkpoint, resolve_imagedream_root


@torch.inference_mode()
def edit_rendered_views(views, args):
    from diffusers import DDIMInverseScheduler, DDIMScheduler

    if args.new_image is None:
        raise ValueError("Rendered-view DDIM requires a target reference")
    steps = 100 if args.inversion_steps is None else args.inversion_steps
    options = dict(trained_betas=views.betas, num_train_timesteps=views.model.num_timesteps,
                   clip_sample=False, prediction_type="epsilon")

    def sample(scheduler_type, value, condition):
        scheduler = scheduler_type(**options)
        scheduler.set_timesteps(steps)
        for step in scheduler.timesteps:
            prediction = views.predict(value, step, condition)
            value = scheduler.step(prediction, int(step), value).prev_sample
        if not torch.isfinite(value).all():
            raise RuntimeError("Non-finite DDIM output")
        return value

    views.set_attention_phase("inversion")
    noise = sample(DDIMInverseScheduler, views.latent, views.source_cond)
    views.set_attention_phase("reconstruction")
    reconstructed = sample(DDIMScheduler, noise, views.source_cond)
    views.set_attention_phase("edit")
    edited = sample(DDIMScheduler, noise, views.target_cond)
    return views.save(reconstructed, edited, "inverted_latents.pt", noise.cpu())


class ImageDreamDDIMInversion:
    def __init__(self, model, steps=100):
        if model.parameterization != "eps":
            raise ValueError("This implementation requires epsilon prediction")
        if not 2 <= steps <= model.num_timesteps:
            raise ValueError("steps must be between 2 and model.num_timesteps")
        self.model = model
        self.timesteps = torch.linspace(
            0, model.num_timesteps - 1, steps, dtype=torch.float64
        ).round().long().tolist()

    def _alpha(self, t, z):
        if t == -1:  # explicit clean endpoint; not training timestep zero
            return z.new_tensor(1.0)
        return self.model.alphas_cumprod[t].to(z)

    def _predict(self, z, t, cond):
        if z.ndim != 4 or z.shape[:2] != (4, 4):
            raise ValueError("Expected four target latents: [4, 4, H, W]")
        if cond.get("num_frames") != 5 or cond["camera"].shape != (5, 16):
            raise ValueError("Expected pixel-mode conditioning with five cameras")
        # The original UNet overwrites the fifth input IN PLACE with ip_img.
        # Create a fresh tensor for every call, including each CFG branch.
        x = torch.cat((z, torch.zeros_like(z[:1])), dim=0)
        ts = torch.full((5,), max(t, 0), device=z.device, dtype=torch.long)
        return self.model.apply_model(x, ts, cond)[:4].float()

    def _eps(self, z, t, cond, uncond, guidance):
        ec = self._predict(z, t, cond)
        if guidance == 1.0:
            return ec
        if uncond is None:
            raise ValueError("CFG requires unconditional conditioning")
        eu = self._predict(z, t, uncond)
        return eu + guidance * (ec - eu)

    def _step(self, z, eps, source_t, target_t):
        a = self._alpha(source_t, z)
        b = self._alpha(target_t, z)
        z0 = (z - (1 - a).sqrt() * eps) / a.sqrt()
        return b.sqrt() * z0 + (1 - b).sqrt() * eps

    @torch.no_grad()
    def invert(self, z0, cond, uncond=None, guidance=1.0):
        z = z0.detach().float().clone()
        trajectory = [z.cpu().clone()]
        source_t = -1
        for target_t in tqdm(self.timesteps, desc="DDIM inversion", unit="step", dynamic_ncols=True):
            # At the clean endpoint use the network's nearest valid time, 0.
            eps = self._eps(z, source_t, cond, uncond, guidance)
            z = self._step(z, eps, source_t, target_t)
            trajectory.append(z.cpu().clone())
            source_t = target_t
        return z, torch.stack(trajectory)

    @torch.no_grad()
    def reconstruct(self, zT, cond, uncond=None, guidance=1.0):
        z = zT.detach().float().clone()
        previous = [-1] + self.timesteps[:-1]
        pairs = list(reversed(list(zip(self.timesteps, previous))))
        for source_t, target_t in tqdm(pairs, desc="DDIM denoising", unit="step", dynamic_ncols=True):
            eps = self._eps(z, source_t, cond, uncond, guidance)
            z = self._step(z, eps, source_t, target_t)
        return z


@torch.no_grad()
def edit_from_inversed(
    model,
    inversion,
    new_prompt,
    reference_image,
    negative_prompt="",
    guidance=None,
):
    """Edit a saved inversion produced by our scripts, using new conditions.

    inversion: path to inversion.pt, or its already loaded dictionary.
    reference_image: path or PIL image; alpha is composited over white.
    model: the SAME ImageDream pixel checkpoint, loaded in float32.
    Returns {"latents": [4,4,H,W], "images": [4,3,8H,8W] in [0,1]}.
    Uses the saved cameras/time grid. Does not add noise or optimize weights.
    """
    from pathlib import Path
    import numpy as np
    from PIL import Image

    if isinstance(inversion, (str, Path)):
        inversion = torch.load(inversion, map_location="cpu", weights_only=True)
    times = inversion["timesteps"]
    if torch.is_tensor(times):
        times = times.tolist()
    times = list(times)
    if (len(times) < 2 or any(type(t) is not int for t in times)
            or times != sorted(set(times))
            or times[0] < 0 or times[-1] >= model.num_timesteps):
        raise ValueError("Invalid saved inversion time grid")
    if inversion.get("clean_endpoint_alpha") != 1.0:
        raise ValueError("Expected an inversion from our alpha=1 endpoint sampler")
    parameter = next(model.parameters())
    if parameter.dtype != torch.float32:
        raise ValueError("Use model.float() for this inversion implementation")
    device = parameter.device
    model.eval()
    zT = inversion["zT"].detach().to(device=device, dtype=torch.float32)
    if zT.ndim != 4 or zT.shape[:2] != (4, 4):
        raise ValueError("Expected zT of shape [4,4,H,W]")
    camera = inversion["cond"]["camera"].to(device=device, dtype=torch.float32)
    if camera.shape != (5, 16):
        raise ValueError("Expected five saved pixel-mode cameras")

    if isinstance(reference_image, Image.Image):
        rgba = reference_image.convert("RGBA")
    else:
        with Image.open(reference_image) as source:
            rgba = source.convert("RGBA")
    image = Image.alpha_composite(
        Image.new("RGBA", rgba.size, "white"), rgba
    ).convert("RGB").resize(
        (zT.shape[-1] * 8, zT.shape[-2] * 8), Image.Resampling.LANCZOS
    )
    pixels = torch.from_numpy(np.array(image, dtype=np.float32) / 127.5 - 1)
    pixels = pixels.permute(2, 0, 1)[None].to(device)
    ref_z = model.encode_first_stage(pixels).mode() * model.scale_factor
    ip = model.get_learned_image_conditioning(image).repeat(5, 1, 1)
    cond = dict(
        context=model.get_learned_conditioning([new_prompt]).repeat(5, 1, 1),
        camera=camera, num_frames=5, ip=ip, ip_img=ref_z,
    )
    uncond = dict(
        context=model.get_learned_conditioning([negative_prompt]).repeat(5, 1, 1),
        camera=camera, num_frames=5,
        ip=torch.zeros_like(ip), ip_img=torch.zeros_like(ref_z),
    )
    if guidance is None:
        guidance = inversion.get("guidance", inversion.get("args", {}).get("guidance"))
        if guidance is None:
            raise ValueError("Specify guidance; it is missing from the saved inversion")

    sampler = ImageDreamDDIMInversion(model, steps=len(times))
    sampler.timesteps = times  # reuse exact grid, not merely its step count
    edited_z0 = sampler.reconstruct(zT, cond, uncond, guidance=float(guidance))
    images = (model.decode_first_stage(edited_z0).clamp(-1, 1) + 1) / 2
    return {"latents": edited_z0, "images": images}


@torch.no_grad()
def generate_invert_edit(
    source_image,
    source_prompt,
    new_prompt,
    new_reference,
    *,
    model=None,
    imagedream_root=None,
    checkpoint=None,
    guidance=5.0,
    edit_guidance=None,
    generation_steps=50,
    inversion_steps=100,
    align_references=False,
    seed=42,
    out_dir=None,
):
    """2D reference -> four views -> DDIM inversion -> four edited views.

    Image arguments accept paths or PIL images. Returns two lists of four
    PIL images (original_views, edited_views), plus a reusable inversion dict.
    CUDA:0/float32, original ImageDream pixel checkpoint. Generation uses
    native DDIM; inversion and editing share their own exact grid.
    Use align_references when the edited reference extends the source canvas upward.
    imagedream_root (or IMAGEDREAM_ROOT) must contain the imagedream package.
    """
    import sys
    import numpy as np
    from PIL import Image

    def read_image(value):
        if isinstance(value, Image.Image):
            rgba = value.convert("RGBA")
        else:
            with Image.open(Path(value).expanduser()) as image:
                rgba = image.convert("RGBA")
        return Image.alpha_composite(
            Image.new("RGBA", rgba.size, "white"), rgba
        ).convert("RGB")

    # Validate both inputs before loading the checkpoint or doing generation.
    print("[1/6] Reading input images", flush=True)
    original = read_image(source_image)
    replacement = read_image(new_reference)
    if align_references:
        side = max(*original.size, *replacement.size)

        def place_on_canvas(image):
            canvas = Image.new("RGB", (side, side), "white")
            canvas.paste(image, ((side - image.width) // 2, side - image.height))
            return canvas

        original = place_on_canvas(original)
        replacement = place_on_canvas(replacement)

    original = original.resize((256, 256), Image.Resampling.LANCZOS)
    replacement = replacement.resize((256, 256), Image.Resampling.LANCZOS)
    root = resolve_imagedream_root(imagedream_root)
    sys.path.insert(0, str(root))
    from imagedream.camera_utils import get_camera
    from imagedream.model_zoo import build_model
    from imagedream.ldm.models.diffusion.ddim import DDIMSampler

    print("[2/6] Loading ImageDream / preparing model", flush=True)
    if model is None:
        if not torch.cuda.is_available():
            raise RuntimeError("This pipeline requires CUDA")
        checkpoint = resolve_imagedream_checkpoint(root, checkpoint)
        model = build_model(IMAGEDREAM_MODEL, ckpt_path=str(checkpoint)).to("cuda:0").float().eval()
    parameter = next(model.parameters())
    if parameter.device != torch.device("cuda:0") or parameter.dtype != torch.float32:
        raise ValueError("Pass a float32 model on cuda:0 (native sampler requirement)")
    model.eval()
    model.device = "cuda:0"
    device = parameter.device
    # The native uniform DDIM grid uses an integer stride and a +1 offset.
    if not 1 <= generation_steps < model.num_timesteps or model.num_timesteps % generation_steps:
        raise ValueError("generation_steps must be a proper divisor of model.num_timesteps")
    inverter = ImageDreamDDIMInversion(model, steps=inversion_steps)

    print(f"[3/6] Encoding source conditions and generating four views ({generation_steps} steps)", flush=True)
    pixels = torch.from_numpy(np.array(original, dtype=np.float32) / 127.5 - 1)
    pixels = pixels.permute(2, 0, 1)[None].to(device)
    ref_z = model.encode_first_stage(pixels).mode() * model.scale_factor
    ip = model.get_learned_image_conditioning(original).repeat(5, 1, 1)
    camera = get_camera(4, elevation=40, azimuth_start=15, extra_view=True).to(device)
    cond = dict(
        context=model.get_learned_conditioning([source_prompt]).repeat(5, 1, 1),
        camera=camera, num_frames=5, ip=ip, ip_img=ref_z,
    )
    uncond = dict(
        context=model.get_learned_conditioning([""]).repeat(5, 1, 1),
        camera=camera, num_frames=5,
        ip=torch.zeros_like(ip), ip_img=torch.zeros_like(ref_z),
    )

    generator = torch.Generator(device=device).manual_seed(seed)
    initial_noise = torch.randn((5, 4, 32, 32), device=device, generator=generator)
    samples, _ = DDIMSampler(model).sample(
        S=generation_steps, batch_size=5, shape=[4, 32, 32], x_T=initial_noise,
        conditioning=cond, unconditional_conditioning=uncond,
        unconditional_guidance_scale=guidance, eta=0.0, verbose=False,
    )
    z0 = samples[:4].clone()
    del samples, initial_noise

    # Invert with the ORIGINAL conditions; change conditions only afterwards.
    print(f"[4/6] DDIM inversion ({inversion_steps} steps)", flush=True)
    zT, trajectory = inverter.invert(z0, cond, uncond, guidance=guidance)
    del trajectory
    cpu = lambda c: {k: v.detach().cpu() if torch.is_tensor(v) else v for k, v in c.items()}
    inversion = dict(
        z0=z0.cpu(), zT=zT.cpu(), cond=cpu(cond), uncond=cpu(uncond),
        generation_steps=generation_steps,
        guidance=guidance, timesteps=list(inverter.timesteps), clean_endpoint_alpha=1.0,
    )
    print(f"[5/6] Encoding new conditions and editing ({inversion_steps} steps)", flush=True)
    edited = edit_from_inversed(
        model, inversion, new_prompt, replacement,
        guidance=guidance if edit_guidance is None else edit_guidance,
    )

    def to_pil(images):
        arrays = images.clamp(0, 1).mul(255).round().byte().permute(0, 2, 3, 1).cpu().numpy()
        return [Image.fromarray(array) for array in arrays]

    print("[6/6] Decoding and saving results", flush=True)
    original_views = to_pil((model.decode_first_stage(z0).clamp(-1, 1) + 1) / 2)
    edited_views = to_pil(edited["images"])
    if out_dir is not None:
        output = Path(out_dir)
        output.mkdir(parents=True, exist_ok=True)
        for name, views in (("original", original_views), ("edited", edited_views)):
            for i, view in enumerate(views):
                view.save(output / f"{name}_{i}.png")
            Image.fromarray(np.concatenate([np.array(v) for v in views], axis=1)).save(
                output / f"{name}_4views.png"
            )
        torch.save(inversion, output / "inversion.pt")
    print("Finished", flush=True)
    return dict(original_views=original_views, edited_views=edited_views, inversion=inversion)
