"""DDIM inversion and masked editing for four ImageDream views."""
from pathlib import Path

import torch
import torch.nn.functional as F
from tqdm.auto import tqdm


def _prepare_mask(mask, z):
    """One keep-mask or four masks in output-view coordinates, white = keep."""
    import numpy as np
    from PIL import Image

    if isinstance(mask, (str, Path, list, tuple)):
        paths = [mask] if isinstance(mask, (str, Path)) else mask
        if len(paths) not in (1, 4):
            raise ValueError("Supply one mask path or four paths in camera order")
        planes = []
        for path in paths:
            with Image.open(path) as image:
                plane = image.convert("L").resize(
                    (z.shape[-1], z.shape[-2]), Image.Resampling.NEAREST
                )
                planes.append(np.asarray(plane, dtype=np.float32) / 255)
        mask = np.stack(planes)
    mask = torch.as_tensor(mask, dtype=z.dtype, device=z.device)
    if mask.ndim == 2:
        mask = mask[None, None]
    elif mask.ndim == 3:
        mask = mask[:, None]
    if mask.ndim != 4 or mask.shape[0] not in (1, 4) or mask.shape[1] != 1:
        raise ValueError("Expected a keep-mask [H,W], [1 or 4,H,W], or [1 or 4,1,H,W]")
    if not ((mask >= 0) & (mask <= 1)).all():
        raise ValueError("Tensor mask values must be in [0, 1]")
    return F.interpolate(mask, size=z.shape[-2:], mode="nearest")


class ImageDreamDDIMInversion:
    """Invert four target latents using the native ImageDream DDIM schedule."""

    def __init__(self, model, steps=100):
        from imagedream.ldm.models.diffusion.ddim import DDIMSampler

        if model.parameterization != "eps":
            raise ValueError("This implementation requires epsilon prediction")
        self.model = model
        self.sampler = DDIMSampler(model)
        self.sampler.make_schedule(ddim_num_steps=steps, ddim_eta=0.0, verbose=False)

    @property
    def timesteps(self):
        return list(map(int, self.sampler.ddim_timesteps))

    @property
    def clean_endpoint_alpha(self):
        return float(self.sampler.ddim_alphas_prev[0])

    def _eps(self, z, t, c, unconditional_conditioning, unconditional_guidance_scale):
        x = torch.cat([z, torch.zeros_like(z[:1])])
        t = torch.full((x.shape[0],), t, device=x.device, dtype=torch.long)

        if unconditional_conditioning is None or unconditional_guidance_scale == 1.0:
            model_output = self.model.apply_model(x, t, c)
        else:
            x_in = torch.cat([x] * 2)
            t_in = torch.cat([t] * 2)
            c_in = {}

            for k in c:
                if isinstance(c[k], list):
                    c_in[k] = [
                        torch.cat([unconditional_conditioning[k][i], c[k][i]])
                        for i in range(len(c[k]))
                    ]
                elif torch.is_tensor(c[k]):
                    c_in[k] = torch.cat([unconditional_conditioning[k], c[k]])
                else:
                    if unconditional_conditioning[k] != c[k]:
                        raise ValueError(f"CFG branches disagree on {k}")
                    c_in[k] = c[k]

            model_uncond, model_t = self.model.apply_model(x_in, t_in, c_in).chunk(2)
            model_output = model_uncond + unconditional_guidance_scale * (
                model_t - model_uncond
            )

        return model_output[:4].float()

    @torch.no_grad()
    def invert(self, z0, cond, uncond=None, guidance=1.0):
        z = z0.detach().float().clone()
        trajectory = [z.cpu().clone()]
        alphas = torch.as_tensor(self.sampler.ddim_alphas, device=z.device, dtype=z.dtype)
        previous = torch.as_tensor(self.sampler.ddim_alphas_prev, device=z.device, dtype=z.dtype)
        source_t = 0
        for i, target_t in enumerate(tqdm(self.timesteps, desc="DDIM inversion")):
            eps = self._eps(z, source_t, cond, uncond, guidance)
            a, b = previous[i], alphas[i]
            pred_z0 = (z - (1 - a).sqrt() * eps) / a.sqrt()
            z = b.sqrt() * pred_z0 + (1 - b).sqrt() * eps
            trajectory.append(z.cpu().clone())
            source_t = target_t
        return z, torch.stack(trajectory)

    @torch.no_grad()
    def reconstruct(self, zT, cond, uncond=None, guidance=1.0, *, mask=None, x0=None):
        """Run native ddim_sampling. For a keep-mask, x0 contains the four source views."""
        if zT.ndim != 4 or zT.shape[:2] != (4, 4):
            raise ValueError("Expected zT of shape [4,4,H,W]")
        z = zT.detach().float()
        x_T = torch.cat([z, torch.zeros_like(z[:1])])
        mask_args = {}
        if mask is not None:
            if x0 is None or x0.shape != z.shape:
                raise ValueError("Masked editing needs the original four latents x0 matching zT")
            keep = _prepare_mask(mask, z).expand(4, -1, -1, -1)
            mask_args["mask"] = torch.cat([keep, torch.zeros_like(keep[:1])])
            mask_args["x0"] = torch.cat([x0.to(z), torch.zeros_like(z[:1])])

        result, _ = self.sampler.ddim_sampling(
            cond=cond, shape=x_T.shape, x_T=x_T,
            unconditional_conditioning=uncond, unconditional_guidance_scale=guidance,
            **mask_args,
        )
        return result[:4]


@torch.no_grad()
def edit_from_inversed(
    model,
    inversion,
    new_prompt,
    reference_image,
    negative_prompt="",
    guidance=None,
    *,
    mask=None,
    noises=None,
):
    """Edit a saved inversion produced by our scripts, using new conditions.

    inversion: path to inversion.pt, or its already loaded dictionary.
    reference_image: path or PIL image; alpha is composited over white.
    model: the SAME ImageDream pixel checkpoint, loaded in float32.
    Returns {"latents": [4,4,H,W], "images": [4,3,8H,8W] in [0,1]}.
    Uses the saved method/cameras/time grid. For DDPM, noises overrides the
    saved reverse noises [steps,4,4,H,W] in ascending timestep order.
    DDPM masks replay the source trajectory without additional randomness.
    """
    import numpy as np
    from PIL import Image

    if isinstance(inversion, (str, Path)):
        inversion = torch.load(inversion, map_location="cpu", weights_only=True)
    times = inversion["timesteps"]
    if torch.is_tensor(times):
        times = times.tolist()
    times = list(times)
    if (not times or any(type(t) is not int for t in times)
            or times != sorted(set(times))
            or times[0] < 0 or times[-1] >= model.num_timesteps):
        raise ValueError("Invalid saved inversion time grid")
    method = inversion.get("method", "ddim")
    if method == "ddim":
        if noises is not None:
            raise ValueError("Manual reverse noises are supported only for DDPM inversions")
        inverter = ImageDreamDDIMInversion(model, steps=len(times))
    elif method in ("ddpm", "edit_friendly_ddpm"):
        from imagedream.ldm.models.diffusion.ddpm_inversion import (
            ImageDreamDDPMInversion, ImageDreamEditFriendlyDDPMInversion,
        )
        cls = ImageDreamDDPMInversion if method == "ddpm" else ImageDreamEditFriendlyDDPMInversion
        inverter = cls(model, steps=len(times))
    else:
        raise ValueError(f"Unknown inversion method: {method!r}")
    if times != inverter.timesteps or inversion.get("clean_endpoint_alpha") != inverter.clean_endpoint_alpha:
        raise ValueError("Saved inversion schedule differs from the sampler. Run inversion again.")
    noise_args = {}
    if method != "ddim":
        reverse_noises = inversion.get("noises") if noises is None else noises
        if reverse_noises is None:
            raise ValueError("Saved DDPM inversion is missing reverse noises")
        noise_args = dict(noises=reverse_noises, trajectory=inversion.get("trajectory"))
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

    source_z0 = inversion.get("z0")
    if mask is not None and source_z0 is None and "trajectory" in inversion:
        source_z0 = inversion["trajectory"][0]
    edited_z0 = inverter.reconstruct(
        zT, cond, uncond, guidance=float(guidance),
        mask=mask, x0=source_z0, **noise_args,
    )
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
    guidance=5.0,
    edit_guidance=None,
    generation_steps=50,
    inversion_steps=100,
    align_references=False,
    mask=None,
    seed=42,
    out_dir=None,
    inversion_method="ddim",
    inversion_noises=None,
    forward_noises=None,
    edit_noises=None,
):
    """2D reference -> four views -> inversion -> four edited views.

    Image arguments accept paths or PIL images. Returns two lists of four
    PIL images (original_views, edited_views), plus a reusable inversion dict.
    CUDA:0/float32, original ImageDream pixel checkpoint. Generation uses
    native DDIM; inversion_method selects ddim, ddpm, or edit_friendly_ddpm.
    DDPM inversion_noises / Edit-Friendly forward_noises let callers control
    every noise; edit_noises optionally replaces saved reverse noises.
    Use align_references when the edited reference extends the source canvas upward.
    imagedream_root (or IMAGEDREAM_ROOT) must contain the imagedream package.
    """
    import os
    import sys
    from pathlib import Path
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
    root = imagedream_root or os.environ.get("IMAGEDREAM_ROOT")
    if root:
        root = Path(root).expanduser().resolve()
        if not (root / "imagedream" / "camera_utils.py").is_file():
            raise ValueError("imagedream_root must contain imagedream/camera_utils.py")
        sys.path.insert(0, str(root))
    from imagedream.camera_utils import get_camera
    from imagedream.model_zoo import build_model
    from imagedream.ldm.models.diffusion.ddim import DDIMSampler

    print("[2/6] Loading ImageDream / preparing model", flush=True)
    if model is None:
        if not torch.cuda.is_available():
            raise RuntimeError("This pipeline requires CUDA")
        model = build_model("sd-v2.1-base-4view-ipmv").to("cuda:0").float().eval()
    parameter = next(model.parameters())
    if parameter.device != torch.device("cuda:0") or parameter.dtype != torch.float32:
        raise ValueError("Pass a float32 model on cuda:0 (native sampler requirement)")
    model.eval()
    model.device = "cuda:0"
    device = parameter.device
    # The native uniform DDIM grid uses an integer stride and a +1 offset.
    if not 1 <= generation_steps < model.num_timesteps or model.num_timesteps % generation_steps:
        raise ValueError("generation_steps must be a proper divisor of model.num_timesteps")
    if inversion_method == "ddim":
        if any(n is not None for n in (inversion_noises, forward_noises, edit_noises)):
            raise ValueError("Manual noises require a DDPM inversion method")
        inverter = ImageDreamDDIMInversion(model, steps=inversion_steps)
    elif inversion_method in ("ddpm", "edit_friendly_ddpm"):
        from imagedream.ldm.models.diffusion.ddpm_inversion import (
            ImageDreamDDPMInversion, ImageDreamEditFriendlyDDPMInversion,
        )
        if inversion_method == "ddpm":
            if forward_noises is not None:
                raise ValueError("forward_noises is for Edit-Friendly inversion")
            inverter = ImageDreamDDPMInversion(model, steps=inversion_steps)
        else:
            if inversion_noises is not None:
                raise ValueError("Edit-Friendly inversion computes reverse noises; use forward_noises")
            inverter = ImageDreamEditFriendlyDDPMInversion(model, steps=inversion_steps)
    else:
        raise ValueError(f"Unknown inversion_method: {inversion_method!r}")

    print(f"[3/6] Encoding source conditions and generating four views ({generation_steps} steps)", flush=True)
    pixels = torch.from_numpy(np.array(original, dtype=np.float32) / 127.5 - 1)
    pixels = pixels.permute(2, 0, 1)[None].to(device)
    ref_z = model.encode_first_stage(pixels).mode() * model.scale_factor
    ip = model.get_learned_image_conditioning(original).repeat(5, 1, 1)
    camera = get_camera(4, elevation=5, extra_view=True).to(device)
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
    print(f"[4/6] {inversion_method} inversion ({inversion_steps} steps)", flush=True)
    reverse_noises = None
    if inversion_method == "ddim":
        zT, trajectory = inverter.invert(z0, cond, uncond, guidance=guidance)
    else:
        inversion_generator = torch.Generator(device=device).manual_seed(seed + 1)
        input_noises = (dict(noises=inversion_noises) if inversion_method == "ddpm"
                        else dict(forward_noises=forward_noises))
        zT, trajectory, reverse_noises = inverter.invert(
            z0, cond, uncond, guidance=guidance, generator=inversion_generator, **input_noises,
        )
    cpu = lambda c: {k: v.detach().cpu() if torch.is_tensor(v) else v for k, v in c.items()}
    inversion = dict(
        z0=z0.cpu(), zT=zT.cpu(), cond=cpu(cond), uncond=cpu(uncond),
        generation_steps=generation_steps,
        guidance=guidance, timesteps=inverter.timesteps,
        clean_endpoint_alpha=inverter.clean_endpoint_alpha,
        method=inversion_method,
    )
    if reverse_noises is not None:
        inversion.update(noises=reverse_noises.cpu(), trajectory=trajectory.cpu())
    del trajectory, reverse_noises
    print(f"[5/6] Encoding new conditions and editing ({inversion_steps} steps)", flush=True)
    edited = edit_from_inversed(
        model, inversion, new_prompt, replacement,
        guidance=guidance if edit_guidance is None else edit_guidance, mask=mask,
        noises=edit_noises,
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
