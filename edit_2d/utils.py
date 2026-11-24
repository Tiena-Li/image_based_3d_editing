"""Reference preprocessing and image previews for the ImageDream playground."""

from PIL import Image, ImageDraw, ImageOps
import torch
from math import isfinite, isqrt


import numpy as np
import torch
from inspect import signature
from functools import wraps
from threading import get_ident

from imagedream.camera_utils import get_camera
from imagedream.ldm.models.diffusion.ddim import DDIMSampler


def prepare_reference(path, canvas_size=None, size=256):
    """Pad to ``canvas_size`` source pixels, then resize to ``size`` pixels.

    The source is centered horizontally and aligned to the bottom. If
    ``canvas_size`` is None, use its longest side. The final image is RGB.
    """
    with Image.open(path) as image:
        rgba = ImageOps.exif_transpose(image).convert("RGBA")
    side = max(rgba.size) if canvas_size is None else canvas_size
    if side < max(rgba.size):
        raise ValueError(
            f"canvas_size={side} меньше размера изображения {path} ({rgba.size}); "
            f"задайте не меньше {max(rgba.size)}."
        )
    canvas = Image.new("RGBA", (side, side), "white")
    canvas.alpha_composite(rgba, dest=((side - rgba.width) // 2, side - rgba.height))
    return canvas.convert("RGB").resize((size, size), Image.Resampling.LANCZOS)


def to_images(images):
    """Convert a [B, C, H, W] tensor in [0, 1] to PIL images; retain H and W."""
    pixels = images.detach().clamp(0, 1).mul(255).round().byte()
    return [Image.fromarray(array) for array in pixels.permute(0, 2, 3, 1).cpu().numpy()]


def make_grid(rows, column_labels):
    """Arrange labeled rows of PIL images into a single preview sheet."""
    tile, gap, label_width, header = 216, 8, 78, 28
    if any(len(images) != len(column_labels) for _, images in rows):
        raise ValueError("Each row must match the number of column labels.")
    width = label_width + len(column_labels) * (tile + gap)
    height = header + len(rows) * (tile + gap)
    sheet = Image.new("RGB", (width, height), "#f1f4f8")
    draw = ImageDraw.Draw(sheet)
    for index, column in enumerate(column_labels):
        x = label_width + index * (tile + gap)
        draw.text((x + tile // 2, header // 2), column, fill="#18283a", anchor="mm")
    for row, (label, images) in enumerate(rows):
        y = header + row * (tile + gap)
        draw.text((10, y + tile // 2), label, fill="#18283a", anchor="lm")
        for index, image in enumerate(images):
            x = label_width + index * (tile + gap)
            sheet.paste(image.resize((tile, tile), Image.Resampling.LANCZOS), (x, y))
    return sheet


def set_attention_text_and_image_weights(model, *, ip_weight=None, text_weight=1.0):
    previous_ip_weights = []
    hooks = []

    def restore():
        for hook in hooks:
            hook.remove()
        for layer, old_weight in previous_ip_weights:
            layer.ip_weight = old_weight

    if ip_weight is None and text_weight == 1.0:
        return restore

    from imagedream.ldm.modules.attention import MemoryEfficientCrossAttention

    layers = [
        layer for layer in model.modules()
        if isinstance(layer, MemoryEfficientCrossAttention) and layer.with_ip
    ]
    if not layers:
        raise RuntimeError("В модели не найдены слои с визуальным attention.")

    def scale_text_values(_layer, _inputs, values):
        return values * text_weight

    try:
        for layer in layers:
            if ip_weight is not None:
                previous_ip_weights.append((layer, layer.ip_weight))
                layer.ip_weight = ip_weight

            if text_weight != 1.0:
                hook = layer.to_v.register_forward_hook(scale_text_values)
                hooks.append(hook)
    except BaseException:
        restore()
        raise

    return restore


@torch.no_grad()
def generate_views(
    model,
    sampler,
    reference,
    prompt,
    *,
    steps,
    guidance,
    seed,
    elevation,
    azimuth_start=0,
    num_views=4,
    ip_weight=None,
    text_weight=1.0,
    negative_prompt="",
):
    use_ddim = issubclass(sampler, DDIMSampler)

    if not isinstance(steps, int) or not 1 <= steps <= model.num_timesteps:
        raise ValueError(f"steps должен быть от 1 до {model.num_timesteps}.")
    if use_ddim and (steps == model.num_timesteps or model.num_timesteps % steps):
        raise ValueError(
            f"Для DDIM steps должен быть делителем {model.num_timesteps} и меньше него."
        )
    if ip_weight is not None and (not isfinite(ip_weight) or ip_weight < 0):
        raise ValueError("ip_weight должен быть конечным неотрицательным числом.")
    if not isfinite(text_weight) or text_weight < 0:
        raise ValueError("text_weight должен быть конечным неотрицательным числом.")

    device = next(model.parameters()).device
    camera = get_camera(num_views, elevation=elevation, azimuth_start=azimuth_start, extra_view=True).to(device)
    num_frames = camera.shape[0]  # 4 ракурса + 1 слот референса

    pixels = torch.from_numpy(np.array(reference, dtype=np.float32) / 127.5 - 1)
    pixels = pixels.permute(2, 0, 1).unsqueeze(0).to(device)
    reference_z = model.encode_first_stage(pixels).mode() * model.scale_factor

    image_condition = model.get_learned_image_conditioning(reference).repeat(
        num_frames, 1, 1
    )

    cond = {
        "context": model.get_learned_conditioning([prompt]).repeat(num_frames, 1, 1),
        "camera": camera,
        "num_frames": num_frames,
        "ip": image_condition,
        "ip_img": reference_z,
    }
    uncond = {
        "context": model.get_learned_conditioning([negative_prompt]).repeat(
            num_frames, 1, 1
        ),
        "camera": camera,
        "num_frames": num_frames,
        "ip": torch.zeros_like(image_condition),
        "ip_img": torch.zeros_like(reference_z),
    }


    shape = tuple(reference_z.shape[1:])
    generator = torch.Generator(device=device).manual_seed(seed)
    noise = torch.randn((num_frames, *shape), device=device, generator=generator)

    diffusion = sampler(model)
    sampler_options = {"eta": 0.0} if use_ddim else {"generator": generator}

    restore = set_attention_text_and_image_weights(
        model, ip_weight=ip_weight, text_weight=text_weight
    )
    try:
        latents, _ = diffusion.sample(
            S=steps,
            batch_size=num_frames,
            shape=shape,
            x_T=noise,
            conditioning=cond,
            unconditional_conditioning=uncond,
            unconditional_guidance_scale=guidance,
            verbose=False,
            **sampler_options,
        )
    finally:
        restore()

    z0 = latents[:num_views].clone()
    views = to_images((model.decode_first_stage(z0) + 1) / 2)
    return z0, cond, uncond, views



@torch.no_grad()
def _view_attention_maps(layer, x, context, num_frames):
    if x.ndim != 3 or x.shape[0] not in (num_frames, 2 * num_frames):
        raise ValueError(f"Unexpected ImageDream attention input shape: {tuple(x.shape)}")
    if context is None or context.ndim != 3 or context.shape[0] != x.shape[0]:
        raise ValueError("Expected text and image context for the same ImageDream frames")
    if not 0 < layer.ip_dim < context.shape[1]:
        raise ValueError("Expected both text tokens and image tokens in the attention context")

    # With batched CFG the conditional group is last. Its final slot is the reference.
    x = x[-num_frames:-1]
    context = context[-num_frames:-1]
    n_views, n_queries, _ = x.shape
    side = isqrt(n_queries)
    if side * side != n_queries:
        raise ValueError("Attention visualization expects a square U-Net feature grid")

    def split_heads(tensor):
        return tensor.unflatten(-1, (layer.heads, layer.dim_head)).transpose(1, 2).float()

    q = split_heads(layer.to_q(x))

    def token_maps(keys):
        scores = (q @ split_heads(keys).transpose(-2, -1)) * layer.dim_head**-0.5
        weights = scores.softmax(dim=-1).mean(dim=1)
        return weights.transpose(1, 2).reshape(n_views, -1, side, side).cpu().numpy()

    text = token_maps(layer.to_k(context[:, :-layer.ip_dim]))
    image = token_maps(layer.to_k_ip(context[:, -layer.ip_dim:]))
    return text, image


def capture_attention(model, num_views=4):
    """Return (result, maps) with every call to the last image-prompt attention layer.

    maps["text"] and maps["image"] are NumPy arrays with axes
    [call, view, token, height, width], averaged over heads. Each native
    ImageDream DDIM/DDPM step contributes one call. The reference slot is
    excluded. With enabled=False, return (result, None).
    """
    def decorate(function):
        parameters = signature(function)

        @wraps(function)
        def run(*args, **kwargs):

            from imagedream.ldm.modules.attention import MemoryEfficientCrossAttention

            bound = parameters.bind(*args, **kwargs)
            bound.apply_defaults()
            arguments = {**kwargs, **bound.arguments}
            views = num_views
            if not isinstance(views, int) or views < 1:
                raise ValueError("num_views must be a positive integer")

            layers = [
                (name, layer) for name, layer in model.named_modules()
                if isinstance(layer, MemoryEfficientCrossAttention) and layer.with_ip
            ]
            if not layers:
                raise ValueError("No ImageDream image-prompt cross-attention layer on this model")
            name, target = layers[-1]
            maps = {"layer": name}
            prompt = arguments.get("prompt")
            if isinstance(prompt, str):
                import open_clip

                prompt_ids, empty_ids = open_clip.tokenize([prompt, ""]).tolist()
                maps.update(prompt=prompt, prompt_ids=prompt_ids, eot=empty_ids[1])
            sampler = arguments.get("sampler")
            if sampler is not None:
                maps["sampler"] = getattr(sampler, "__name__", type(sampler).__name__)

            text_maps = []
            image_maps = []
            caller_thread = get_ident()

            def capture(layer, inputs, keywords):
                if get_ident() != caller_thread:
                    return
                x = inputs[0] if inputs else keywords["x"]
                context = inputs[1] if len(inputs) > 1 else keywords.get("context")
                text, image = _view_attention_maps(layer, x, context, views + 1)
                text_maps.append(text)
                image_maps.append(image)

            hook = target.register_forward_pre_hook(capture, with_kwargs=True)
            try:
                result = function(*args, **kwargs)
            finally:
                hook.remove()
            if not text_maps:
                raise ValueError(f"Attention layer {name!r} was never called")
            maps["text"] = np.stack(text_maps)
            text_maps.clear()
            maps["image"] = np.stack(image_maps)
            return result, maps

        return run

    return decorate
