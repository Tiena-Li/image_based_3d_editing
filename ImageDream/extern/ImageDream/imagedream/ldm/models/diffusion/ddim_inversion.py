"""DDIM inversion and masked editing for four ImageDream views."""
from math import isfinite
from pathlib import Path

import torch
import torch.nn.functional as F
from tqdm.auto import tqdm

from .ddim import DDIMSampler, guided_prediction


def _schedule(timesteps, values, timestamp_start, timestamp_end, end_value, *, attention=False):
    """Expand a constant, per-call array or linear ramp on the actual model timesteps."""
    shape = (2,) if attention else ()
    name = "attention" if attention else "CFG"

    def checked(value):
        tensor = torch.as_tensor(value, dtype=torch.float64, device="cpu")
        if not torch.isfinite(tensor).all():
            raise ValueError(f"{name} values must be finite")
        if attention and not ((0 <= tensor) & (tensor <= 1)).all():
            raise ValueError("Attention weights must be in [0, 1]")
        return tensor

    values = checked(values)
    if timestamp_start is None and timestamp_end is None and end_value is None:
        if values.shape == shape:
            values = values.expand(len(timesteps), *shape)
        if values.shape != (len(timesteps), *shape):
            raise ValueError(f"Expected {name} shape {shape} or {(len(timesteps), *shape)}")
        return values.tolist()

    if (timestamp_start is None or timestamp_end is None
            or not isfinite(timestamp_start) or not isfinite(timestamp_end)
            or timestamp_start == timestamp_end):
        raise ValueError("Provide two distinct finite timestamps")
    if end_value is None:
        end_value = (0.0, 0.0) if attention else 1.0
    end = checked(end_value)
    if values.shape != shape or end.shape != shape:
        raise ValueError(f"Both {name} endpoints must have shape {shape}")
    t = torch.tensor(timesteps, dtype=torch.float64, device="cpu")
    progress = ((t - timestamp_start) / (timestamp_end - timestamp_start)).clamp(0, 1)
    return torch.lerp(values, end, progress[:, None] if attention else progress).tolist()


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
    """Four-view DDIM with independent inversion and restore schedules.

    invert() always uses 'inversion'. reconstruct() defaults to 'restore' and can
    select a separate 'reconstruction', 'edit' or 'masked_edit' run. At replay,
    each missing schedule falls back to 'restore', with 'masked_edit' trying
    'edit' first. No schedules are shared between inversion and replay.
    """

    sampler_cls = DDIMSampler
    _phase_order = {
        "inversion": ("inversion",),
        "restore": ("restore",),
        "reconstruction": ("reconstruction", "restore"),
        "edit": ("edit", "restore"),
        "masked_edit": ("masked_edit", "edit", "restore"),
    }

    def __init__(self, model, steps=100):
        if model.parameterization != "eps":
            raise ValueError("This implementation requires epsilon prediction")
        self.model = model
        self.sampler = self.sampler_cls(model)
        self.sampler.make_schedule(ddim_num_steps=steps, ddim_eta=0.0, verbose=False)
        self._init_schedules()

    def _init_schedules(self):
        self.cfg_schedule = {}
        self.attention_schedule = {}

    @property
    def timesteps(self):
        return list(map(int, self.sampler.ddim_timesteps))

    @property
    def clean_endpoint_alpha(self):
        return float(self.sampler.ddim_alphas_prev[0])

    def _inversion_timesteps(self):
        # DDIM and DDPM predict at the cleaner endpoint of each interval.
        return [0] + self.timesteps[:-1]

    def _model_timesteps(self, phase):
        if phase == "inversion":
            return self._inversion_timesteps()
        if phase in self._phase_order:
            return self.timesteps[::-1]
        raise ValueError(f"Unknown phase: {phase}")

    def set_cfg_schedule(self, schedule, phase="restore", *, timestamp_start=None,
                         timestamp_end=None, end_value=None):
        """Set a scalar, [steps] array in call order, or linear CFG ramp ending at 1 by default."""
        self.cfg_schedule[phase] = _schedule(
            self._model_timesteps(phase), schedule, timestamp_start, timestamp_end, end_value,
        )

    def get_cfg_schedule(self, phase="restore", default=1.0):
        """Read this phase alone. Use schedules_for() to include replay fallbacks."""
        return self.cfg_schedule.get(phase, [default] * len(self._model_timesteps(phase)))

    def set_attention_schedule(self, schedule, phase="restore", *, timestamp_start=None,
                               timestamp_end=None, end_weights=None):
        """Set (attn1, attn2_image), [steps, 2] weights, or a ramp ending at (0, 0) by default."""
        self.attention_schedule[phase] = _schedule(
            self._model_timesteps(phase), schedule, timestamp_start, timestamp_end,
            end_weights, attention=True,
        )

    def get_attention_schedule(self, phase="restore"):
        """Read this phase alone. Use schedules_for() to include replay fallbacks."""
        return self.attention_schedule.get(phase, [(0.0, 0.0)] * len(self._model_timesteps(phase)))

    def schedules_for(self, phase):
        """Resolve CFG and attention independently. None means use the call's default."""
        if phase not in self._phase_order:
            raise ValueError(f"Unknown phase: {phase}")

        def lookup(schedules):
            return next((schedules[p] for p in self._phase_order[phase] if p in schedules), None)

        return lookup(self.cfg_schedule), lookup(self.attention_schedule)

    def _model_input(self, z):
        """Reserve the fifth frame for ImageDream's reference image."""
        return torch.cat([z, torch.zeros_like(z[:1])])

    def _restore_params(self, phase, z, uncond, guidance, source, source_cond):
        if phase == "inversion":
            raise ValueError("The inversion schedules can only be used by invert()")
        return self._step_params(phase, z, uncond, guidance, source, source_cond)

    def _step_params(self, phase, z, uncond, guidance, source, source_cond):
        scales, weights = self.schedules_for(phase)
        if uncond is None and scales is not None and any(s != 1 for s in scales):
            raise ValueError("Scheduled CFG requires uncond")
        count = len(self.timesteps)
        if weights is not None and any(a or b for a, b in weights):
            if not torch.is_tensor(source) or source.shape != (count, *z.shape):
                raise ValueError("Attention transfer requires source [steps, 4, 4, H, W] in call order")
        for i in range(count):
            scale = guidance if scales is None else scales[i]
            a, b = (0.0, 0.0) if weights is None else weights[i]
            if not (a or b):
                yield scale, None
                continue
            yield scale, dict(
                source=self._model_input(source[i].to(z)),
                source_cond=source_cond, attn1_alpha=a, attn2_image_alpha=b,
            )

    def _eps(self, z, t, c, unconditional_conditioning, unconditional_guidance_scale,
             cond_kwargs=None):
        x = self._model_input(z)
        t = torch.full((x.shape[0],), t, device=x.device, dtype=torch.long)
        return guided_prediction(
            self.model, x, t, c, unconditional_conditioning,
            unconditional_guidance_scale, cond_kwargs,
        )[:4].float()

    @torch.no_grad()
    def invert(self, z0, cond, uncond=None, guidance=1.0, *, source=None, source_cond=None):
        """Use the inversion schedules. Source views must be aligned with trajectory[:-1]."""
        if z0.ndim != 4 or z0.shape[:2] != (4, 4):
            raise ValueError("Expected z0 of shape [4,4,H,W]")
        z = z0.detach().float().clone()
        trajectory = [z.cpu().clone()]
        alphas = torch.as_tensor(self.sampler.ddim_alphas, device=z.device, dtype=z.dtype)
        previous = torch.as_tensor(self.sampler.ddim_alphas_prev, device=z.device, dtype=z.dtype)
        params = self._step_params("inversion", z, uncond, guidance, source, source_cond)
        times = self._model_timesteps("inversion")
        for i, source_t in enumerate(tqdm(times, desc="DDIM inversion")):
            scale, cond_kwargs = next(params)
            eps = self._eps(z, source_t, cond, uncond, scale, cond_kwargs)
            a, b = previous[i], alphas[i]
            pred_z0 = (z - (1 - a).sqrt() * eps) / a.sqrt()
            z = b.sqrt() * pred_z0 + (1 - b).sqrt() * eps
            trajectory.append(z.cpu().clone())
        return z, torch.stack(trajectory)

    @torch.no_grad()
    def reconstruct(self, zT, cond, uncond=None, guidance=1.0, *, mask=None, x0=None, trajectory=None,
                    phase="restore", source=None, source_cond=None, return_trajectory=False):
        """Use a clean-to-noisy trajectory for deterministic keep-masking.

        For attention, pass the pre-step views separately in descending time order.
        """
        if zT.ndim != 4 or zT.shape[:2] != (4, 4):
            raise ValueError("Expected zT of shape [4,4,H,W]")
        z = zT.detach().float()
        x_T = self._model_input(z)
        mask_args = {}
        if mask is not None:
            if x0 is None or x0.shape != z.shape:
                raise ValueError("Masked editing needs the original four latents x0 matching zT")
            keep = _prepare_mask(mask, z).expand(4, -1, -1, -1)
            mask_args["mask"] = torch.cat([keep, torch.zeros_like(keep[:1])])
            mask_args["x0"] = self._model_input(x0.to(z))
            if trajectory is not None:
                if trajectory.shape != (len(self.timesteps) + 1, *z.shape):
                    raise ValueError("Provide the source trajectory including both endpoints")
                mask_args["mask_trajectory"] = torch.cat(
                    [trajectory, torch.zeros_like(trajectory[:, :1])], dim=1,
                )

        result, history = self.sampler.ddim_sampling(
            cond=cond, shape=x_T.shape, x_T=x_T,
            unconditional_conditioning=uncond, unconditional_guidance_scale=guidance,
            step_params=self._restore_params(phase, z, uncond, guidance, source, source_cond),
            log_every_t=1 if return_trajectory else 100,
            **mask_args,
        )
        if return_trajectory:
            path = torch.stack([x[:4] for x in reversed(history["x_inter"])])
            return result[:4], path.cpu()
        return result[:4]

