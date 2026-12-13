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

