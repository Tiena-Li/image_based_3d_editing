"""Paired deterministic DDIM inversion/sampling for ImageDream pixel mode.

One object, four target views. Uses its own matched time grid and a clean
endpoint alpha=1. Do not pass its output to stock DDIMSampler.sample with
a different grid. Inversion is approximate, not an exact numerical inverse.
"""
import torch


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
        for target_t in self.timesteps:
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
        for source_t, target_t in reversed(list(zip(self.timesteps, previous))):
            eps = self._eps(z, source_t, cond, uncond, guidance)
            z = self._step(z, eps, source_t, target_t)
        return z
