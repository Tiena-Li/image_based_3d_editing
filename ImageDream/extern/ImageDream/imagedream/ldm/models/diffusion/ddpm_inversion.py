"""DDPM inversions for four ImageDream views, with explicit per-step noises.

The edit-friendly variant implements Algorithm 1 / equations (5)-(6) of
Huberman-Spiegelglas et al., CVPR 2024: https://arxiv.org/abs/2304.06140.
All noise sequences use increasing ``timesteps`` order. Reverse noises have
an unused zero entry for the final deterministic step; forward noises do not.
Trajectories are stored
on CPU in clean-to-noisy order: [endpoint, x_t0, ..., x_tS].
"""

import torch
from tqdm.auto import tqdm

from imagedream.ldm.models.diffusion.ddim_inversion import (
    _prepare_mask, ImageDreamDDIMInversion
)
from imagedream.ldm.models.diffusion.ddpm import (
    DDPMSampler
)

def validate_noise_sequence(values, steps, shape, name="noises"):
    if values is None:
        return None

    if not isinstance(values, (torch.Tensor, list, tuple)):
        raise ValueError(f"{name}: expected a tensor, list or tuple")

    if torch.is_tensor(values) and values.ndim == 0:
        raise ValueError(f"{name}: expected a sequence of {steps} tensors")

    if len(values) != steps:
        raise ValueError(f"{name}: expected {steps} elements, got {len(values)}")

    result = []
    for i, value in enumerate(values):
        value = torch.as_tensor(value)

        if tuple(value.shape) != tuple(shape):
            raise ValueError(
                f"{name}[{i}]: expected shape {tuple(shape)}, "
                f"got {tuple(value.shape)}"
            )

        if value.is_complex() or not torch.isfinite(value).all():
            raise ValueError(f"{name}[{i}]: expected finite real values")

        result.append(value)

    return tuple(result)

def _latent(value, name):
    if not torch.is_tensor(value) or value.ndim != 4 or value.shape[:2] != (4, 4):
        raise ValueError(f"Expected {name} of shape [4,4,H,W]")
    result = value.detach().float().clone()
    if min(result.shape[-2:]) < 1 or not torch.isfinite(result).all():
        raise ValueError(f"{name} must have nonempty spatial dimensions and finite values")
    return result


def _noises(values, steps, z, name, generator=None):
    sequence = validate_noise_sequence(values, steps, z.shape, name=name)
    if sequence is None:
        return torch.randn((steps, *z.shape), device=z.device, dtype=z.dtype, generator=generator)
    result = torch.stack([value.detach().to(z) for value in sequence])
    if not torch.isfinite(result).all():
        raise ValueError(f"{name} must remain finite after conversion to float32")
    return result


class ImageDreamDDPMInversion(ImageDreamDDIMInversion):
    """Approximate DDPM inverse with prescribed reverse-process noises.

    Epsilon is evaluated at the available cleaner endpoint, as in DDIM
    inversion, so reconstruction is approximate for a general denoiser.
    ``invert`` returns (zT, CPU trajectory, CPU reverse noises). Pass these
    same noises explicitly to ``reconstruct`` or replace any of them by hand.
    """

    method = "ddpm"
    sampler_cls = DDPMSampler

    def _alphas(self, z):
        return self.sampler.ddim_alphas.to(z), self.sampler.ddim_alphas_prev.to(z)

    def _reverse_mean(self, z, index, cond, uncond, guidance, cond_kwargs=None):
        alphas, previous = self._alphas(z)
        a = alphas[index]
        eps = self._eps(z, self.timesteps[index], cond, uncond, guidance, cond_kwargs)
        pred_z0 = (z - (1 - a).sqrt() * eps) / a.sqrt()
        if index == 0:
            return pred_z0, z.new_zeros(())
        return self.sampler.ddpm_posterior(a, previous[index], z, pred_z0)

    @torch.no_grad()
    def invert(self, z0, cond, uncond=None, guidance=1.0, *, noises=None, generator=None,
               source=None, source_cond=None):
        """Invert with reverse noises [S,4,4,H,W], sampled only if omitted.

        ``noises[i]`` belongs to ``timesteps[i]``; noises[0] has no effect.
        A local ``torch.Generator`` controls sampling when noises is None.
        For attention transfer, align source with trajectory[:-1].
        """
        z = _latent(z0, "z0")
        noises = _noises(noises, len(self.timesteps), z, "noises", generator)
        noises[0].zero_()
        trajectory = [z.cpu().clone()]
        alphas, previous = self._alphas(z)
        params = self._step_params("inversion", z, uncond, guidance, source, source_cond)
        times = self._model_timesteps("inversion")
        for index, source_t in enumerate(tqdm(times, desc="DDPM inversion")):
            scale, cond_kwargs = next(params)
            eps = self._eps(z, source_t, cond, uncond, scale, cond_kwargs)
            a, b = alphas[index], previous[index]
            retention = a / b
            variance = (1 - retention) * (1 - b) / (1 - a)
            # Invert mu(x_t) + sigma * noise with epsilon held fixed at x_s.
            z = retention.sqrt() * (z - variance.sqrt() * noises[index]) + (
                (1 - retention) / (1 - a).sqrt()
            ) * eps
            trajectory.append(z.cpu().clone())
        return z, torch.stack(trajectory), noises.cpu()

    @torch.no_grad()
    def reconstruct(
        self, zT, cond, uncond=None, guidance=1.0, *, noises,
        mask=None, x0=None, trajectory=None, phase="restore", source=None, source_cond=None,
        return_trajectory=False,
    ):
        """Denoise with explicit reverse noises; never draw additional noise.

        White mask values preserve the saved source trajectory and, at the
        endpoint, x0. Masked editing requires both trajectory and original x0.
        No stochastic q_sample calls are used, so masked edits are repeatable.
        Attention source follows model call order, e.g. trajectory[1:].flip(0).
        """
        z = _latent(zT, "zT")
        if noises is None:
            raise ValueError("Reconstruction requires saved or manually supplied noises")
        noises = _noises(noises, len(self.timesteps), z, "noises")
        keep = None
        if mask is not None:
            if x0 is None or trajectory is None:
                raise ValueError("Masked DDPM editing requires original x0 and saved trajectory")
            x0 = _latent(x0, "x0").to(z)
            if x0.shape != z.shape:
                raise ValueError("x0 must match zT")
            path = validate_noise_sequence(trajectory, len(self.timesteps) + 1, z.shape, name="trajectory")
            path = tuple(value.detach().to(z) for value in path)
            if any(not torch.isfinite(value).all() for value in path):
                raise ValueError("trajectory must remain finite after conversion to float32")
            keep = _prepare_mask(mask, z)
            z = keep * path[-1].to(z) + (1 - keep) * z

        params = self._restore_params(phase, z, uncond, guidance, source, source_cond)
        history = [z] if return_trajectory else None
        for index in tqdm(range(len(self.timesteps) - 1, -1, -1), desc="DDPM reconstruction"):
            scale, cond_kwargs = next(params)
            mean, variance = self._reverse_mean(z, index, cond, uncond, scale, cond_kwargs)
            z = mean + variance.sqrt() * noises[index]
            if keep is not None:
                preserved = x0 if index == 0 else path[index].to(z)
                z = keep * preserved + (1 - keep) * z
            if history is not None:
                history.append(z)
        if history is not None:
            return z, torch.stack(history[::-1]).cpu()
        return z


class ImageDreamEditFriendlyDDPMInversion(ImageDreamDDPMInversion):
    """Edit-Friendly DDPM inversion (CVPR 2024, Algorithm 1), eta=1.

    Construct independent noisy views of the SAME original z0 (not a Markov
    forward chain), then recover the reverse noises with the source prompt.
    Replay those noises with different conditions for editing. Recovered
    noises are correlated and need not have unit variance; do not normalize.

    As in the paper's zero-variance endpoint convention, noise[0]=0. All
    positive-variance transitions reconstruct the auxiliary trajectory to
    float precision. The final deterministic denoiser can retain prediction
    error relative to the input z0. trajectory[0] stores that actual endpoint,
    so keep the original z0 separately when saving an inversion.
    """

    method = "edit_friendly_ddpm"

    def _inversion_timesteps(self):
        # Reverse noises are recovered from the noisiest auxiliary view first.
        return self.timesteps[::-1]

    @torch.no_grad()
    def invert(self, z0, cond, uncond=None, guidance=1.0, *, forward_noises=None, generator=None,
               source=None, source_cond=None):
        """Return (zT, CPU trajectory, CPU recovered reverse noises).

        forward_noises: independent auxiliary epsilons [S,4,4,H,W] in
        ascending time order. Each x_t = sqrt(alpha_t)*z0 + sqrt(1-alpha_t)*eps_t.
        These are different from the recovered reverse noises returned here.
        Supplying every forward noise avoids all random draws.
        Attention source is in descending time order, e.g. trajectory[1:].flip(0).
        """
        z0 = _latent(z0, "z0")
        count = len(self.timesteps)
        forward = _noises(forward_noises, count, z0, "forward_noises", generator)
        alphas, _ = self._alphas(z0)
        trajectory = [z0.cpu().clone()]
        for index, a in enumerate(alphas):
            z = a.sqrt() * z0 + (1 - a).sqrt() * forward[index]
            trajectory.append(z.cpu())
        del forward
        noises = torch.zeros((count, *z0.shape), dtype=z0.dtype, device="cpu")

        # The direction matters: carry the corrected x_s into the next model
        # call so floating-point roundoff does not accumulate on reconstruction.
        params = self._step_params("inversion", z0, uncond, guidance, source, source_cond)
        for index in tqdm(range(count - 1, -1, -1), desc="Edit-Friendly DDPM inversion"):
            z = trajectory[index + 1].to(z0)
            scale, cond_kwargs = next(params)
            mean, variance = self._reverse_mean(z, index, cond, uncond, scale, cond_kwargs)
            if index > 0:
                noise = (trajectory[index].to(z0) - mean) / variance.sqrt()
                noises[index] = noise.cpu()
                trajectory[index] = (mean + variance.sqrt() * noise).cpu()
            else:
                # sigma=0: dividing would create NaNs, and no noise can correct
                # the last prediction. Keep its actual clean endpoint instead.
                trajectory[0] = mean.cpu()
        trajectory = torch.stack(trajectory)
        return trajectory[-1].to(z0), trajectory, noises
