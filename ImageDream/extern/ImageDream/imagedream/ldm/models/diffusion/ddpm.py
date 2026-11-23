"""Fixed-small-variance DDPM sampling with ImageDream's DDIMSampler interface."""

import numpy as np
import torch
import torch.nn.functional as F

from tqdm import tqdm

from imagedream.ldm.modules.diffusionmodules.util import extract_into_tensor, noise_like


class DDPMSampler(object):
    """Ancestral DDPM on the full training grid or on S selected noise levels.

    The public sampling arguments follow ImageDream. The DDIM eta argument
    has no effect on the DDPM posterior.
    """

    def __init__(self, model, schedule="linear", **kwargs):
        self.model = model
        self.ddpm_num_timesteps = model.num_timesteps
        self.schedule = schedule

    def register_buffer(self, name, attr):
        if torch.is_tensor(attr):
            attr = attr.to(self.model.betas.device)
        setattr(self, name, attr)

    def make_schedule(self, ddim_num_steps, ddim_discretize="uniform", ddim_eta=0.0, verbose=True):
        count = ddim_num_steps
        total = self.ddpm_num_timesteps
        if not isinstance(count, (int, np.integer)) or not 1 <= count <= total:
            raise ValueError(f"Number of sampling steps must be between 1 and {total}")
        if ddim_discretize not in ("uniform", "quad"):
            raise ValueError(f"Unknown discretization: {ddim_discretize}")

        # Retain both ends of the training grid (just the noisiest for S=1).
        # Reserving one distinct index per step also avoids duplicates on a quadratic grid.
        fraction = np.linspace(0.0, 1.0, count) if count > 1 else np.ones(1)
        if ddim_discretize == "quad":
            fraction = fraction**2
        times = np.arange(count) + np.rint((total - count) * fraction).astype(np.int64)
        self.register_buffer("ddim_timesteps", times)
        full = self.model.alphas_cumprod
        self.register_buffer("ddim_alphas", full[torch.as_tensor(times, device=full.device)])
        self.register_buffer("ddim_alphas_prev", torch.cat((full.new_ones(1), self.ddim_alphas[:-1])))
        self.register_buffer("ddim_sqrt_one_minus_alphas", (1 - self.ddim_alphas).sqrt())
        # Used by stochastic_encode(..., use_original_steps=True).
        self.register_buffer("sqrt_alphas_cumprod", full.sqrt())
        self.register_buffer("sqrt_one_minus_alphas_cumprod", (1 - full).sqrt())
        if verbose:
            print(f"DDPM sampling on {count} of {total} training timesteps")

    @torch.no_grad()
    def sample(
        self,
        S,
        batch_size,
        shape,
        conditioning=None,
        callback=None,
        normals_sequence=None,
        img_callback=None,
        quantize_x0=False,
        eta=0.0,
        mask=None,
        x0=None,
        temperature=1.0,
        noise_dropout=0.0,
        score_corrector=None,
        corrector_kwargs=None,
        verbose=True,
        x_T=None,
        log_every_t=100,
        unconditional_guidance_scale=1.0,
        unconditional_conditioning=None,
        # this has to come in the same format as the conditioning, # e.g. as encoded tokens, ...
        **kwargs,
    ):
        if conditioning is not None:
            if isinstance(conditioning, dict):
                cbs = conditioning[list(conditioning.keys())[0]].shape[0]
                if cbs != batch_size:
                    print(
                        f"Warning: Got {cbs} conditionings but batch-size is {batch_size}"
                    )
            else:
                if conditioning.shape[0] != batch_size:
                    print(
                        f"Warning: Got {conditioning.shape[0]} conditionings but batch-size is {batch_size}"
                    )

        self.make_schedule(ddim_num_steps=S, ddim_eta=eta, verbose=verbose)
        # sampling
        C, H, W = shape
        size = (batch_size, C, H, W)

        samples, intermediates = self.ddpm_sampling(
            conditioning,
            size,
            callback=callback,
            img_callback=img_callback,
            quantize_denoised=quantize_x0,
            mask=mask,
            x0=x0,
            ddim_use_original_steps=False,
            noise_dropout=noise_dropout,
            temperature=temperature,
            score_corrector=score_corrector,
            corrector_kwargs=corrector_kwargs,
            x_T=x_T,
            log_every_t=log_every_t,
            unconditional_guidance_scale=unconditional_guidance_scale,
            unconditional_conditioning=unconditional_conditioning,
            **kwargs,
        )
        return samples, intermediates

    @torch.no_grad()
    def ddpm_sampling(
        self,
        cond,
        shape,
        x_T=None,
        ddim_use_original_steps=False,
        callback=None,
        timesteps=None,
        quantize_denoised=False,
        mask=None,
        x0=None,
        img_callback=None,
        log_every_t=100,
        temperature=1.0,
        noise_dropout=0.0,
        score_corrector=None,
        corrector_kwargs=None,
        unconditional_guidance_scale=1.0,
        unconditional_conditioning=None,
        **kwargs,
    ):
        device = self.model.betas.device
        b = shape[0]
        if x_T is None:
            img = torch.randn(shape, device=device)
        else:
            img = x_T

        grid = np.arange(self.ddpm_num_timesteps) if ddim_use_original_steps else self.ddim_timesteps
        if timesteps is not None:
            if not isinstance(timesteps, (int, np.integer)) or not 0 <= timesteps <= len(grid):
                raise ValueError(f"timesteps must be a count between 0 and {len(grid)}")
            grid = grid[:timesteps]

        intermediates = {"x_inter": [img], "pred_x0": [img]}
        time_range = np.flip(grid)
        total_steps = len(grid)
        iterator = tqdm(time_range, desc="DDPM Sampler", total=total_steps)
        for i, step in enumerate(iterator):
            index = total_steps - i - 1
            ts = torch.full((b,), step, device=device, dtype=torch.long)

            if mask is not None:
                if x0 is None:
                    raise ValueError("Masked sampling requires x0")
                img_orig = self.model.q_sample(x0, ts)
                img = img_orig * mask + (1.0 - mask) * img

            outs = self.p_sample_ddpm(
                img,
                cond,
                ts,
                index=index,
                use_original_steps=ddim_use_original_steps,
                quantize_denoised=quantize_denoised,
                temperature=temperature,
                noise_dropout=noise_dropout,
                score_corrector=score_corrector,
                corrector_kwargs=corrector_kwargs,
                unconditional_guidance_scale=unconditional_guidance_scale,
                unconditional_conditioning=unconditional_conditioning,
                **kwargs,
            )
            img, pred_x0 = outs
            if callback:
                callback(i)
            if img_callback:
                img_callback(pred_x0, i)

            if index % log_every_t == 0 or index == total_steps - 1:
                intermediates["x_inter"].append(img)
                intermediates["pred_x0"].append(pred_x0)

        return img, intermediates

    @torch.no_grad()
    def ddpm_posterior(self, alpha_t, alpha_s, x_t, pred_x0):
        # alpha_t and alpha_s are cumulative alphas. Their ratio is the retention
        # over this particular interval, including when it spans many training steps.
        retention = alpha_t / alpha_s
        beta = 1 - retention
        mean = (alpha_s.sqrt() * beta * pred_x0 + retention.sqrt() * (1 - alpha_s) * x_t) / (1 - alpha_t)
        variance = beta * (1 - alpha_s) / (1 - alpha_t)
        return mean, variance

    @torch.no_grad()
    def p_sample_ddpm(
        self, x, c, t, index, repeat_noise=False, use_original_steps=False,
        quantize_denoised=False, temperature=1.0, noise_dropout=0.0,
        score_corrector=None, corrector_kwargs=None, unconditional_guidance_scale=1.0,
        unconditional_conditioning=None, dynamic_threshold=None, **kwargs,
    ):
        """Draw x_s from q(x_s | x_t, predicted x_0). One reverse DDPM step."""
        if dynamic_threshold is not None:
            raise NotImplementedError("Dynamic thresholding is unsupported in native ImageDream")
        if unconditional_conditioning is None or unconditional_guidance_scale == 1.0:
            # ImageDream may overwrite the reference slot in place.
            prediction = self.model.apply_model(x.clone(), t, c)
        else:
            x_in = torch.cat([x] * 2)
            t_in = torch.cat([t] * 2)
            if isinstance(c, dict):
                assert isinstance(unconditional_conditioning, dict)
                c_in = dict()
                for k in c:
                    if isinstance(c[k], list):
                        c_in[k] = [
                            torch.cat([unconditional_conditioning[k][i], c[k][i]])
                            for i in range(len(c[k]))
                        ]
                    elif isinstance(c[k], torch.Tensor):
                        c_in[k] = torch.cat([unconditional_conditioning[k], c[k]])
                    else:
                        assert c[k] == unconditional_conditioning[k]
                        c_in[k] = c[k]
            elif isinstance(c, list):
                c_in = list()
                assert isinstance(unconditional_conditioning, list)
                for i in range(len(c)):
                    c_in.append(torch.cat([unconditional_conditioning[i], c[i]]))
            else:
                c_in = torch.cat([unconditional_conditioning, c])
            model_uncond, model_t = self.model.apply_model(x_in, t_in, c_in).chunk(2)
            prediction = model_uncond + unconditional_guidance_scale * (
                model_t - model_uncond
            )

        if use_original_steps:
            alpha_t = self.model.alphas_cumprod[index]
            alpha_s = self.model.alphas_cumprod_prev[index]
        else:
            alpha_t = self.ddim_alphas[index]
            alpha_s = self.ddim_alphas_prev[index]

        parameterization = self.model.parameterization
        if score_corrector is not None:
            if parameterization != "eps":
                raise ValueError("Score correction requires epsilon prediction")
            prediction = score_corrector.modify_score(self.model, prediction, x, t, c, **(corrector_kwargs or {}))
        if parameterization == "eps":
            pred_x0 = (x - (1 - alpha_t).sqrt() * prediction) / alpha_t.sqrt()
        elif parameterization == "v":
            pred_x0 = self.model.predict_start_from_z_and_v(x, t, prediction)
        elif parameterization == "x0":
            pred_x0 = prediction
        else:
            raise ValueError(f"Unknown model parameterization: {parameterization}")
        if quantize_denoised:
            pred_x0, *_ = self.model.first_stage_model.quantize(pred_x0)
        if index == 0:
            return pred_x0, pred_x0

        mean , variance = self.ddpm_posterior(alpha_t, alpha_s, x, pred_x0)
        noise = noise_like(x.shape, x.device, repeat_noise)
        if noise_dropout > 0:
            noise = F.dropout(noise, p=noise_dropout)
        return mean + variance.sqrt() * temperature * noise, pred_x0

    @torch.no_grad()
    def stochastic_encode(self, x0, t, use_original_steps=False, noise=None):
        # fast, but does not allow for exact reconstruction
        # t serves as an index to gather the correct alphas
        if use_original_steps:
            sqrt_alphas_cumprod = self.sqrt_alphas_cumprod
            sqrt_one_minus_alphas_cumprod = self.sqrt_one_minus_alphas_cumprod
        else:
            sqrt_alphas_cumprod = torch.sqrt(self.ddim_alphas)
            sqrt_one_minus_alphas_cumprod = self.ddim_sqrt_one_minus_alphas

        if noise is None:
            noise = torch.randn_like(x0)
        return (
            extract_into_tensor(sqrt_alphas_cumprod, t, x0.shape) * x0
            + extract_into_tensor(sqrt_one_minus_alphas_cumprod, t, x0.shape) * noise
        )

    @torch.no_grad()
    def decode(
        self,
        x_latent,
        cond,
        t_start,
        unconditional_guidance_scale=1.0,
        unconditional_conditioning=None,
        use_original_steps=False,
        **kwargs,
    ):
        timesteps = (
            np.arange(self.ddpm_num_timesteps)
            if use_original_steps
            else self.ddim_timesteps
        )
        timesteps = timesteps[:t_start]

        time_range = np.flip(timesteps)
        total_steps = timesteps.shape[0]

        iterator = tqdm(time_range, desc="Decoding image", total=total_steps)
        x_dec = x_latent
        for i, step in enumerate(iterator):
            index = total_steps - i - 1
            ts = torch.full(
                (x_latent.shape[0],), step, device=x_latent.device, dtype=torch.long
            )
            x_dec, _ = self.p_sample_ddpm(
                x_dec,
                cond,
                ts,
                index=index,
                use_original_steps=use_original_steps,
                unconditional_guidance_scale=unconditional_guidance_scale,
                unconditional_conditioning=unconditional_conditioning,
                **kwargs,
            )
        return x_dec
