"""MIEdit SA-Solver and four-view editing for ImageDream."""
import sys

import torch

from .imagedream_views import resolve_imagedream_root

if "imagedream" not in sys.modules:
    root = str(resolve_imagedream_root())
    if root not in sys.path:
        sys.path.insert(0, root)

from imagedream.ldm.models.diffusion.ddim_inversion import ImageDreamDDIMInversion, _prepare_mask


class ImageDreamSAInversion(ImageDreamDDIMInversion):
    """Reuse ImageDream's four-view epsilon prediction and CFG convention."""

    method = "sa"

    def __init__(self, model=None, steps=27, *, predict=None, betas=None):
        from MIEdit.scheduling_MIEdit_SD3_5 import SASolverScheduler

        if model is not None:
            if predict is not None or betas is not None:
                raise ValueError("Supply either model or predict and betas")
            if model.parameterization != "eps":
                raise ValueError("SA requires epsilon prediction")
            betas = model.betas
        elif not callable(predict) or betas is None:
            raise ValueError("SA requires a model or both predict and betas")
        if not 2 <= steps <= len(betas):
            raise ValueError("SA needs between 2 and len(betas) steps")
        self.model = model
        self.predict = predict
        self.steps = steps
        self.sampler = SASolverScheduler(
            trained_betas=torch.as_tensor(betas).detach().cpu().numpy(),
            num_train_timesteps=len(betas),
            use_flow_sigmas=False, prediction_type="epsilon",
        )
        self.sampler.set_timesteps(steps)
        self._init_schedules()

    def _model_input(self, z):
        # A custom predictor takes four views and handles its own reference slot.
        return z if self.predict is not None else super()._model_input(z)

    def _eps(self, z, t, cond, uncond, guidance, cond_kwargs=None):
        if guidance != 1 and uncond is None:
            raise ValueError("CFG requires uncond")
        if self.predict is None:
            return super()._eps(z, t, cond, uncond, guidance, cond_kwargs)
        if guidance == 1:
            return self.predict(z, t, cond, **(cond_kwargs or {}))
        baseline = self.predict(z, t, uncond)
        prediction = self.predict(z, t, cond, **(cond_kwargs or {}))
        return baseline + guidance * (prediction - baseline)

    @property
    def timesteps(self):
        return self.sampler.timesteps.flip(0).tolist()

    def _inversion_timesteps(self):
        # SA evaluates each noisy view in path[1:] at its own timestep.
        return self.timesteps

    @property
    def clean_endpoint_alpha(self):
        return 1.0

    @torch.no_grad()
    def invert(self, z0, cond, uncond=None, guidance=1.0, *, generator=None,
               source=None, source_cond=None):
        """Return zT, clean-to-noisy trajectory and (predictor, corrector) noises.

        For attention transfer, align source with trajectory[1:].
        """
        if z0.ndim != 4 or z0.shape[:2] != (4, 4):
            raise ValueError("Expected z0 of shape [4,4,H,W]")
        scheduler = self.sampler
        scheduler.set_timesteps(self.steps, device=z0.device)
        times = scheduler.timesteps.flip(0)
        params = self._step_params("inversion", z0, uncond, guidance, source, source_cond)
        alpha = scheduler.alphas_cumprod[times.cpu()].to(z0).view(-1, 1, 1, 1, 1)
        # SA uses a single shared noise sample across the forward trajectory.
        noise = torch.randn(z0.shape, generator=generator, device=z0.device, dtype=z0.dtype)
        path = torch.cat((z0[None], alpha.sqrt() * z0 + (1 - alpha).sqrt() * noise))
        predictions = []
        for i, (t, z) in enumerate(zip(times, path[1:])):
            scale, cond_kwargs = next(params)
            eps = self._eps(z, t, cond, uncond, scale, cond_kwargs)
            predictions.append(scheduler.convert_model_output(
                eps, sample=z,
                timestep=t[None], k=self.steps - i - 1,
            ))
        endpoints = torch.cat((times.new_zeros(1), times))
        predictor, corrector = [], []
        for i in range(self.steps):
            _, _, first, second, _ = scheduler.invert(
                rela=path[i + 1], model_output_list=predictions, sample=path[i],
                k=self.steps - i - 1, zhengxu=i + 1, timestep=endpoints[i],
                xTtimestep=endpoints[i + 1], x_0=z0,
            )
            predictor.append(first)
            corrector.append(second)
        return path[-1].clone(), path.cpu(), (torch.stack(predictor).cpu(), torch.stack(corrector).cpu())

    @torch.no_grad()
    def reconstruct(self, zT, cond, uncond=None, guidance=1.0, *, noises,
                    mask=None, x0=None, trajectory=None, mask_start_step=1,
                    mask_first_step_only=False, return_trajectory=False,
                    on_clean_prediction=None, phase="restore", source=None, source_cond=None):
        """White preserves the clean-to-noisy trajectory. Return a replay path on request.

        Attention source follows model call order, e.g. trajectory[1:].flip(0).
        """
        if not 1 <= mask_start_step <= self.steps:
            raise ValueError("Mask start step must be within the denoising steps")
        if noises is None or len(noises) != 2 or any(n.shape != (self.steps, *zT.shape) for n in noises):
            raise ValueError("Expected predictor and corrector noises of shape [steps, *zT.shape]")
        if mask is not None:
            if trajectory is None or trajectory.shape != (self.steps + 1, *zT.shape):
                raise ValueError("Provide the source trajectory including both endpoints")
        if mask is not None and (x0 is None or x0.shape != zT.shape):
            raise ValueError("Masked replay requires x0 matching zT")
        keep = _prepare_mask(mask, zT) if mask is not None else None
        predictor, corrector = (n.to(zT) for n in noises)
        scheduler = self.sampler
        scheduler.set_timesteps(self.steps, device=zT.device)
        params = self._restore_params(phase, zT, uncond, guidance, source, source_cond)
        value = zT
        path = [zT] if return_trajectory else None
        for i, step in enumerate(scheduler.timesteps):
            scale, cond_kwargs = next(params)
            prediction = self._eps(value, step, cond, uncond, scale, cond_kwargs)
            if on_clean_prediction is not None:
                alpha = scheduler.alphas_cumprod[int(step)].to(value)
                clean = (value - (1 - alpha).sqrt() * prediction) / alpha.sqrt()
                on_clean_prediction("masked" if keep is not None else "pure", i + 1, int(step), clean)
            # The corrector belongs to the preceding predictor, except at the first step.
            value = scheduler.step(
                prediction, step, value, noise1=predictor[-1-i],
                noise2=corrector[-i] if i else 0,
            ).prev_sample
            if keep is not None and i + 1 >= mask_start_step and (not mask_first_step_only or i == 0):
                preserved = x0 if i == self.steps - 1 else trajectory[-2-i]
                value = torch.lerp(value, preserved.to(value), keep)
            if path is not None:
                path.append(value)
        if not torch.isfinite(value).all():
            raise RuntimeError("Non-finite MIEdit SA-Solver replay")
        if path is not None:
            return value, torch.stack(path[::-1]).cpu()
        return value


@torch.inference_mode()
def edit_rendered_views(views, args):
    from edit_2d.attn1_control import PairedViewPredictor, make_schedule
    from edit_2d.mask_selector import MaskSelector
    from edit_2d.imagedream_views import unconditional_condition

    steps = 27 if args.inversion_steps is None else args.inversion_steps
    if not 1 <= args.mask_start_step <= steps:
        raise ValueError("Mask start step must be within the denoising steps")
    mask = MaskSelector(args.w_gt_mask).select(views) if args.w_gt_mask is not None else None
    predict = views.predict
    on_phase = getattr(views, "set_attention_phase", None) or getattr(views.model, "set_attention_phase", None)
    if views.target is None:
        negative = unconditional_condition(views.model, views.source_cond)

        def predict(value, step, conditioning):
            baseline = views.predict(value, step, negative)
            conditional = views.predict(value, step, conditioning)
            return baseline + 1.6 * (conditional - baseline)
    else:
        schedule = make_schedule(args)
        if schedule:
            predict = PairedViewPredictor(views, schedule, steps)
            on_phase = predict.set_attention_phase

    reconstruction, edit, masked_edit, inversion = invert_and_edit(
        views.latent, predict, views.source_cond, views.target_cond,
        views.betas, steps, 42 if args.seed is None else args.seed, mask=mask,
        mask_first_step_only=args.mask_first_step_only, mask_start_step=args.mask_start_step,
        on_clean_prediction=views.save_clean_prediction if args.save_clean_steps else None,
        on_phase=on_phase,
    )
    return views.save(reconstruction, edit, "sde_inversion.pt", inversion, masked_edit=masked_edit)


def invert_and_edit(latent, predict, source_cond, target_cond, betas, steps, seed, mask=None,
                    mask_first_step_only=False, on_clean_prediction=None, mask_start_step=1, on_phase=None):
    """Use the caller's prediction function, including any CFG it applies."""
    inverter = ImageDreamSAInversion(predict=predict, betas=betas, steps=steps)
    generator = torch.Generator(device=latent.device).manual_seed(seed)
    if on_phase is not None:
        on_phase("inversion")
    zT, _, noises = inverter.invert(latent, source_cond, generator=generator)

    if on_phase is not None:
        on_phase("reconstruction")
    result = inverter.reconstruct(zT, source_cond, noises=noises, return_trajectory=mask is not None)
    reconstruction, source_path = result if mask is not None else (result, None)

    if on_phase is not None:
        on_phase("edit")
    edit = None
    if target_cond is not None:
        edit = inverter.reconstruct(zT, target_cond, noises=noises, on_clean_prediction=on_clean_prediction)

    if on_phase is not None:
        on_phase("masked_edit")
    masked_edit = None
    if mask is not None:
        masked_edit = inverter.reconstruct(
            zT, target_cond, noises=noises, mask=1 - mask.to(zT), x0=reconstruction,
            trajectory=source_path, mask_first_step_only=mask_first_step_only,
            mask_start_step=mask_start_step, on_clean_prediction=on_clean_prediction,
        )

    state = dict(start=zT.cpu(), timesteps=torch.tensor(inverter.timesteps),
                 noise1=noises[0], noise2=noises[1])
    return reconstruction, edit, masked_edit, state
