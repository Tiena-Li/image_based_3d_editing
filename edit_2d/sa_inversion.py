"""Replay MIEdit's SA-Solver inversion on ImageDream's VP noise schedule."""

import torch


def invert_and_edit(latent, predict, source_cond, target_cond, betas, steps, seed, mask=None,
                    mask_first_step_only=False, on_clean_prediction=None, mask_start_step=1):
    from MIEdit.scheduling_MIEdit_SD3_5 import SASolverScheduler

    scheduler = SASolverScheduler(trained_betas=betas, num_train_timesteps=len(betas),
                                 use_flow_sigmas=False, prediction_type="epsilon")
    scheduler.set_timesteps(steps, device=latent.device)
    timesteps = scheduler.timesteps.flip(0)
    alpha = scheduler.alphas_cumprod[timesteps.cpu()].to(latent).view(-1, 1, 1, 1, 1)
    generator = torch.Generator(device=latent.device).manual_seed(seed)
    noise = torch.randn(latent.shape, generator=generator, device=latent.device, dtype=latent.dtype)
    trajectory = torch.cat((latent[None], alpha.sqrt() * latent + (1 - alpha).sqrt() * noise))
    predictions = [scheduler.convert_model_output(
        predict(sample, step, source_cond), sample=sample, timestep=step[None], k=steps - index - 1,
    ) for index, (step, sample) in enumerate(zip(timesteps, trajectory[1:]))]

    endpoints = torch.cat((timesteps.new_zeros(1), timesteps))
    predictor_noises, corrector_noises = [], []
    for index in range(steps):
        _, _, first, second, _ = scheduler.invert(
            rela=trajectory[index + 1], model_output_list=predictions, sample=trajectory[index],
            k=steps - index - 1, zhengxu=index + 1, timestep=endpoints[index],
            xTtimestep=endpoints[index + 1], x_0=latent,
        )
        predictor_noises.append(first)
        corrector_noises.append(second)

    source_path = []

    def replay(condition, record=False, preserve=False, target=False):
        scheduler.set_timesteps(steps, device=latent.device)
        value = trajectory[-1]
        for index, step in enumerate(scheduler.timesteps):
            prediction = predict(value, step, condition)
            if on_clean_prediction is not None and target:
                alpha_bar = scheduler.alphas_cumprod[int(step)].to(value)
                clean = (value - (1 - alpha_bar).sqrt() * prediction) / alpha_bar.sqrt()
                on_clean_prediction("masked" if preserve else "pure", index + 1, int(step), clean)
            value = scheduler.step(
                prediction, step, value, noise1=predictor_noises[-1 - index],
                noise2=corrector_noises[-index] if index > 0 else 0,
            ).prev_sample
            if preserve and index + 1 >= mask_start_step and (not mask_first_step_only or index == 0):
                value = torch.where(mask, value, source_path[index])
            if record:
                source_path.append(value)
        if not torch.isfinite(value).all():
            raise RuntimeError("Non-finite MIEdit SA-Solver replay")
        return value

    reconstruction = replay(source_cond, record=mask is not None)
    edit = replay(target_cond, target=True) if target_cond is not None else None
    masked_edit = replay(target_cond, preserve=True, target=True) if mask is not None else None
    if masked_edit is not None and not mask_first_step_only:
        assert torch.equal(masked_edit.masked_select(~mask), reconstruction.masked_select(~mask))
    return reconstruction, edit, masked_edit, dict(
        start=trajectory[-1].cpu(), timesteps=timesteps.cpu(),
        noise1=torch.stack(predictor_noises).cpu(), noise2=torch.stack(corrector_noises).cpu(),
    )
