"""Replay MIEdit's SA-Solver inversion on ImageDream's VP noise schedule."""

import torch


@torch.inference_mode()
def edit_rendered_views(views, args):
    import numpy as np
    from PIL import Image

    # Set step number and prepare gt_mask
    args = args if isinstance(args, dict) else vars(args)
    steps = args.get('steps', args.get('inversion_steps'))
    steps = 27 if steps is None else steps
    if not 1 <= args["mask_start_step"] <= steps:
        raise ValueError("Mask start step must be within the denoising steps")
    mask = None
    if args["w_gt_mask"] is not None:
        masks = []
        for index in range(4):
            path = args["w_gt_mask"] / f"mask_{index:03d}.png"
            if not path.is_file():
                raise ValueError(f"Missing union mask: {path}")
            with Image.open(path) as image:
                if image.size != (256, 256):
                    raise ValueError(f"Expected a 256x256 aligned mask: {path}")
                masks.append(np.asarray(image.convert("L")) > 127)
        pixel_mask = torch.from_numpy(np.stack(masks)).to(views.latent.device)[:, None]
        mask = torch.nn.functional.adaptive_max_pool2d(pixel_mask.float(), views.latent.shape[-2:]).bool()
        if not mask.flatten(1).any(dim=1).all():
            raise ValueError("Each union mask must cover at least one latent cell")

    predict = views.predict
    if views.target is None:
        negative = dict(views.source_cond, context=views.model.get_learned_conditioning([""]).repeat(5, 1, 1),
                        ip=torch.zeros_like(views.source_cond["ip"]), ip_img=torch.zeros_like(views.source_cond["ip_img"]))

        def predict(value, step, conditioning):
            baseline = views.predict(value, step, negative)
            conditional = views.predict(value, step, conditioning)
            return baseline + 1.6 * (conditional - baseline)

    reconstruction, edit, masked_edit, inversion = invert_and_edit(
        views.latent, predict, views.source_cond, views.target_cond,
        views.betas, steps, 42 if args["seed"] is None else args["seed"], mask=mask,
        mask_first_step_only=args["mask_first_step_only"], mask_start_step=args["mask_start_step"],
        on_clean_prediction=views.save_clean_prediction if args["save_clean_steps"] else None,
        on_phase=views.set_attention_phase,
    )
    return views.save(reconstruction, edit, "sde_inversion.pt", inversion, masked_edit=masked_edit)


def invert_and_edit(latent, predict, source_cond, target_cond, betas, steps, seed, mask=None,
                    mask_first_step_only=False, on_clean_prediction=None, mask_start_step=1, on_phase=None):
    from MIEdit.scheduling_MIEdit_SD3_5 import SASolverScheduler

    # Initialize SA-Solver
    scheduler = SASolverScheduler(trained_betas=betas, num_train_timesteps=len(betas),
                                 use_flow_sigmas=False, prediction_type="epsilon")
    scheduler.set_timesteps(steps, device=latent.device)
    timesteps = scheduler.timesteps.flip(0)

    # Get noise coeff from scheduler
    alpha = scheduler.alphas_cumprod[timesteps.cpu()].to(latent).view(-1, 1, 1, 1, 1)

    # Generate Gaussian noise, shared for all inversion timesteps
    generator = torch.Generator(device=latent.device).manual_seed(seed)
    noise = torch.randn(latent.shape, generator=generator, device=latent.device, dtype=latent.dtype)

    # Add noise to latent(4 source views)
    trajectory = torch.cat((latent[None], alpha.sqrt() * latent + (1 - alpha).sqrt() * noise))

    # 
    if on_phase is not None:
        on_phase("inversion")
    predictions = [scheduler.convert_model_output( # convert noise prediction to clean latent x0^ prediction
        predict(sample, step, source_cond),  # given noisy latent and source condition, predict noise each step
        sample=sample,                       # each sample in trajectory
        timestep=step[None],                 # the current timestep
        k=steps - index - 1,                 # corresponding index in the reversed scheduler timesteps
    ) for index, (step, sample) in enumerate(zip(timesteps, trajectory[1:]))] # noisy 4-view latents, not contain x0

    # Add t=0 as the starting point of the inversion trajectory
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

    if on_phase is not None:
        on_phase("reconstruction")
    reconstruction = replay(source_cond, record=mask is not None)
    if on_phase is not None:
        on_phase("edit")
    edit = replay(target_cond, target=True) if target_cond is not None else None
    if on_phase is not None:
        on_phase("masked_edit")
    masked_edit = replay(target_cond, preserve=True, target=True) if mask is not None else None
    if masked_edit is not None and not mask_first_step_only:
        assert torch.equal(masked_edit.masked_select(~mask), reconstruction.masked_select(~mask))
    return reconstruction, edit, masked_edit, dict(
        start=trajectory[-1].cpu(), timesteps=timesteps.cpu(),
        noise1=torch.stack(predictor_noises).cpu(), noise2=torch.stack(corrector_noises).cpu(),
    )
