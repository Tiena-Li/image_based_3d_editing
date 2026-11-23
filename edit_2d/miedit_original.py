"""Invert one source image with the MIEdit SA-Solver."""

import argparse
import re
import sys
from pathlib import Path

import torch
from PIL import Image


@torch.inference_mode()
def invert_source(pipe, image, prompt="", steps=27, seed=2):
    device = pipe.transformer.device
    scheduler = pipe.scheduler
    scheduler.set_timesteps(steps, device=device)
    timesteps = scheduler.timesteps.flip(0)
    generator = torch.Generator(device=device).manual_seed(seed)
    pixels = pipe.image_processor.preprocess(image, height=512, width=512)
    pixels = pixels.to(device=device, dtype=pipe.vae.dtype)
    latent = pipe.vae.encode(pixels).latent_dist.sample(generator)
    latent = (latent - pipe.vae.config.shift_factor) * pipe.vae.config.scaling_factor
    trajectory = scheduler.sample_xts_from_x0(latent, steps, generator=generator)
    embeds, _, pooled, _ = pipe.encode_prompt(
        prompt=prompt, prompt_2=prompt, prompt_3=prompt,
        do_classifier_free_guidance=False, device=device,
    )

    predictions = []
    for index, timestep in enumerate(timesteps):
        sample = trajectory[index + 1:index + 2]
        prediction = pipe.transformer(
            hidden_states=sample, timestep=timestep[None],
            encoder_hidden_states=embeds, pooled_projections=pooled, return_dict=False,
        )[0]
        predictions.append(scheduler.convert_model_output(
            prediction, sample=sample, timestep=timestep[None], k=steps - index - 1,
        ))

    endpoints = torch.cat((timesteps.new_zeros(1), timesteps))
    noise1, noise2 = [], []
    for index in range(steps):
        _, _, first, second, corrected = scheduler.invert(
            rela=trajectory[index + 1:index + 2], model_output_list=predictions,
            sample=trajectory[index:index + 1], k=steps - index - 1,
            zhengxu=index + 1, timestep=endpoints[index],
            xTtimestep=endpoints[index + 1], x_0=latent,
        )
        trajectory[index] = corrected
        noise1.append(first)
        noise2.append(second)

    return dict(source_latent=latent.cpu(), trajectory=trajectory.cpu(),
                timesteps=timesteps.cpu(), noise1=torch.stack(noise1).cpu(),
                noise2=torch.stack(noise2).cpu(), prompt=prompt, seed=seed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-view", type=Path, required=True)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--prompt", default="")
    args = parser.parse_args()

    invert_file(args.source_view, args.model_path, args.out, args.prompt)


def load_model(model_path):
    if not (model_path / "model_index.json").is_file():
        raise ValueError("--model-path must point to a local SD3.5 Diffusers directory")

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "MIEdit"))
    from run_pie_bench import load_pipe

    return load_pipe(torch.device("cuda:0"), model_path=str(model_path))


@torch.inference_mode()
def run_miedit(source_view, model_path, prompt="", target_prompt=None, steps=27, seed=2):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "MIEdit"))
    from run_pie_bench import set_deterministic

    set_deterministic(seed)
    pipe = load_model(model_path)
    with Image.open(source_view) as source:
        image = source.convert("RGB")
    image.thumbnail((512, 512), Image.Resampling.LANCZOS)
    target_prompt = prompt if target_prompt is None else target_prompt
    prompt, target_prompt = (re.sub(r"[\[\]{}()]", "", text) for text in (prompt, target_prompt))
    return pipe.generate_with_gt_mask_editing(
        image=image, source_prompt=prompt, target_prompt=target_prompt,
        num_inference_steps=steps, source_guidance_scale=1.6, target_guidance_scale=3.6,
        width=512, height=512, generator=torch.Generator(device=pipe.transformer.device).manual_seed(seed),
        aggregation_method="cosine_dissimilarity", cfg_diff_steps=[8, 9, 10, 11, 12, 13],
        mask_feature_layers=[f"transformer_blocks.{index}" for index in (7, 10, 13, 16, 19)],
        max_single_k_mask_steps=11, max_single_v_mask_steps=12, use_kv_replacement=True,
        skip_steps=7, use_latent_mixing=True, mixing_start_step=3, mixing_end_step=steps,
    )["generated_image"]


@torch.inference_mode()
def replay_inversion(pipe, inversion):
    device = pipe.transformer.device
    scheduler = pipe.scheduler
    timesteps = inversion["timesteps"].flip(0)
    scheduler.set_timesteps(len(timesteps), device=device)
    if not torch.equal(scheduler.timesteps.cpu(), timesteps):
        raise ValueError("Saved inversion does not match the scheduler timesteps")

    prompt = inversion["prompt"]
    embeds, _, pooled, _ = pipe.encode_prompt(
        prompt=prompt, prompt_2=prompt, prompt_3=prompt,
        do_classifier_free_guidance=False, device=device,
    )
    latent = inversion["trajectory"][-1:].to(device)
    noise1 = inversion["noise1"].flip(0).to(device)
    noise2 = inversion["noise2"].flip(0).to(device)
    for index, timestep in enumerate(scheduler.timesteps):
        prediction = pipe.transformer(
            hidden_states=latent, timestep=timestep[None],
            encoder_hidden_states=embeds, pooled_projections=pooled, return_dict=False,
        )[0]
        latent = scheduler.step(
            prediction, timestep, latent, noise1=noise1[index],
            noise2=noise2[index - 1] if index else 0,
        ).prev_sample
    if not torch.isfinite(latent).all():
        raise RuntimeError("MIEdit replay produced non-finite values")
    latent = latent / pipe.vae.config.scaling_factor + pipe.vae.config.shift_factor
    pixels = pipe.vae.decode(latent.to(pipe.vae.dtype), return_dict=False)[0]
    return pipe.image_processor.postprocess(pixels, output_type="pil")[0]


def invert_file(source_view, model_path, out, prompt="", steps=27, seed=2):
    with Image.open(source_view) as source:
        rgba = source.convert("RGBA")
        image = Image.alpha_composite(Image.new("RGBA", rgba.size, "white"), rgba).convert("RGB")
    pipe = load_model(model_path)
    result = invert_source(pipe, image, prompt, steps=steps, seed=seed)
    if not all(torch.isfinite(value).all() for value in result.values() if torch.is_tensor(value)):
        raise RuntimeError("MIEdit inversion produced non-finite values")
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(result, out)
    print(f"Saved inversion to {out}")


if __name__ == "__main__":
    main()
