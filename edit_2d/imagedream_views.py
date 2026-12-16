"""Shared ImageDream inputs and outputs, independent of the inversion method."""
import os
import sys
from inspect import signature
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

IMAGEDREAM_MODEL = "sd-v2.1-base-4view-ipmv"


def resolve_imagedream_root(root=None):
    root = Path(root or os.environ.get("IMAGEDREAM_ROOT") or (
        Path(__file__).resolve().parents[1] / "ImageDream/extern/ImageDream"
    )).expanduser().resolve()
    if not (root / "imagedream/camera_utils.py").is_file():
        raise ValueError(f"ImageDream code not found under {root}; set --imagedream-root or IMAGEDREAM_ROOT")
    return root


def resolve_imagedream_checkpoint(root, checkpoint=None):
    path = Path(checkpoint or os.environ.get("IMAGEDREAM_CHECKPOINT") or (
        root / "release_models/ImageDream" / f"{IMAGEDREAM_MODEL}.pt"
    )).expanduser().resolve()
    if not path.is_file():
        raise ValueError(f"ImageDream checkpoint not found: {path}; set --imagedream-checkpoint or IMAGEDREAM_CHECKPOINT")
    return path


def unconditional_condition(model, cond):
    """Empty text and image guidance with unchanged cameras."""
    return dict(cond, context=model.get_learned_conditioning([""]).repeat(5, 1, 1),
                ip=torch.zeros_like(cond["ip"]), ip_img=torch.zeros_like(cond["ip_img"]))


class ImageDreamViews:
    def __init__(self, args, model=None):
        if args.inversion_steps is not None and not 2 <= args.inversion_steps <= 1000:
            raise ValueError("Inversion steps must be between 2 and 1000")
        paths = [args.source_views / f"rgb_{index:03d}.png" for index in range(4)]
        for path in paths:
            if not path.is_file():
                raise ValueError(f"Missing source render: {path}")
        root = resolve_imagedream_root(args.imagedream_root)
        if str(root) not in sys.path:
            sys.path.insert(0, str(root))
        from imagedream.camera_utils import get_camera

        if model is None:
            checkpoint = resolve_imagedream_checkpoint(root, args.imagedream_checkpoint)
            from imagedream.model_zoo import build_model

            model = build_model(IMAGEDREAM_MODEL, ckpt_path=str(checkpoint)).cuda().float().eval()
            model.device = "cuda:0"
        self.model = model
        self.out = args.out
        self.images = [self.load(path) for path in paths]
        self.target = self.load(args.new_image) if args.new_image is not None else None
        self.latent = self.encode(self.images)
        self.betas = self.model.betas.cpu().numpy()
        camera = get_camera(4, elevation=40, azimuth_start=15, extra_view=True)
        self.common = dict(context=self.model.get_learned_conditioning([args.source_prompt or ""]).repeat(5, 1, 1),
                           camera=camera.to(self.latent.device), num_frames=5)
        self.source_cond = self.condition(self.images[0], self.latent[:1])
        self.target_cond = self.condition(self.target, self.encode([self.target])) if self.target is not None else None
        self.attention = None
        if getattr(args, "attention_config", None) is not None:
            from tools.attention.utils_attention import AttentionRecorder

            self.attention = AttentionRecorder(args.attention_config, self.model, paths, args.new_image,
                                               args.out / "attention", dataset=args.dataset, case=args.case)

    @staticmethod
    def load(path):
        with Image.open(path) as image:
            rgba = image.convert("RGBA")
        return Image.alpha_composite(Image.new("RGBA", rgba.size, "white"), rgba).convert("RGB").resize((256, 256), Image.Resampling.LANCZOS)

    def encode(self, frames):
        pixels = torch.from_numpy(np.asarray(frames, dtype=np.float32) / 127.5 - 1).permute(0, 3, 1, 2)
        return self.model.encode_first_stage(pixels.to(self.model.betas.device)).mode() * self.model.scale_factor

    def condition(self, image, reference):
        return dict(self.common, ip=self.model.get_learned_image_conditioning(image).repeat(5, 1, 1), ip_img=reference)

    def predict(self, value, step, conditioning, *, source=None, **kwargs):
        if self.attention is not None:
            branch = ("source" if conditioning is self.source_cond else
                      "target" if conditioning is self.target_cond else "unconditional")
            self.attention.begin_prediction(step, branch)
        batch = torch.cat((value, torch.zeros_like(value[:1])))
        if source is not None:
            kwargs["source"] = torch.cat((source, torch.zeros_like(source[:1])))
        return self.model.apply_model(batch, step.repeat(5).to(value.device), conditioning, **kwargs)[:4]

    def predict_pair(self, source, target, step, alpha):
        """Predict both branches with four views and their own reference in slot five."""
        # Upstream ImageDream silently ignores unknown U-Net kwargs.
        if "source" not in signature(self.model.model.diffusion_model.forward).parameters:
            raise ValueError("attn1 control requires the bundled ImageDream U-Net or a patched --imagedream-root")
        reference_slot = torch.zeros_like(source[:1])
        target_frames = torch.cat((target, reference_slot))
        source_frames = torch.cat((source, reference_slot))
        source_prediction, target_prediction = self.model.apply_model(
            target_frames, step.expand(len(target_frames)).to(target.device), self.target_cond,
            source=source_frames, source_cond=self.source_cond,
            attn1_alpha=alpha, return_source=True,
        )
        return source_prediction[:4], target_prediction[:4]

    def set_attention_phase(self, phase):
        if self.attention is not None:
            self.attention.phase = phase

    def decode(self, value):
        return self.model.decode_first_stage(value).clamp(-1, 1).add(1).mul(127.5).round().byte().permute(0, 2, 3, 1).cpu().numpy()

    def save_clean_prediction(self, branch, index, timestep, clean):
        folder = self.out / "clean_steps" / branch
        folder.mkdir(parents=True, exist_ok=True)
        Image.fromarray(np.concatenate(self.decode(clean), axis=1)).save(folder / f"step_{index:02d}_t{timestep:04d}.png")

    def save(self, reconstruction, edit, artifact_name, artifact, masked_edit=None):
        reconstructed = self.decode(reconstruction)
        rows = [("source", self.images), ("reconstruction", reconstructed)]
        if edit is not None:
            rows.append(("edited", self.decode(edit)))
        else:
            rows.insert(1, ("vae_baseline", self.decode(self.latent)))
        if masked_edit is not None:
            rows.append(("edited_masked", self.decode(masked_edit)))
        print("Reconstruction MAE vs VAE:", np.abs(reconstructed.astype(float) - self.decode(self.latent)).mean(axis=(1, 2, 3)))
        self.out.mkdir(parents=True, exist_ok=True)
        torch.save(artifact, self.out / artifact_name)
        panel = Image.new("RGB", (1280 if self.target is not None else 1024, 280 * len(rows)), "white")
        draw = ImageDraw.Draw(panel)
        if self.target is not None:
            self.target.save(self.out / "target_reference.png")
            draw.text((1028, 4), "Target reference", fill="black")
            panel.paste(self.target, (1024, 24))
        for row, (label, frames) in enumerate(rows):
            draw.text((4, row * 280 + 4), label, fill="black")
            for index, frame in enumerate(frames):
                image = frame if isinstance(frame, Image.Image) else Image.fromarray(frame)
                image.save(self.out / f"{label}_{index:03d}.png")
                panel.paste(image, (index * 256, row * 280 + 24))
        panel.save(self.out / "comparison.png")
        return self.out / "comparison.png"
