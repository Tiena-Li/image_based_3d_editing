"""Four-view editing with the inversion classes shipped in ImageDream."""
import sys
from dataclasses import dataclass
from numbers import Integral
from pathlib import Path

import torch

from .mask_selector import ProvidedMaskSelector
from .imagedream_views import ImageDreamViews


@dataclass(frozen=True)
class EditResult:
    comparison: Path
    reconstruction: Tuple[Path, ...]
    edited_views: Optional[Tuple[Path, ...]]
    inversion_state: Path
    masked_views: Optional[Tuple[Path, ...]] = None


class MultiViewEditor:
    def __init__(self, seed=None, model=None, inverter_type=None, inverter=None,
                 mask_selector=None, *, inversion_steps=None):
        if inverter is None and (model is None or inverter_type is None):
            raise ValueError("Either inverter or model + inverter_type should be provided")

        self.parametrized_by_inverter = inverter is not None
        self.seed = seed
        self.backbone_model = model if model is not None else inverter.model
        self.mask_selector = mask_selector

        if inverter is None:
            from imagedream.ldm.models.diffusion.ddim_inversion import ImageDreamDDIMInversion
            from imagedream.ldm.models.diffusion.ddpm_inversion import (
                ImageDreamDDPMInversion,
                ImageDreamEditFriendlyDDPMInversion,
            )

            classes = {
                "ddim": ImageDreamDDIMInversion,
                "ddpm": ImageDreamDDPMInversion,
                "edit_friendly_ddpm": ImageDreamEditFriendlyDDPMInversion,
            }
            if isinstance(inverter_type, str):
                inverter_type = classes.get(inverter_type)
            if not isinstance(inverter_type, type) or not issubclass(inverter_type, ImageDreamDDIMInversion):
                raise ValueError(f"Expected an ImageDream inversion class or one of {tuple(classes)}")

            steps = 100 if inversion_steps is None else inversion_steps
            total = model.num_timesteps
            if not 1 <= steps <= total:
                raise ValueError(f"Expected an integer between 1 and {total} for inversion_steps")
            if not issubclass(inverter_type, ImageDreamDDPMInversion) and (steps == total or total % steps):
                raise ValueError("DDIM steps must be a proper divisor of model.num_timesteps")
            inverter = inverter_type(model, steps=int(steps))
        elif inversion_steps is not None and inversion_steps != len(inverter.timesteps):
            raise ValueError("The supplied inverter already has a different schedule")

        self.inverter = inverter
        self.method = getattr(inverter, "method", "ddim")

    @torch.inference_mode()
    def edit(self, source_views, new_image=None, *, out="output/edited",
             source_prompt="", mask_dir=None) -> EditResult:
        """Invert once, then replay the source and optional target conditions."""
        selector = self.mask_selector
        if mask_dir is not None:
            if selector is not None:
                raise ValueError("Specify either mask_selector or mask_dir")
            selector = ProvidedMaskSelector(mask_dir)
        if selector is not None and new_image is None:
            raise ValueError("Masked editing requires a target image")

        out = Path(out).expanduser()
        args = SimpleNamespace(
            source_views=Path(source_views).expanduser(),
            new_image=Path(new_image).expanduser() if new_image is not None else None,
            source_prompt=source_prompt, out=out, inversion_steps=None, imagedream_root=self.imagedream_root,
        )
        views = ImageDreamViews(args, model=self.backbone_model)
        z0 = views.latent
        source, target = views.source_cond, views.target_cond
        replay = {}
        if self.method == "ddim":
            zT, trajectory = self.inverter.invert(z0, source)
        else:
            generator = None
            if self.seed is not None:
                generator = torch.Generator(device=z0.device).manual_seed(self.seed)
            zT, trajectory, noises = self.inverter.invert(z0, source, generator=generator)
            replay["noises"] = noises

        reconstruction = self.inverter.reconstruct(zT, source, **replay)
        edited = masked = None
        if target is not None:
            edited = self.inverter.reconstruct(zT, target, **replay)
            if selector is not None:
                # The selector marks edits. Native ImageDream masks mark preserved cells.
                keep = 1 - selector.select(views).to(z0)
                mask_args = dict(mask=keep, x0=z0)
                if self.method != "ddim":
                    mask_args["trajectory"] = trajectory
                masked = self.inverter.reconstruct(zT, target, **replay, **mask_args)

        artifact = f"{self.method}_inversion.pt"
        state = dict(method=self.method, z0=z0.cpu(), zT=zT.cpu(), trajectory=trajectory,
                     timesteps=self.inverter.timesteps,
                     clean_endpoint_alpha=self.inverter.clean_endpoint_alpha, **replay)
        comparison = views.save(reconstruction, edited, artifact, state, masked_edit=masked)

        def frames(label):
            return tuple(out / f"{label}_{i:03d}.png" for i in range(4))

        return EditResult(comparison, frames("reconstruction"),
                          frames("edited") if edited is not None else None,
                          out / artifact, frames("edited_masked") if masked is not None else None)
