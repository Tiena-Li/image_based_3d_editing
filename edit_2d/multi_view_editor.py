"""Four-view editing with ImageDream and SA-Solver."""
import sys
from dataclasses import dataclass
from numbers import Integral
from pathlib import Path
from types import SimpleNamespace
from typing import Optional, Tuple

import torch

from .imagedream_views import ImageDreamViews, resolve_imagedream_root, unconditional_condition
from .mask_selector import MaskSelector


@dataclass(frozen=True)
class EditResult:
    comparison: Path
    reconstruction: Tuple[Path, ...]
    edited_views: Optional[Tuple[Path, ...]]
    inversion_state: Path
    masked_views: Optional[Tuple[Path, ...]] = None


class MultiViewEditor:
    def __init__(self, seed=None, model=None, inverter_type=None, inverter=None,
                 mask_selector=None, *, inversion_steps=None, imagedream_root=None):
        if inverter is None and (model is None or inverter_type is None):
            raise ValueError("Either inverter or model + inverter_type should be provided")

        self.parametrized_by_inverter = inverter is not None
        self.seed = seed
        self.backbone_model = model if model is not None else inverter.model
        if self.backbone_model is None:
            raise ValueError("A callback-only inverter needs a model to encode and decode views")
        self.mask_selector = mask_selector
        self.imagedream_root = resolve_imagedream_root(imagedream_root)
        if str(self.imagedream_root) not in sys.path:
            sys.path.insert(0, str(self.imagedream_root))

        if inverter is None:
            from imagedream.ldm.models.diffusion.ddim_inversion import ImageDreamDDIMInversion
            from imagedream.ldm.models.diffusion.ddpm_inversion import (
                ImageDreamDDPMInversion,
                ImageDreamEditFriendlyDDPMInversion,
            )

            from .sa_inversion import ImageDreamSAInversion

            classes = {
                "sa": ImageDreamSAInversion,
                "ddim": ImageDreamDDIMInversion,
                "ddpm": ImageDreamDDPMInversion,
                "edit_friendly_ddpm": ImageDreamEditFriendlyDDPMInversion,
            }
            if isinstance(inverter_type, str):
                inverter_type = classes.get(inverter_type)
            if not isinstance(inverter_type, type) or not issubclass(inverter_type, ImageDreamDDIMInversion):
                raise ValueError(f"Expected an ImageDream inversion class or one of {tuple(classes)}")

            default_steps = 27 if issubclass(inverter_type, ImageDreamSAInversion) else 100
            steps = default_steps if inversion_steps is None else inversion_steps
            total = model.num_timesteps
            if isinstance(steps, bool) or not isinstance(steps, Integral) or not 1 <= steps <= total:
                raise ValueError(f"Expected an integer between 1 and {total} for inversion_steps")
            if inverter_type is ImageDreamDDIMInversion and (steps == total or total % steps):
                raise ValueError("DDIM steps must be a proper divisor of model.num_timesteps")
            inverter = inverter_type(model, steps=int(steps))
        elif inverter.model is not None and inverter.model is not self.backbone_model:
            raise ValueError("The inverter must use the supplied model")
        elif inversion_steps is not None and inversion_steps != len(inverter.timesteps):
            raise ValueError("The supplied inverter already has a different schedule")

        self.inverter = inverter
        self.method = getattr(inverter, "method", "ddim")

    @classmethod
    def from_config(cls, config):
        return cls(**config)

    @torch.inference_mode()
    def edit(self, source_views, new_image=None, *, out="output/edited",
             source_prompt="", mask_dir=None, inversion_guidance=1.0, edit_guidance=1.0,
             inversion_source=None, inversion_source_cond=None) -> EditResult:
        """Invert once, then replay the source and optional target conditions.

        For attention during inversion, supply inversion_source in model call
        order [steps, 4, 4, H, W]. Edits use the source reconstruction automatically.
        """
        selector = self.mask_selector
        if mask_dir is not None:
            if selector is not None:
                raise ValueError("Specify either mask_selector or mask_dir")
            selector = MaskSelector(mask_dir)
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
        stages = {"inversion": inversion_guidance, "reconstruction": inversion_guidance}
        if target is not None:
            stages["edit"] = edit_guidance
            if selector is not None:
                stages["masked_edit"] = edit_guidance

        # Older user-supplied inverters only accept scalar guidance.
        native = hasattr(type(self.inverter), "schedules_for")
        needs_cfg = False
        transfer = set()
        for stage, default in stages.items():
            cfg, weights = self.inverter.schedules_for(stage) if native else (None, None)
            if any(scale != 1 for scale in (cfg if cfg is not None else (default,))):
                needs_cfg = True
            if weights is not None and any(a or b for a, b in weights):
                transfer.add(stage)
        uncond = unconditional_condition(self.backbone_model, source) if needs_cfg else None

        invert_args = {}
        if "inversion" in transfer:
            if inversion_source is None:
                raise ValueError("Attention during inversion requires inversion_source in model call order")
            invert_args.update(source=inversion_source, source_cond=inversion_source_cond)

        phase = getattr(self.backbone_model, "set_attention_phase", None)
        if phase:
            phase("inversion")
        replay = {}
        if self.method == "ddim":
            zT, trajectory = self.inverter.invert(z0, source, uncond, inversion_guidance, **invert_args)
        else:
            generator = None
            if self.seed is not None:
                generator = torch.Generator(device=z0.device).manual_seed(self.seed)
            zT, trajectory, noises = self.inverter.invert(
                z0, source, uncond, inversion_guidance, generator=generator, **invert_args,
            )
            replay["noises"] = noises

        def restore(stage, cond, attention_source=None, **options):
            if phase:
                phase(stage)
            if native:
                options["phase"] = stage
            if stage in transfer:
                options.update(source=attention_source, source_cond=source)
            return self.inverter.reconstruct(zT, cond, uncond, stages[stage], **replay, **options)

        # All recorded paths run clean-to-noisy. Attention uses the latent before
        # each reverse step, while a keep-mask uses the latent after that step.
        source_for_reconstruction = trajectory[1:].flip(0) if "reconstruction" in transfer else None
        edit_transfer = bool(transfer & {"edit", "masked_edit"})
        record = edit_transfer or (self.method == "sa" and selector is not None)
        if record:
            reconstruction, source_path = restore(
                "reconstruction", source, source_for_reconstruction, return_trajectory=True,
            )
        else:
            reconstruction = restore("reconstruction", source, source_for_reconstruction)
        edited = masked = None
        if target is not None:
            edit_source = source_path[1:].flip(0) if edit_transfer else None
            edited = restore("edit", target, edit_source)
            if selector is not None:
                keep = 1 - selector.select(views).to(z0)
                mask_args = dict(mask=keep, x0=z0)
                if self.method == "sa":
                    mask_args.update(trajectory=source_path, x0=reconstruction)
                elif native or self.method != "ddim":
                    mask_args["trajectory"] = trajectory
                masked = restore("masked_edit", target, edit_source, **mask_args)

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
