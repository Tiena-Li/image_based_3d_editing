"""One shared mask or four camera-aligned masks. True marks cells to edit."""
from pathlib import Path

import numpy as np
from PIL import Image
import torch


class MaskSelector:
    """Load one shared image or mask_000.png through mask_003.png in camera order."""

    def __init__(self, path):
        self.path = Path(path).expanduser()

    def select(self, views):
        z = views.latent
        separate = self.path.is_dir()
        paths = [self.path / f"mask_{i:03d}.png" for i in range(4)] if separate else [self.path]

        masks = []
        for path in paths:
            if not path.is_file():
                raise ValueError(f"Missing mask: {path}")
            with Image.open(path) as image:
                if separate and image.size != (256, 256):
                    raise ValueError(f"Expected a 256x256 aligned mask: {path}")
                masks.append(np.asarray(image.convert("L")) > 127)

        pixels = torch.from_numpy(np.stack(masks))[:, None].float()
        mask = torch.nn.functional.adaptive_max_pool2d(pixels, z.shape[-2:]).bool()
        if separate and not mask.flatten(1).any(dim=1).all():
            raise ValueError("Each union mask must cover at least one latent cell")
        return mask.to(z.device).expand(len(z), -1, -1, -1)
