"""Edit four rendered source views with ImageDream and a selected inversion solver."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from abc import ABC, abstractmethod
from tools.pipeline_config import load_config


class ImageDreamBackend(ABC):
    implemented = True

    def run(self, args):
        if not self.implemented:
            raise NotImplementedError("DDPM inversion is not implemented yet.")
        import torch
        from edit_2d.imagedream_views import ImageDreamViews

        with torch.inference_mode():
            views = ImageDreamViews(args)
            return self.edit(views, args)

    @abstractmethod
    def edit(self, views, args):
        pass


class DDIMBackend(ImageDreamBackend):
    def edit(self, views, args):
        from edit_2d.ddim_inversion import edit_rendered_views

        return edit_rendered_views(views, args)


class SABackend(ImageDreamBackend):
    def edit(self, views, args):
        from edit_2d.sa_inversion import edit_rendered_views

        return edit_rendered_views(views, args)


class DDPMBackend(ImageDreamBackend):
    implemented = False

    def edit(self, views, args):
        from edit_2d.ddpm_inversion import edit_rendered_views

        return edit_rendered_views(views, args)


SOLVERS = {
    "ddim-solver": DDIMBackend(),
    "miedit-solver": SABackend(),
    "ddpm-solver": DDPMBackend(),
}


def main(args=None):
    args = args or load_config('edit')
    case_dir = Path('results') / args.dataset / args.case
    args.source_views = args.source_views or case_dir / '1_render_views/source'
    args.new_image = (None if args.source_only else
                      args.new_image or case_dir / '1_render_views/target/rgb_000.png')
    if args.w_gt_mask is True:
        from tools.rendering.utils import prepare_union_masks
        args.w_gt_mask = prepare_union_masks(args.dataset, args.case, args.source_views)
    output = SOLVERS[args.solver].run(args)
    print("Saved to:", output.resolve())


if __name__ == "__main__":
    main()
