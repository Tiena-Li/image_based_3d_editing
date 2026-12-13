"""Edit four rendered source views with ImageDream and a selected inversion solver."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import argparse
from abc import ABC, abstractmethod
from pathlib import Path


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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset")
    parser.add_argument("--case")
    parser.add_argument("--source-views", type=Path, help="Custom directory of four source renders")
    parser.add_argument("--new-image", type=Path, help="Override the target reference image")
    parser.add_argument("--source-only", action="store_true", help="SA source round trip without a target")
    parser.add_argument("--solver", choices=SOLVERS, default="ddim-solver")
    parser.add_argument("--source-prompt", default="", help="Shared text condition for source and target")
    parser.add_argument("--w-union-mask", "--w-gt-mask", dest="w_gt_mask", type=Path, nargs="?", const=True,
                        metavar="DIR", help="Prepare case union masks, or use an aligned mask directory")
    parser.add_argument("--mask-first-step-only", action="store_true")
    parser.add_argument("--mask-start-step", type=int, default=1)
    parser.add_argument("--save-clean-steps", action="store_true", help="Save predicted clean views at each SA step")
    parser.add_argument("--attention-config", type=Path, help="Record attention using a JSON configuration")
    parser.add_argument("--attention-mode", choices=["all_layers", "values", "image_tokens"],
                        help="Override mode in the attention config")
    parser.add_argument("--inversion-steps", type=int, help="Default: 100 for DDIM, 27 for SA")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=Path("output/edited"))
    parser.add_argument("--imagedream-root", type=Path, help="Otherwise use IMAGEDREAM_ROOT or bundled code")
    parser.add_argument("--imagedream-checkpoint", type=Path, help="Otherwise use IMAGEDREAM_CHECKPOINT or bundled weights")
    args = parser.parse_args()
    if (args.dataset is None) != (args.case is None):
        parser.error("--dataset and --case must be specified together")
    if args.case is not None:
        if args.source_views is not None:
            parser.error("Use --dataset and --case or --source-views, not both")
        case_dir = Path("results") / args.dataset / args.case
        args.source_views = case_dir / "1_render_views/source"
        if not args.source_only and args.new_image is None:
            args.new_image = case_dir / "1_render_views/target/rgb_000.png"
    if args.solver != "ddpm-solver" and args.source_views is None:
        parser.error("Specify --dataset and --case or --source-views")
    if args.source_only and (args.solver != "miedit-solver" or args.new_image is not None):
        parser.error("--source-only requires --solver miedit-solver without --new-image")
    if args.solver != "ddpm-solver" and not args.source_only and args.new_image is None:
        parser.error("Specify a target reference or use --source-only")
    if args.w_gt_mask is True and args.case is None:
        parser.error("Specify --dataset and --case or pass a directory to --w-union-mask")
    if args.w_gt_mask is not None and (args.solver != "miedit-solver" or args.new_image is None):
        parser.error("--w-union-mask requires --solver miedit-solver and a target reference")
    if args.mask_first_step_only and args.w_gt_mask is None:
        parser.error("--mask-first-step-only requires --w-union-mask")
    if args.mask_start_step != 1 and (args.w_gt_mask is None or args.mask_first_step_only):
        parser.error("--mask-start-step requires --w-union-mask without --mask-first-step-only")
    if args.save_clean_steps and (args.solver != "miedit-solver" or args.new_image is None):
        parser.error("--save-clean-steps requires --solver miedit-solver and a target reference")
    if args.inversion_steps is not None and not 2 <= args.inversion_steps <= 1000:
        parser.error("--inversion-steps must be between 2 and 1000")
    if args.new_image is not None:
        args.new_image = args.new_image.expanduser().resolve()
        if not args.new_image.is_file():
            parser.error(f"Image not found: {args.new_image}")
    try:
        if args.w_gt_mask is True:
            from tools.rendering.utils import prepare_union_masks

            args.w_gt_mask = prepare_union_masks(args.dataset, args.case, args.source_views)
        output = SOLVERS[args.solver].run(args)
    except (ValueError, NotImplementedError) as error:
        parser.error(str(error))
    print("Saved to:", output.resolve())


if __name__ == "__main__":
    main()
