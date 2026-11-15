"""Run single-image inversion or joint ImageDream editing with DDIM or SA-Solver."""
import argparse
from pathlib import Path
from typing import Protocol


class InversionBackend(Protocol):
    def run(self, args: argparse.Namespace) -> Path: ...


class DDIMBackend:
    def run(self, args):
        if args.solver == "ddpm-solver":
            return DDPMBackend().run(args)
        from edit_2d.ddim_inversion import generate_invert_edit

        if args.source_views is not None:
            from edit_2d.rendered_views import edit_rendered_views

            use_sa = args.solver == "miedit-solver"
            if args.source_image is not None or args.replay_inversion is not None:
                raise ValueError("--source-views replaces --source-image and does not support replay")
            if (args.new_image is None and not use_sa) or args.new_prompt is not None:
                raise ValueError("--source-views requires --new-image and uses unchanged text (omit --new-prompt)")
            return edit_rendered_views(
                args.source_views, args.new_image, args.out, root=args.imagedream_root,
                checkpoint=args.imagedream_checkpoint,
                steps=args.inversion_steps if args.inversion_steps is not None else (27 if use_sa else 100),
                prompt=args.source_prompt or "",
                perturb_mask_dir=args.w_gt_mask,
                mask_first_step_only=args.mask_first_step_only,
                mask_start_step=args.mask_start_step,
                save_clean_steps=args.save_clean_steps,
                perturb_seed=42 if args.seed is None else args.seed,
                miedit_sde=use_sa,
            )
        if args.source_image is None or args.replay_inversion is not None:
            raise ValueError("DDIM requires --source-image and does not support --replay-inversion")
        if args.new_image is None or args.new_prompt is None or args.source_prompt is None:
            raise ValueError("DDIM requires --source-prompt, --new-image and --new-prompt")
        if not args.new_image.is_file():
            raise ValueError(f"Image not found: {args.new_image}")
        generate_invert_edit(
            source_image=args.source_image, source_prompt=args.source_prompt,
            new_prompt=args.new_prompt, new_reference=args.new_image,
            imagedream_root=args.imagedream_root, checkpoint=args.imagedream_checkpoint, guidance=args.guidance,
            edit_guidance=args.edit_guidance, generation_steps=args.generation_steps,
            inversion_steps=100 if args.inversion_steps is None else args.inversion_steps,
            align_references=args.align_references, seed=42 if args.seed is None else args.seed,
            out_dir=args.out,
        )
        return args.out


class MIEditBackend:
    def run(self, args):
        from edit_2d.miedit_original import invert_file, run_miedit

        if args.model_path is None:
            raise ValueError("MIEdit requires --model-path")
        if args.new_image is not None:
            raise ValueError("MIEdit uses text, not --new-image")
        if args.replay_inversion is not None:
            import torch
            from edit_2d.miedit_original import load_model, replay_inversion

            if args.inversion_only or any(value is not None for value in (args.source_image, args.source_prompt, args.new_prompt, args.seed, args.inversion_steps)):
                raise ValueError("MIEdit replay uses saved settings; omit source image, prompt, seed and steps")
            inversion = torch.load(args.replay_inversion, map_location="cpu", weights_only=True)
            image = replay_inversion(load_model(args.model_path), inversion)
            args.out.mkdir(parents=True, exist_ok=True)
            output = args.out / "reconstruction.png"
            image.save(output)
            return output
        if args.source_image is None:
            raise ValueError("MIEdit requires --source-image or --replay-inversion")
        if not args.inversion_only:
            steps = 27 if args.inversion_steps is None else args.inversion_steps
            if steps <= 7:
                raise ValueError("MIEdit requires more than 7 steps for native sampling")
            image = run_miedit(
                args.source_image, args.model_path, args.source_prompt or "", args.new_prompt,
                steps=steps, seed=2 if args.seed is None else args.seed,
            )
            args.out.mkdir(parents=True, exist_ok=True)
            output = args.out / ("edited.png" if args.new_prompt is not None else "reconstruction.png")
            image.save(output)
            return output
        if args.new_prompt is not None:
            raise ValueError("--inversion-only does not accept --new-prompt")
        output = args.out / "inversion.pt"
        invert_file(
            args.source_image, args.model_path, output, args.source_prompt or "",
            steps=27 if args.inversion_steps is None else args.inversion_steps,
            seed=2 if args.seed is None else args.seed,
        )
        return output


class DDPMBackend:
    def run(self, args: argparse.Namespace) -> Path:
        raise NotImplementedError("DDPM inversion is not implemented yet.")


BACKENDS: dict[str, InversionBackend] = {
    "ddim": DDIMBackend(),
    "miedit": MIEditBackend(),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-image", type=Path)
    joint = parser.add_argument_group("joint ImageDream editing")
    joint.add_argument("--dataset")
    joint.add_argument("--case")
    joint.add_argument("--source-only", action="store_true", help="Reconstruct source views without a target")
    joint.add_argument("--source-views", type=Path, help="Directory containing the four step-1 source renders")
    joint.add_argument("--solver", choices=("ddim-solver", "miedit-solver", "ddpm-solver"),
                       help="Joint inversion and sampling solver (default: ddim-solver; DDPM not implemented)")
    joint.add_argument("--w-union-mask", "--w-gt-mask", dest="w_gt_mask", type=Path, nargs="?", const=True, metavar="DIR",
                       help="Prepare the case's source/target union masks, or use an aligned mask directory")
    joint.add_argument("--mask-first-step-only", action="store_true",
                       help="Apply the GT mask only after the first denoising step")
    joint.add_argument("--mask-start-step", type=int, default=1,
                       help="Start GT mask replacement after this one-based denoising step")
    joint.add_argument("--save-clean-steps", action="store_true",
                       help="Save the four predicted clean views at each SA editing step")
    parser.add_argument("--replay-inversion", type=Path, help="Reconstruct from a saved MIEdit inversion without reinverting")
    parser.add_argument("--inversion-only", action="store_true", help="Save only the experimental MIEdit inversion")
    parser.add_argument("--method", choices=BACKENDS, default="ddim",
                        help="Select ImageDream editing (ddim) or native single-image MIEdit (miedit)")
    parser.add_argument("--source-prompt")
    parser.add_argument("--new-image", type=Path)
    parser.add_argument("--new-prompt")
    paths = parser.add_argument_group("model paths")
    paths.add_argument("--model-path", type=Path, help="Local SD3.5 weights, only for --method miedit")
    paths.add_argument("--imagedream-root", type=Path,
                       help="ImageDream code directory; otherwise use IMAGEDREAM_ROOT or the bundled code")
    paths.add_argument("--imagedream-checkpoint", type=Path,
                       help="ImageDream .pt file; otherwise use IMAGEDREAM_CHECKPOINT or the default under the code directory")
    parser.add_argument("--out", type=Path, default=Path("output/edited"))
    parser.add_argument("--guidance", type=float, default=5.0)
    parser.add_argument("--edit-guidance", type=float, default=None)
    parser.add_argument("--generation-steps", type=int, default=50,
                        help="Number of native ImageDream DDIM steps (default: 50)")
    parser.add_argument("--inversion-steps", type=int,
                        help="Inversion steps (default: 100 for DDIM, 27 for SA or native MIEdit)")
    parser.add_argument("--align-references", action="store_true",
                        help="Place both references at the bottom center of the same-size square before resizing")
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    if (args.dataset is None) != (args.case is None):
        parser.error("--dataset and --case must be specified together")
    if args.source_only and (args.case is None or args.new_image is not None):
        parser.error("--source-only requires --dataset and --case, without --new-image")
    if args.case is not None:
        if args.source_views is not None:
            parser.error("Use --dataset and --case or --source-views, not both")
        case_dir = Path("results") / args.dataset / args.case
        args.source_views = case_dir / "1_render_views/source"
        if not args.source_only and args.new_image is None:
            args.new_image = case_dir / "1_render_views/target/rgb_000.png"
    elif args.w_gt_mask is True:
        parser.error("Specify --dataset and --case or pass a directory to --w-union-mask")
    if args.solver is not None and args.method != "ddim":
        parser.error("--solver requires the ImageDream backend (default --method ddim)")
    if args.solver in ("ddim-solver", "miedit-solver") and args.source_views is None:
        parser.error("--solver requires --dataset and --case or --source-views")
    if args.w_gt_mask is not None and (args.solver != "miedit-solver" or args.new_image is None):
        parser.error("--w-union-mask requires --solver miedit-solver and a target reference")
    if args.mask_first_step_only and args.w_gt_mask is None:
        parser.error("--mask-first-step-only requires --w-union-mask")
    if args.mask_start_step != 1 and (args.w_gt_mask is None or args.mask_first_step_only):
        parser.error("--mask-start-step requires --w-union-mask without --mask-first-step-only")
    if args.save_clean_steps and (args.solver != "miedit-solver" or args.new_image is None):
        parser.error("--save-clean-steps requires --solver miedit-solver and --new-image")
    if args.source_views is not None and args.method != "ddim":
        parser.error("--source-views requires --method ddim")
    if args.inversion_only and args.method != "miedit":
        parser.error("--inversion-only requires --method miedit")
    for name in ("source_image", "new_image"):
        path = getattr(args, name)
        if path is not None:
            path = path.expanduser().resolve()
            if not path.is_file():
                parser.error(f"Image not found: {path}")
            setattr(args, name, path)
    if args.model_path is not None:
        args.model_path = args.model_path.expanduser().resolve()
    try:
        if args.w_gt_mask is True:
            from tools.utils_union_masks import prepare_union_masks

            args.w_gt_mask = prepare_union_masks(args.dataset, args.case, args.source_views)
        output = BACKENDS[args.method].run(args)
    except (ValueError, NotImplementedError) as error:
        parser.error(str(error))
    print("Saved to:", output.resolve())


if __name__ == "__main__":
    main()
