"""ImageDream generation, DDIM inversion and editing from CLI arguments."""
import argparse
from pathlib import Path

from edit_2d.ddim_inversion import generate_invert_edit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-image", required=True, type=Path)
    parser.add_argument("--source-prompt", required=True)
    parser.add_argument("--new-image", required=True, type=Path)
    parser.add_argument("--new-prompt", required=True)
    parser.add_argument("--imagedream-root", type=Path, default=None,
                        help="Directory containing imagedream/; otherwise use IMAGEDREAM_ROOT or installed package")
    parser.add_argument("--out", type=Path, default=Path("output/edited"))
    parser.add_argument("--guidance", type=float, default=5.0)
    parser.add_argument("--edit-guidance", type=float, default=None)
    parser.add_argument("--generation-steps", type=int, default=50,
                        help="Number of native ImageDream DDIM steps (default: 50)")
    parser.add_argument("--inversion-steps", type=int, default=100,
                        help="Number of DDIM steps in each of inversion and editing (default: 100)")
    parser.add_argument("--align-references", action="store_true",
                        help="Place both references at the bottom center of the same-size square before resizing")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    for name in ("source_image", "new_image"):
        path = getattr(args, name).expanduser().resolve()
        if not path.is_file():
            parser.error(f"Image not found: {path}")
        setattr(args, name, path)
    generate_invert_edit(
        source_image=args.source_image,
        source_prompt=args.source_prompt,
        new_prompt=args.new_prompt,
        new_reference=args.new_image,
        imagedream_root=args.imagedream_root,
        guidance=args.guidance,
        edit_guidance=args.edit_guidance,
        generation_steps=args.generation_steps,
        inversion_steps=args.inversion_steps,
        align_references=args.align_references,
        seed=args.seed,
        out_dir=args.out,
    )
    print("Saved to:", args.out.resolve())


if __name__ == "__main__":
    main()
