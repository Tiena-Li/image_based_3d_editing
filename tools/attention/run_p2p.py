"""Run matched pure-SA and P2P attention ablations with one model load."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from edit_2d.imagedream_views import ImageDreamViews
from edit_2d.sa_inversion import edit_rendered_views
from tools.attention.p2p_control import P2PControl
import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', default='plane_nose_replace')
    parser.add_argument('--steps', type=int, default=27)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--self-fraction', type=float, default=0.4)
    parser.add_argument('--cross-fraction', type=float, default=0.8)
    parser.add_argument('--modes', nargs='+', choices=['baseline', 'self', 'cross', 'both'],
                        default=['baseline', 'self', 'cross', 'both'])
    parser.add_argument('--out', type=Path)
    opts = parser.parse_args()
    if not 2 <= opts.steps <= 1000 or not all(0 <= x <= 1 for x in [opts.self_fraction, opts.cross_fraction]):
        parser.error('Require 2..1000 steps and fractions in [0, 1]')
    base = Path('results/edithero') / opts.case
    root = opts.out or base / '05_03_p2p_ablation'
    args = argparse.Namespace(dataset='edithero', case=opts.case,
        source_views=base / '1_render_views/source', new_image=base / '1_render_views/target/rgb_000.png',
        source_prompt='', inversion_steps=opts.steps, seed=opts.seed, out=root,
        imagedream_root=None, imagedream_checkpoint=None, attention_config=None,
        mask_start_step=1, w_gt_mask=None, mask_first_step_only=False, save_clean_steps=False)
    root.mkdir(parents=True, exist_ok=True)
    (root / 'config.json').write_text(json.dumps(dict(vars(opts), out=str(root)), indent=2) + '\n')
    with torch.inference_mode():
        views = ImageDreamViews(args)
        for mode in opts.modes:
            print(f'P2P RUN {mode}', flush=True)
            args.out = views.out = root / mode
            control = None if mode == 'baseline' else P2PControl(
                views.model, opts.steps, mode, opts.self_fraction, opts.cross_fraction)
            views.p2p = control
            try:
                edit_rendered_views(views, args)
                if control is not None:
                    control.save(args.out)
            finally:
                if control is not None:
                    control.detach(views.model)
                views.p2p = None
            print(f'P2P DONE {mode}', flush=True)


if __name__ == '__main__':
    main()
