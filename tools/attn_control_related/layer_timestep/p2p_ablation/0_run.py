"""Run whole-image S1-S4/C1-C2 ablations and matched original P2P controls."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

PROJECT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(PROJECT))
from tools.attn_control_related.p2p_attn_control import load_config

CASES = ['plane_nose_replace', 'archer_shield_replace', 'car_leaf_replace',
         'figure_head_replace', 'lantern_shade_replace', 'robot_ring_replace']
FOLDER = '05_08_layer_timestep/p2p_ablation'
DECODER = [f'output_blocks.{i}.' for i in range(6, 12)]
EXPERIMENTS = {
    'baseline': dict(mode=None),
    'original_self': dict(mode='self'),
    'original_cross': dict(mode='cross'),
    'S1': dict(mode='self', layers=DECODER, step_range=[1, 10], self_max_side=None),
    'S2': dict(mode='self', layers=DECODER, step_range=[11, 20], self_max_side=None),
    'S3': dict(mode='self', layers=DECODER, step_range=[18, 27], self_max_side=None),
    'S4': dict(mode='self', layers=DECODER, step_range=[1, 27], self_max_side=None),
    'C1': dict(mode='cross', layers=['middle_block.'], step_range=[1, 21]),
    'C2': dict(mode='cross', layers=['input_blocks.', 'output_blocks.'], step_range=[1, 21]),
}


def run_case(case):
    import torch
    from edit_2d.imagedream_views import ImageDreamViews
    from edit_2d.sa_inversion import edit_rendered_views
    from tools.attn_control_related.p2p_attn_control.p2p_control import P2PControl

    config = load_config(case=case, steps=27, seed=42, modes=['baseline', 'self', 'cross'],
                         self_fraction=.4, cross_fraction=.8, attention_config=None, w_gt_mask=None,
                         mask_first_step_only=False, save_clean_steps=False)
    root = PROJECT / 'results/edithero' / case / FOLDER
    root.mkdir(parents=True, exist_ok=True)
    config['out'] = root
    (root / 'config.json').write_text(json.dumps(dict(config, experiments=EXPERIMENTS,
        spatial_scope='whole image, including background; no spatial mask',
        step_convention='One-based denoising prediction index; both endpoints inclusive'),
        default=str, indent=2) + '\n')
    with torch.inference_mode():
        views = ImageDreamViews(config)
        for name, options in EXPERIMENTS.items():
            print(f'{case}: RUN {name}', flush=True)
            views.out = root / name
            options = dict(options)
            mode = options.pop('mode')
            control = None if mode is None else P2PControl(views.model, 27, mode, **options)
            views.p2p = control
            edit_rendered_views(views, config)
            if control is not None:
                control.save(views.out)
                control.detach(views.model)
            views.p2p = None
            print(f'{case}: DONE {name}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case')
    parser.add_argument('--cases', nargs='+', default=CASES)
    parser.add_argument('--gpu', type=int, default=0)
    args = parser.parse_args()
    os.chdir(PROJECT)
    if args.case:
        run_case(args.case)
        return
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(args.gpu), OMP_NUM_THREADS='8',
               PYTHONUNBUFFERED='1', MPLCONFIGDIR='/tmp/mpl-p2p-hypotheses')
    output = PROJECT / 'results/2d_summary/layer_timestep/p2p_ablation'
    output.mkdir(parents=True, exist_ok=True)
    status = dict(status='running', cases=args.cases, results=[])
    for case in args.cases:
        start = time.time()
        root = PROJECT / 'results/edithero' / case / FOLDER
        root.mkdir(parents=True, exist_ok=True)
        entry = dict(case=case, status='running')
        status['results'].append(entry)
        (output / 'run_status.json').write_text(json.dumps(status, indent=2) + '\n')
        with (root / 'run.log').open('w') as log:
            subprocess.run([sys.executable, str(Path(__file__).resolve()), '--case', case],
                           env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
        entry.update(status='complete', seconds=round(time.time()-start, 2))
        (output / 'run_status.json').write_text(json.dumps(status, indent=2) + '\n')
        print(json.dumps(entry), flush=True)
    status['status'] = 'complete'
    (output / 'run_status.json').write_text(json.dumps(status, indent=2) + '\n')


if __name__ == '__main__':
    main()
