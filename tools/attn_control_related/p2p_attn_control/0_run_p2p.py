"""Run matched inversion baseline and P2P attention ablations with one model load."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

DEFAULT_CONFIG = Path(__file__).with_name('p2p_config.json')


def load_config(path=DEFAULT_CONFIG, **overrides):
    config = json.loads(Path(path).read_text())
    config.update(overrides)
    config.setdefault('backend', 'sa')
    config.setdefault('gt_mask_dir', None)
    if not 2 <= config['steps'] <= 1000 or not all(
        0 <= config[key] <= 1 for key in ('self_fraction', 'cross_fraction')
    ):
        raise ValueError('Require 2..1000 steps and fractions in [0, 1]')
    if not config['modes'] or any(
        mode not in {'baseline', 'self', 'cross', 'both', 'gt_masked'} for mode in config['modes']
    ):
        raise ValueError('Modes must be a nonempty list of baseline/self/cross/both/gt_masked')
    if config['attention_config'] is not None:
        raise ValueError('P2P runs cannot also record attention')
    if not 1 <= config['mask_start_step'] <= config['steps']:
        raise ValueError('Mask start step must be within the sampling steps')
    for key in ('source_views', 'new_image', 'out', 'imagedream_root',
                'imagedream_checkpoint', 'attention_config', 'w_gt_mask', 'gt_mask_dir'):
        if config[key] is not None:
            config[key] = Path(config[key]).expanduser()
    base = Path('results') / config['dataset'] / config['case']
    config['source_views'] = config['source_views'] or base / '1_render_views/source'
    config['new_image'] = config['new_image'] or base / '1_render_views/target/rgb_000.png'
    if 'gt_masked' in config['modes']:
        config['gt_mask_dir'] = config['gt_mask_dir'] or base / '00_union_masks'
    config['out'] = config['out'] or base / '05_03_p2p_ablation'
    from tools.attn_control_related.p2p_attn_control.backends import resolve_backend
    resolve_backend(config)
    return config


def run_p2p(config):
    from tools.attn_control_related.p2p_attn_control.backends import resolve_backend
    edit_rendered_views = resolve_backend(config)
    import torch
    from edit_2d.imagedream_views import ImageDreamViews
    from tools.attn_control_related.p2p_attn_control.p2p_control import P2PControl

    masks = None
    if 'gt_masked' in config['modes']:
        import numpy as np
        from PIL import Image
        arrays = []
        for index in range(4):
            with Image.open(config['gt_mask_dir'] / f'mask_{index:03d}.png') as image:
                if image.size != (256, 256):
                    raise ValueError('GT masks must be aligned 256x256 images')
                arrays.append(np.asarray(image.convert('L')) > 127)
        masks = torch.from_numpy(np.stack(arrays))
    root = config['out']
    root.mkdir(parents=True, exist_ok=True)
    (root / 'config.json').write_text(json.dumps(config, default=str, indent=2) + '\n')
    with torch.inference_mode():
        views = ImageDreamViews(config)
        for mode in config['modes']:
            print(f'P2P RUN {mode}', flush=True)
            views.out = root / mode
            control = None if mode == 'baseline' else P2PControl(
                views.model, config['steps'], 'self' if mode == 'gt_masked' else mode,
                config['self_fraction'], config['cross_fraction'],
                value_masks=masks if mode == 'gt_masked' else None)
            views.p2p = control
            try:
                edit_rendered_views(views, config)
                if control is not None:
                    control.save(views.out)
            finally:
                if control is not None:
                    control.detach(views.model)
                views.p2p = None
            print(f'P2P DONE {mode}', flush=True)


def main():
    config = load_config()
    run_p2p(config)


if __name__ == '__main__':
    main()
