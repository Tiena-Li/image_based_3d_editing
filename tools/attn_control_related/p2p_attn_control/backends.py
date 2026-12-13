"""Lazy inversion backend registry for matched P2P replays.

A runner accepts (ImageDreamViews, config_dict), uses config['steps'], and
announces inversion/reconstruction/edit via views.set_attention_phase.
Reconstruction and edit must use the same timestep grid and prediction order.
"""
from importlib import import_module

_BACKENDS = {}


def register_backend(name, runner, *, supports_masks=False, supports_clean_steps=False):
    """Register a runner before load_config/run_p2p; reject accidental replacement."""
    if name in _BACKENDS:
        raise ValueError(f'Backend already registered: {name}')
    if not callable(runner):
        raise TypeError('Backend runner must be callable')
    _BACKENDS[name] = (runner, supports_masks, supports_clean_steps)


def _lazy(module):
    def run(views, config):
        return import_module(module).edit_rendered_views(views, config)
    return run


def resolve_backend(config):
    name = config.get('backend', 'sa')
    if name not in _BACKENDS:
        raise ValueError(f'Unknown or unimplemented inversion backend: {name}; available: {list(_BACKENDS)}')
    runner, masks, clean = _BACKENDS[name]
    if config.get('w_gt_mask') is not None and not masks:
        raise ValueError(f'{name} does not support masked replay')
    if config.get('save_clean_steps') and not clean:
        raise ValueError(f'{name} does not support saving clean steps')
    if config.get('new_image') is None:
        raise ValueError('P2P ablations require a target reference')
    return runner


register_backend('sa', _lazy('edit_2d.sa_inversion'), supports_masks=True, supports_clean_steps=True)
