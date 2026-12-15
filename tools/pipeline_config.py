"""Shared configuration entry point for the numbered pipeline stages."""
import argparse
import json
import os
from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PROJECT / 'tools/pipeline/config.json'
PATHS = {'out', 'out_dir', 'cache_dir', 'source_views', 'new_image', 'image',
         'imagedream_root', 'imagedream_checkpoint', 'w_gt_mask', 'attention_config',
         'views_dir', 'mask_dir', 'source_glb', 'source_reconstructed_glb', 'reconstructed_glb',
         'source_features', 'reconstructed_features', 'dino_difference', 'reference_camera'}


def read_config(stage, path=DEFAULT_CONFIG, profile=None):
    data = json.loads(Path(path).read_text())
    config = {**data['common'], **data[stage]}
    if stage in {'generate', 'generate_invert'}:
        cases = json.loads((PROJECT / data['cases_config']).read_text())
        case = cases[config['case']]
        config.update(case[stage])
    if profile is not None:
        config.update(data['profiles'][profile].get(stage, {}))
    for key in PATHS & config.keys():
        if isinstance(config[key], str):
            config[key] = PROJECT / Path(config[key].format(**config)).expanduser()
    return argparse.Namespace(**config)


def argument_parser(stage, add_help=True):
    parser = argparse.ArgumentParser(description=f'Pipeline stage: {stage}', add_help=add_help)
    parser.add_argument('--config', type=Path, default=DEFAULT_CONFIG)
    parser.add_argument('--profile', help='Named settings in the shared config')
    return parser


def load_config(stage):
    args = argument_parser(stage).parse_args()
    config = read_config(stage, args.config, args.profile)
    os.environ['CUDA_VISIBLE_DEVICES'] = str(config.gpu)
    return config


def setup_runtime(stage):
    """Apply configured import paths and environment before third-party imports."""
    args, _ = argument_parser(stage, add_help=False).parse_known_args()
    data = json.loads(args.config.read_text())
    runtime = data['runtime']
    paths = {key: PROJECT / Path(value).expanduser() for key, value in runtime['paths'].items()}
    sys.path[:0] = [value.format(**paths) for value in runtime['python_paths'][stage]]
    for key, value in runtime['env'].items():
        os.environ[key] = str(value).format(**paths)
    os.environ['CUDA_VISIBLE_DEVICES'] = str(data['common']['gpu'])
    prepend = [value.format(**paths) for value in runtime['path_prepend'][stage]]
    os.environ['PATH'] = os.pathsep.join([*prepend, os.environ['PATH']])
    return argparse.Namespace(**paths)
