"""06: prepare source/edited GTR inputs → reconstruct both → save features and GLBs."""
import copy
import json
from pathlib import Path
import shutil
import sys

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))
from tools.pipeline_config import load_config, setup_runtime
GTR = setup_runtime('reconstruct').gtr_root

import numpy as np
from PIL import Image
import torch
from torch.amp import GradScaler
import trimesh

from builders.build_system import build_system
from engine.optimizers import Optimizers
from inference import load_eval_data, render_mesh_to_gif
from utils.deterministic import seed_everything
from utils.io_utils import EasyDict, read_yaml
from utils.render_utils import NVDiffRasterizerContext, get_cameras


def prepare_views(images, cameras, output, keep_alpha):
    """Prepare 512px RGBA views and matching cameras for GTR."""
    import rembg
    from prepare_mv import pad_and_remove_background, read_camera, save_camera

    output.mkdir(parents=True, exist_ok=True)
    session = None if keep_alpha else rembg.new_session()
    prefix = 'rgb' if keep_alpha else 'edited'
    for view in range(4):
        image = Image.open(images / f'{prefix}_{view:03d}.png')
        image = image.convert('RGBA' if keep_alpha else 'RGB').resize((512, 512), Image.Resampling.LANCZOS)
        if not keep_alpha:
            image = pad_and_remove_background(image, int(512*.15), session)
        image.save(output / f'rgb_{view:03d}.png')
        pose, intrinsic, height, width = read_camera(str(cameras / f'cam_{view:03d}.txt'))
        intrinsic[0] *= 512 / width
        intrinsic[1] *= 512 / height
        save_camera(output / f'cam_{view:03d}.txt', intrinsic, pose, size=(512, 512))


def load_gtr(seed):
    """Load the shared pretrained model; each branch resets to these weights."""
    seed_everything(seed)
    config = read_yaml(str(GTR / 'configs/config_texrefine.yaml'))['jobs'][0]
    config['seed'] = seed
    checkpoint = torch.load(GTR / 'ckpts/ckpt.pth', map_location='cpu', weights_only=False)
    model = build_system(EasyDict(copy.deepcopy(config)), device=torch.device('cuda'), world_size=1)
    return model, checkpoint, config


def reconstruct_views(model, checkpoint, config, images, output, features_path, framing, branch,
                      save_mesh=True):
    """Encode views → refine texture → extract mesh → persist both triplanes/decoder."""
    seed_everything(config['seed'])
    model.load_state_dict(checkpoint['pipeline'], strict=True)
    model.switch_eval()
    data = {k: v[None].cuda() for k, v in load_eval_data(str(images)).items()}
    optimizer = Optimizers(copy.deepcopy(config['optimizers']), model.get_param_groups())
    scaler = GradScaler('cuda', enabled=True, init_scale=2048)
    scaler.load_state_dict(checkpoint['scalers'])

    texture_code, loss = model.refine_texture(data, optimizer, scaler, iters=50, learn_code=True)
    model.switch_eval()
    with torch.no_grad():
        geometry_code = model._gen_triplane(data)
    output.mkdir(parents=True, exist_ok=True)
    torch.save(dict(
        geometry_triplane=geometry_code.detach().cpu(), texture_triplane=texture_code.detach().cpu(),
        field_state_dict={k: v.detach().cpu() for k, v in model.field_module.state_dict().items()},
        conditioning={k: v.detach().cpu() for k, v in data.items()}, config=copy.deepcopy(config),
        checkpoint=str(GTR / 'ckpts/ckpt.pth'), seed=config['seed'], branch=branch, framing=framing,
        input_views=str(images), texture_refine_steps=50, texture_refine_loss=loss,
        coordinate_space='GTR normalized coordinates; original = normalized / scale + center',
        triplane_axes=['batch', 'plane_xy_xz_yz', 'channel', 'height', 'width'],
    ), features_path)
    if not save_mesh:
        print(f'{branch}: saved GTR features', flush=True)
        return
    mesh = model.extract_geometry(data, resolution=512, level=10, code=texture_code)[0]
    mesh.export(output / 'mesh.obj')
    del optimizer, texture_code, geometry_code
    cameras = get_cameras(torch.arange(50).float()*360/50, torch.full((50,), 20.),
                          width=256, height=256, fov=50, camera_distance=3.5)
    context = NVDiffRasterizerContext(device=torch.device('cuda'))
    render_mesh_to_gif(str(output / 'mesh.gif'), str(output / 'mesh.obj'), cameras,
                       context, torch.device('cuda'))
    print(f'{branch}: saved mesh and features, texture loss {loss:.6f}', flush=True)
    return mesh


def export_glb(mesh, framing, path):
    mesh = mesh.copy()
    mesh.vertices = mesh.vertices/framing['scale'] + np.array(framing['center'])
    mesh.export(path)


def main(args=None):
    args = args or load_config('reconstruct')
    base = PROJECT / 'results' / args.dataset / args.case
    source_views = base / '1_render_views/source'
    edited_views = args.views_dir or base / '05_03_p2p_ablation' / args.mode
    output = base / '06_p2p_reconstruction'
    output.mkdir(parents=True, exist_ok=True)
    source_glb = sorted((PROJECT / 'data' / args.dataset / args.case).glob('turn[0-9][0-9].glb'))[0]
    shutil.copy2(source_glb, output / 'source.glb')
    framing = json.loads((source_views / 'framing.json').read_text())

    # 1. Prepare the two branches with the same camera poses.
    prepare_views(source_views, source_views, output / 'source_input', keep_alpha=True)
    prepare_views(edited_views, source_views, output / 'input', keep_alpha=False)

    # 2. Reconstruct both branches from the same pretrained weights.
    model, checkpoint, config = load_gtr(args.gtr_seed)
    for branch, inputs, gtr_output, glb in [
        ('source', 'source_input', 'source_gtr', 'source_reconstructed.glb'),
        ('edited', 'input', 'gtr', 'reconstructed.glb'),
    ]:
        mesh = reconstruct_views(model, checkpoint, config, output / inputs, output / gtr_output,
                                 output / f'{branch}_features.pt', framing, branch)
        export_glb(mesh, framing, output / glb)

    print(output, flush=True)


if __name__ == '__main__':
    main()
