"""07: segment → green-coded GTR lifting → voxel-feature merging → mesh export."""
import gc
from importlib import import_module
import itertools
import json
from pathlib import Path
import shutil
import subprocess
import sys

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))
from tools.pipeline_config import load_config, setup_runtime
from tools.rendering.project_reference_difference import project
gtr = import_module('tools.pipeline.6_reconstruct')
DINO = setup_runtime('merge')

import numpy as np
from PIL import Image
from scipy.ndimage import binary_dilation
import torch
import torch.nn.functional as F
import trimesh
from diso import DiffMC
from builders.build_model import build_model


def rgb(image):
    return Image.alpha_composite(Image.new('RGBA', image.size, 'white'), image.convert('RGBA')).convert('RGB')


def project_difference(base, output, difference, branch, folder):
    """Transfer the reference map through geometry visible in camera 0."""
    root = base / '06_p2p_reconstruction'
    mesh = root / ('source.glb' if branch == 'source' else 'reconstructed.glb')
    cache = output / f'{branch}_surfaces.npz'
    cameras = [root / folder / f'cam_{view:03d}.txt' for view in range(4)]
    with (output / f'{branch}_projection.log').open('w') as log:
        subprocess.run([str(DINO.blender), '-b', '-t', '8', '--factory-startup',
                        '--python-exit-code', '1', '--python',
                        str(PROJECT / 'tools/rendering/surface_correspondence.py'), '--',
                        str(mesh), str(base / '1_render_views/source/framing.json'),
                        str(cache), *map(str, cameras)],
                       check=True, stdout=log, stderr=subprocess.STDOUT)
    with np.load(cache) as data:
        return project(difference, data['reference_uv'], data['reference_visible'])


@torch.inference_mode()
def segment_views(base, output, config):
    """Source view-0 / target reference DINOv2 difference → projected masks."""
    model = torch.hub.load(str(DINO.dinov2_root), 'dinov2_vits14', source='local', pretrained=False)
    model.load_state_dict(torch.load(DINO.dinov2_checkpoint, map_location='cpu', weights_only=True))
    model = model.cuda().eval()
    references = [Image.open(base / f'1_render_views/{branch}/rgb_000.png').convert('RGBA')
                  for branch in ['source', 'target']]
    batch = torch.stack([torch.from_numpy(np.asarray(rgb(image).resize((448, 448), Image.Resampling.BICUBIC)).copy())
                         .permute(2, 0, 1).float() / 255 for image in references]).cuda()
    mean = batch.new_tensor([.485, .456, .406])[None, :, None, None]
    std = batch.new_tensor([.229, .224, .225])[None, :, None, None]
    features = model.forward_features((batch - mean) / std)['x_norm_patchtokens'].reshape(2, 32, 32, -1)
    difference = (1 - F.cosine_similarity(features[0], features[1], dim=-1)).clamp(0, 2)
    enlarged = F.interpolate(difference[None, None], size=(512, 512), mode='bilinear', align_corners=False)[0, 0]
    reference_difference = enlarged.cpu().numpy()
    saved = dict(source_features=features[0].cpu().numpy(), target_reference_features=features[1].cpu().numpy(),
                 cosine_distance=difference.cpu().numpy(), reference_difference=reference_difference,
                 threshold=config.dino_cosine_threshold)
    for branch, folder in [('source', 'source_input'), ('edited', 'input')]:
        maps, valid = project_difference(base, output, reference_difference, branch, folder)
        saved[f'{branch}_projected_difference'] = maps
        saved[f'{branch}_valid'] = valid
        mask_dir = output / 'masks' / branch
        coded = output / f'{branch}_green_input'
        mask_dir.mkdir(parents=True, exist_ok=True)
        coded.mkdir(exist_ok=True)
        for view in range(4):
            image = Image.open(base / '06_p2p_reconstruction' / folder / f'rgb_{view:03d}.png').convert('RGBA')
            rgba = np.array(image)
            mask = (maps[view] > config.dino_cosine_threshold) & valid[view] & (rgba[..., 3] > 127)
            Image.fromarray(mask.astype('uint8') * 255).save(mask_dir / f'mask_{view:03d}.png')
            rgba[mask, :3] = [0, 255, 0]
            Image.fromarray(rgba).save(coded / f'rgb_{view:03d}.png')
            shutil.copy2(base / '06_p2p_reconstruction' / folder / f'cam_{view:03d}.txt', coded)
    np.savez_compressed(output / 'dino_difference.npz', **saved)
    print('Source view-0 / target reference DINOv2 difference projected to source/edited views', flush=True)


def sample(code, xyz):
    """GTR's sampled features: channel-major, interleaved xy/xz/yz (120D)."""
    uv = torch.stack([xyz[:, :2], xyz[:, ::2], xyz[:, 1:]], 0)[:, None]
    features = F.grid_sample(code[0], uv, padding_mode='border', align_corners=False)
    return features[:, :, 0].permute(2, 1, 0).reshape(len(xyz), -1)


def grid_points(indices, resolution):
    return torch.stack([indices // resolution**2, indices // resolution % resolution,
                        indices % resolution], -1).float() * (2/(resolution-1)) - 1


def combine(source, edited, mi, me, boundary):
    """PrEditor3D Algorithm 1: remove old part, insert new part, average boundary."""
    result = source.clone()
    result[mi] = 0
    result[me] = edited[me]
    result[boundary] = .5*result[boundary] + .5*edited[boundary]
    return result


def lift_masks(output, threshold, resolution):
    """Query green-coded GTR color fields on the common 3D grid."""
    masks = []
    for branch in ['source', 'edited']:
        green = torch.load(output / f'{branch}_green_features.pt', map_location='cpu', weights_only=True)
        classifier = build_model(green['config']['models']['fields'], device='cuda').cuda().eval()
        classifier.load_state_dict(green['field_state_dict'])
        code = green['texture_triplane'].cuda()
        mask = torch.empty(resolution**3, dtype=torch.bool, device='cuda')
        for start in range(0, resolution**3, 65536):
            indices = torch.arange(start, min(start+65536, resolution**3), device='cuda')
            xyz = grid_points(indices, resolution)
            color = classifier.get_point_color(xyz[None], code)[0].clamp(0, 1)
            mask[start:start+len(indices)] = torch.linalg.vector_norm(color-color.new_tensor([0,1,0]), dim=-1) < threshold
        masks.append(mask)
        print(f'{branch} 3D mask: {int(mask.sum())} voxels', flush=True)
    return masks


def merge_grid(field, codes, mi, me, ring, resolution):
    """Fuse source/edited features, then decode the merged density."""
    density = np.empty(resolution**3, np.float32)
    for start in range(0, resolution**3, 65536):
        ids = torch.arange(start, min(start+65536, resolution**3), device='cuda')
        a, b = [sample(code, grid_points(ids, resolution)) for code in codes]
        merged = combine(a, b, mi[ids], me[ids], ring[ids])
        density[start:start+len(ids)] = field.decoder.field(merged, density_only=True)['density'][:, 0].cpu()
    return density


def vertex_features(xyz, codes, mi, me, ring, resolution):
    """Trilinear interpolation of the fused voxel features at mesh vertices."""
    coords = ((xyz+1)*(resolution-1)/2).clamp(0, resolution-1)
    lower = coords.floor().long().clamp(max=resolution-2)
    fraction = coords-lower
    result = torch.zeros((len(xyz), 120), device='cuda')
    for corner in itertools.product([0,1], repeat=3):
        offset = torch.tensor(corner, device='cuda')
        voxel = lower+offset
        ids = voxel[:,0]*resolution**2 + voxel[:,1]*resolution + voxel[:,2]
        point = voxel.float()*(2/(resolution-1))-1
        a, b = [sample(code, point) for code in codes]
        value = combine(a, b, mi[ids], me[ids], ring[ids])
        weight = torch.where(offset.bool(), fraction, 1-fraction).prod(-1)
        result += value*weight[:,None]
    return result


def extract_mesh(field, codes, mi, me, ring, density, resolution, output, framing):
    vertices, faces = DiffMC(dtype=torch.float32).cuda()(
        -(torch.from_numpy(density).cuda().reshape((resolution,)*3)-10), normalize=True)
    vertices = vertices*2-1
    colors = []
    for start in range(0,len(vertices),8192):
        features = vertex_features(vertices[start:start+8192], codes, mi, me, ring, resolution)
        colors.append(field.decoder.field(features)['rgb'].clamp(0,1).cpu().numpy())
    mesh = trimesh.Trimesh(vertices=vertices.cpu().numpy(), faces=faces.cpu().numpy(),
                           vertex_colors=(np.concatenate(colors)*255).astype('uint8'), process=False)
    mesh.export(output / 'merged.obj')
    gtr.export_glb(mesh, framing, output / 'merged.glb')


@torch.inference_mode()
def fuse_features(base, output, threshold, dilation):
    """Load 06 features, lift masks, merge voxels, then decode/export meshes."""
    root = base / '06_p2p_reconstruction'
    source = torch.load(root/'source_features.pt', weights_only=True, map_location='cpu')
    edited = torch.load(root/'edited_features.pt', weights_only=True, map_location='cpu')
    codes = [source['geometry_triplane'].cuda(), edited['geometry_triplane'].cuda()]
    checkpoint = torch.load(source['checkpoint'], map_location='cpu', weights_only=False)
    field = build_model(source['config']['models']['fields'], device='cuda').cuda().eval()
    field.load_state_dict(checkpoint['pipeline']['field'])
    del checkpoint
    resolution = 256
    mi, me = lift_masks(output, threshold, resolution)
    dilated = binary_dilation(me.cpu().numpy().reshape((resolution,)*3),
                              structure=np.ones((3,3,3),bool), iterations=dilation)
    ring = torch.from_numpy(dilated.reshape(-1)).cuda() ^ me
    np.savez_compressed(output/'masks_3d.npz', source=mi.cpu().numpy().reshape((resolution,)*3),
        edited=me.cpu().numpy().reshape((resolution,)*3), boundary=ring.cpu().numpy().reshape((resolution,)*3))

    merged = merge_grid(field, codes, mi, me, ring, resolution)
    np.savez_compressed(output/'density.npz', merged=merged.reshape((resolution,)*3))
    torch.save(dict(source_triplane=codes[0].cpu(), edited_triplane=codes[1].cpu(),
        field_state_dict={k:v.detach().cpu() for k,v in field.state_dict().items()},
        field_config=source['config']['models']['fields'], source_mask=mi.cpu(), edited_mask=me.cpu(),
        boundary_mask=ring.cpu(), resolution=resolution, bounds=[-1,1], theta=.5, dilation=dilation,
        framing=source['framing'], feature_dim=120), output/'fusion_state.pt')

    extract_mesh(field,codes,mi,me,ring,merged,resolution,output,source['framing'])


def main(args=None):
    args = args or load_config('merge')
    base = PROJECT/'results'/args.dataset/args.case
    output = base/'07_preditor_fusion'
    output.mkdir(parents=True,exist_ok=True)

    # 1. Source view-0 / target reference difference → projected masks → green-coded views.
    segment_views(base,output,args)
    gc.collect()
    torch.cuda.empty_cache()

    # 2. Green-coded views → GTR color fields for 3D mask lifting.
    framing = json.loads((base/'1_render_views/source/framing.json').read_text())
    model,checkpoint,config = gtr.load_gtr(args.gtr_seed)
    for branch in ['source','edited']:
        gtr.reconstruct_views(model,checkpoint,config,output/f'{branch}_green_input',
            output/f'{branch}_green_gtr',output/f'{branch}_green_features.pt',framing,branch,save_mesh=False)
    del model,checkpoint
    gc.collect()
    torch.cuda.empty_cache()

    # 3. Lift masks → fuse 256³ voxel features → save the merged mesh.
    fuse_features(base,output,args.green_threshold,args.dilation)
    print(output/'merged.glb',flush=True)


if __name__ == '__main__':
    main()
