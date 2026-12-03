# RTX 5090 environment

This machine uses a separate Conda environment on its local disk:

```bash
conda activate /data1/test_user/envs/3d-editing
cd /data3_nfs_clientshare/share/image_based_3d_editing
```

Python 3.10, PyTorch 2.7.1 + CUDA 12.8, torchvision 0.22.1 and xformers
0.0.31 are used together. Do not install the upstream xformers 0.0.16 pin
on this GPU. The editing entry point uses ImageDream and the MIEdit SA
scheduler; native MIEdit/SD3.5 and snap_gtr reconstruction have separate
dependencies and are not covered by this environment.

## Recreate

```bash
conda create -y -p /data1/test_user/envs/3d-editing python=3.10 pip 'setuptools<81'
conda activate /data1/test_user/envs/3d-editing
conda env config vars set -p /data1/test_user/envs/3d-editing PYTHONPATH=
PIP_CONFIG_FILE=/dev/null python -m pip install \
  torch==2.7.1 torchvision==0.22.1 xformers==0.0.31 \
  --index-url https://download.pytorch.org/whl/cu128
PIP_CONFIG_FILE=/dev/null python -m pip install -r requirements-5090.txt
python -m pip install --no-deps -e ImageDream/extern/ImageDream
```

For exact transitive versions from the working installation, use
`docs/requirements-5090.lock.txt` instead of `requirements-5090.txt` after
installing the GPU packages.

`PIP_CONFIG_FILE=/dev/null` bypasses this machine's extra NVIDIA package index,
which currently fails DNS resolution. No global pip configuration is changed.
The environment clears the inherited ROS `PYTHONPATH` on activation. When
recreating it, reactivate after setting that variable, or run `unset PYTHONPATH`
in the current shell before installing dependencies.

Blender 4.2.23 LTS is installed at
`/data1/test_user/apps/blender-4.2.23-linux-x64/`. The environment's
`bin/blender` points to its executable, so activation also enables rendering.
To install it again, extract the official Linux x64 archive from
<https://download.blender.org/release/Blender4.2/> and link the executable into
the environment's `bin/` directory.

The bundled ImageDream checkpoint already contains the CLIP text and image
encoder weights. Its config sets `clip_config.params.version: null` to avoid
downloading a separate CLIP checkpoint before loading those weights.

## Run editing

```bash
python tools/pipeline/5_edit.py \
  --dataset edithero --case plane_nose_replace \
  --solver miedit-solver --inversion-steps 27 --seed 42 \
  --out results/edithero/plane_nose_replace/local_5090_sa
```

The output folder is separate from existing experiments. For rendering and
other experiment options, see the root README. This machine has one GPU;
use GPU `0` when a command explicitly sets `CUDA_VISIBLE_DEVICES`.

## Verified on this machine

- Activated interpreter and Blender resolve to this environment; `pip check` passes.
- CUDA matrix multiplication and float32 xformers attention pass on the RTX 5090.
- CLIP parameters strictly match the bundled checkpoint without a separate download.
- The 27-step float32 SA edit completes and saves
  `results/edithero/plane_nose_replace/local_5090_sa/comparison.png` and four edited views.
- The project Blender renderer generates four views under
  `results/environment_5090_check/render/` using the existing source cameras.

The upstream half-precision xformers dispatch was also probed and fails on this
GPU with this version. Keep the existing float32 editing path; half-precision
experiments need a different attention backend or a separately validated version.
