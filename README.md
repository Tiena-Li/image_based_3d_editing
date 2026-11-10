# Image-Based 3D Editing

## 0. Download a case

```bash
python tools/0_download_edithero.py --case canopy_removal
```

Available cases: `canopy_removal`, `chair_armrests_add`,
`microphone_grille_retexture`, `mushroom_removal`, `robot_arm_replace`,
`snowman_hat_removal`, `tower_roof_removal`. Multiple names can follow `--case`.

Official GLBs, views, masks, and metadata are saved to `data/edithero/<case>/`.
The earlier GLB is source; the later GLB is target GT.

## 1. Render source and target

```bash
python tools/1_render_views.py --dataset edithero --case canopy_removal --state source
python tools/1_render_views.py --dataset edithero --case canopy_removal --state target
```

Outputs: `results/edithero/<case>/1_render_views/{source,target}/`.

- ImageDream camera poses: azimuth **15/105/195/285°**, elevation **40°**.
- Rendering: **256 × 256**, FOV **30°**, distance **4**.
- Blender Cycles: **24 samples**, official `studio.exr` HDRI at strength **1.6**.
- Source and target share the same centering and scale.

## 2. Generate four views

```bash
python tools/2_imagedream_inpaint.py \
  --dataset edithero --case canopy_removal \
  --ref_source own_render \
  --text "a small house with an uncovered porch, without a porch canopy" \
  --name own_render_az15_elev40_w_text
```

- `own_render` (default): use the rendered target `rgb_000.png`.
- `default_dataset`: use the official target `view0_cond.png` instead.
- For the empty-description baseline, pass `--text ""` and use a separate `--name`.

Outputs: `results/edithero/<case>/2_imagedream/<name>/`, containing
`gen_000.png`–`gen_003.png` and `frames.png`.

ImageDream pixel mode: white background, seed **23**, **50 DDIM steps**,
CFG **5**, eta **0**; same camera setup as step 1.
The **`, 3d asset` suffix** is appended even to empty text.
Inputs are reference image and text only, not source views.

Each run saves `metrics.json`: GPU, model-load time, inference time (conditioning
through decoded CPU images), total time (excluding Python imports), and peak
PyTorch allocated/reserved GPU memory across loading and inference, not whole-GPU usage.

## Batch and comparison

```bash
bash tools/1_batch_render_views.sh  # source and target for all local cases
bash tools/2_batch_imagedream.sh   # all 7 cases, with and without descriptions
python tools/compare_views.py --dataset edithero --case canopy_removal
```

Generation batches use `own_render_az15_elev40_{w_text,wo_text}`.
The comparison has three rows: **GT / with description / empty description**.
Use `--name <experiment-prefix>` to compare another pair of runs.
Rerunning overwrites same-named outputs.
