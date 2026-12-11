# Image-Based 3D Editing

## 0. Download a case

```bash
python tools/pipeline/0_download_edithero.py --case canopy_removal
```

Available cases: `canopy_removal`, `chair_armrests_add`,
`microphone_grille_retexture`, `mushroom_removal`, `robot_arm_replace`,
`snowman_hat_removal`, `tower_roof_removal`, `lantern_cap_replace`,
`teacup_replace`, `toy_car_wheels_replace`, `plane_nose_replace`,
`robot_cap_replace`, `lantern_red_cap_replace`. Multiple names can follow `--case`.

Official GLBs, views, masks, and metadata are saved to `data/edithero/<case>/`.
The earlier GLB is source; the later GLB is target GT.

## 1. Render source and target

```bash
python tools/pipeline/1_render_views.py --dataset edithero --case canopy_removal --state source
python tools/pipeline/1_render_views.py --dataset edithero --case canopy_removal --state target
```

Outputs: `results/edithero/<case>/1_render_views/{source,target}/`.

- ImageDream camera poses: azimuth **15/105/195/285°**, elevation **40°**.
- Rendering: **256 × 256**, FOV **30°**, distance **4**.
- Blender Cycles: **24 samples**, official `studio.exr` HDRI at strength **1.6**.
- Source and target share the same centering and scale.

## 2. Generate four views

```bash
python tools/pipeline/2_imagedream_inpaint.py \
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

## 360° model previews

```bash
python tools/rendering/render_turntable.py                         # all local EditHero cases
python tools/rendering/render_turntable.py --case plane_nose_replace  # one case
```

Outputs: `data/edithero/<case>/turntable/{source,target,comparison}.gif`.
36 frames, 10 fps, 256×256 per model; same lighting, shared source/target framing,
40° elevation and 15° starting azimuth as step 1. PNG frames and render logs are kept alongside the GIFs.

## Batch and comparison

```bash
bash tools/pipeline/1_batch_render_views.sh  # source and target for all local cases
bash tools/pipeline/2_batch_imagedream.sh   # configured cases, with and without descriptions
python tools/attn_analysis/2_compare_views.py --dataset edithero --case canopy_removal
```

Generation batches use `own_render_az15_elev40_{w_text,wo_text}`.
The comparison has three rows: **GT / with description / empty description**.
Use `--name <experiment-prefix>` to compare another pair of runs.
Rerunning overwrites same-named outputs.

## 5. Reproduce the figure-head experiments

Run from the repository root. These examples require the existing local
`data/edithero/figure_head_replace/` pair; step 0 does not currently download this case.
Render both models first; the target reference is `1_render_views/target/rgb_000.png`.

### Editing options

- `--dataset` and `--case` select the rendered inputs. `--source-views DIR` and `--new-image FILE` can be used for custom inputs.
- `--solver`: `ddim-solver` (default), `miedit-solver` (SA-Solver), or `ddpm-solver` (reserved; not implemented).
- This entry point uses ImageDream only, not native MIEdit/SD3.5.
- SA options: `--source-only` for a round trip, `--w-union-mask [DIR]` for masked editing, and `--save-clean-steps` for per-step previews. Automatic masks support the cases listed in `tools/rendering/utils.py`; other cases require an aligned mask directory. Masks union the source/target part renders at our cameras, with the existing 9-pixel max filter; official-view masks are not reused.
- `--mask-first-step-only` blends once; `--mask-start-step N` delays blending (default: every step from step 1).
- Defaults: DDIM **100 steps**, SA **27 steps**, seed **42**. The examples below use **27 steps for both solvers**. SA source-only reconstruction uses CFG **1.6**; target editing uses CFG **1**.
- `--source-prompt` sets the shared source/target text (default: empty). `--inversion-steps`, `--seed`, and `--out` override steps, seed, and output. `--imagedream-root` and `--imagedream-checkpoint` override model paths. See `python tools/pipeline/5_edit.py --help` for all options.

### Example runs

```bash
dataset=edithero
case_name=figure_head_replace
case_dir="results/$dataset/$case_name"
python tools/pipeline/1_render_views.py --dataset "$dataset" --case "$case_name" --state source
python tools/pipeline/1_render_views.py --dataset "$dataset" --case "$case_name" --state target
edit() { PYTHONPATH=. python tools/pipeline/5_edit.py --dataset "$dataset" --case "$case_name" --seed 42 --inversion-steps 27 "$@"; }

# 01: SA source round trip (no target)
edit --solver miedit-solver --source-only --out "$case_dir/01_4_source_roundtrip/sa"

# 02: Four source views + one aligned target reference, no mask
edit --solver ddim-solver --out "$case_dir/02_1_target_pure_ddim_vs_sa/ddim"
edit --solver miedit-solver --out "$case_dir/02_1_target_pure_ddim_vs_sa/sa"

# 03: Same SA settings, with the source/target union mask
edit --solver miedit-solver --w-union-mask --out "$case_dir/03_1_target_pure_sa_gt_mask"

# 04: Repeat 03 and save per-step clean predictions
edit --solver miedit-solver --w-union-mask --save-clean-steps \
  --out "$case_dir/04_1_target_pure_sa_gt_mask_every_step"

# Target-only baseline: SA from random noise, without source views or a mask
PYTHONPATH=. python tools/pipeline/generate_target_only_sa.py --dataset "$dataset" --case "$case_name"
```

- Masked outputs: `edited_masked_*.png`. Per-step previews (04): `clean_steps/{pure,masked}/`.

Run rendering, 01–04 and target-only SA (download the cases first):

```bash
bash tools/pipeline/5_batch_edit.sh
# Or select cases:
bash tools/pipeline/5_batch_edit.sh plane_nose_replace robot_cap_replace
# Additional replacement cases:
bash tools/pipeline/5_batch_edit.sh archer_shield_replace lantern_shade_replace car_leaf_replace robot_ring_replace
```

Each case saves `experiments_comparison.png`; run logs stay beside each experiment or in `logs/`. Rerunning overwrites the selected cases' outputs.

## 6. Attention analysis

Run from the project root. The examples use `plane_nose_replace`. First prepare
the renders and baselines 01–04 above, or run
`bash tools/pipeline/5_batch_edit.sh plane_nose_replace`.

```bash
case_name=plane_nose_replace
case_dir="results/edithero/$case_name"
attn_config=tools/attn_analysis/attention_config.json
```

### 0: Prepare and preview query regions

```bash
python tools/rendering/render_part_masks.py --case "$case_name"
python tools/attn_analysis/0_preview_query_masks.py --config "$attn_config"
```

Render the edited source/target parts and preview soft query regions. Outputs
are masks, `soft_query_masks/*.npz`, and previews under `05_00_attention_part_masks/`.
The config currently points to the airplane case; update `query_groups` paths
when switching cases.

### Record attention

All three modes use `attention_config.json`: `all_layers` records regional
attention statistics for every configured layer; `values` also records V/AV;
`image_tokens` records spatial maps for 16 image tokens at one layer. Run the
modes you need, starting with `all_layers` to save the shared outputs.

```bash
python tools/pipeline/5_edit.py --dataset edithero --case "$case_name" \
  --solver miedit-solver --inversion-steps 27 --seed 42 \
  --attention-config "$attn_config" --attention-mode all_layers \
  --out "$case_dir/05_01_attention_all_layers"

python tools/pipeline/5_edit.py --dataset edithero --case "$case_name" \
  --solver miedit-solver --inversion-steps 27 --seed 42 \
  --attention-config "$attn_config" --attention-mode values \
  --out "$case_dir/05_02_attention_values"

python tools/pipeline/5_edit.py --dataset edithero --case "$case_name" \
  --solver miedit-solver --inversion-steps 27 --seed 42 \
  --attention-config "$attn_config" --attention-mode image_tokens \
  --out "$case_dir/05_01_attention_all_layers/image_token_spatial"
```

Each run stores data in its output directory under `attention/`, organized by
phase, branch, step, and layer. `all_layers` also saves source, reconstruction,
and edited images plus inversion data. The other two modes save analysis data
only, keeping one copy of the shared outputs.

### 1: Plot cached attention

```bash
python tools/attn_analysis/1_plot_all_layers.py --kind both \
  --root "$case_dir/05_01_attention_all_layers/attention"
python tools/attn_analysis/1_plot_values.py
python tools/attn_analysis/1_plot_image_tokens.py \
  --root "$case_dir/05_01_attention_all_layers/image_token_spatial/attention"
```

| Entry | Purpose | Outputs |
| --- | --- | --- |
| `1_plot_all_layers.py` | Compare self/image-cross attention across layers and sampling steps | Curves, overviews, and statistics in `05_01_attention_all_layers/{self,cross_img}/` |
| `1_plot_values.py` | Compare source/target V and AV features | Feature-difference plots and `feature_metrics.npz` in `05_02_attention_values/` |
| `1_plot_image_tokens.py` | Inspect the spatial distribution of each image token | Per-token and all-token PNGs alongside the corresponding cache |

### 2: Compare saved images

Each entry performs a separate optional analysis; they do not form a required
sequence. Analysis scripts without a case argument currently use the default
`plane_nose_replace` paths.

| Command | Purpose | Outputs under the case results directory |
| --- | --- | --- |
| `python tools/attn_analysis/2_compare_views.py --dataset edithero --case plane_nose_replace` | Compare GT and views generated with/without text | `2_imagedream/*_comparison.png` |
| `python tools/attn_analysis/2_compare_edits.py --dataset edithero --case plane_nose_replace` | Combine baselines 01–04 and target-only generation | `experiments_comparison.png` |
| `python tools/attn_analysis/2_compare_mask_blending.py` | Compare pure SA with latent mask blending | Plots and metrics in `05_01_attention_all_layers/mask_comparison/` |
| `python tools/attn_analysis/2_plot_drift_steps.py` | Inspect per-step clean predictions and regional drift | Plots and metrics in `05_01_attention_all_layers/timestep_drift/` |
| `python tools/attn_analysis/2_plot_pixel_errors.py` | Measure edit changes and pixel errors relative to GT | Plots, NPZ data, and metrics in `05_01_attention_all_layers/pixel_errors/` |

## 7. P2P attention ablation

Set the case, input paths, steps, output path, and `modes` in
`tools/attn_control_related/p2p_attn_control/p2p_config.json`. The current backend
is SA, with four default modes: `baseline`, `self`, `cross`, and `both`.

### 0: Run one case or a batch (choose one)

```bash
python tools/attn_control_related/p2p_attn_control/0_run_p2p.py
# Or run selected cases as a batch; --gpus selects available GPUs:
python tools/attn_control_related/p2p_attn_control/0_batch_p2p.py --cases plane_nose_replace --gpus 0
```

Load the model once and generate pure-SA and attention-replacement results.
Each mode saves four views under `05_03_p2p_ablation/{baseline,self,cross,both}/`;
replacement modes also save `p2p_control.json`. The batch entry compares results
automatically and reuses completed runs whose configurations match.

To run GT masked attention, add `gt_masked` to the single-case config
`modes`. A GT mask selects source/target V at key/value positions before applying
source attention. `gt_mask_dir` defaults to `00_union_masks/mask_000.png`–`mask_003.png`.
Outputs go to `gt_masked/` within the same ablation directory. This is separate
from latent mask blending. The batch entry still runs the default four modes.

### 1: Compare one case; 2: Summarize a batch

```bash
python tools/attn_control_related/p2p_attn_control/1_compare.py --case "$case_name"
python tools/attn_control_related/p2p_attn_control/2_summarize.py
```

`1_compare.py` checks inversion/reconstruction consistency and compares modes,
saving `differences_vs_target.png`, `difference_maps.npz`, and `metrics.json` in
the ablation directory. Use `--root DIR` to select another output directory.
After a batch finishes, `2_summarize.py` reads its manifest and writes
`results/edithero/p2p_batch_summary.json`.

## 8. Reference-query difference

```bash
python tools/attn_control_related/reference_query/0_run.py --case "$case_name" --verify
# Redraw cached data without rerunning sampling:
python tools/attn_control_related/reference_query/0_run.py --case "$case_name" --plot-only
```

Record source/target reference Q against the same source K and compare query
distributions. Outputs include Q/K caches in `05_04_reference_query/features/`,
difference plots and NPZ data in `queries/`, plus `overview.png` and `manifest.json`.
Input images are referenced at their original paths. `--verify` checks that
observation does not change sampling. Use an empty output directory for new
sampling, or `--plot-only` for an existing cache.

## 9. Difference propagation

```bash
python tools/attn_control_related/difference_propagation/0_run.py --case "$case_name"
```

Read the preceding Q/K cache and propagate reference RGB differences through
attention to four views. Outputs in `05_05_difference_propagation/` include
`D.npy`, `aggregate.npz`, four-view heatmaps, and `overview.png`. Use `--cache DIR`
and `--out DIR` to override the cache and output directories.

## 10. Geometry difference

```bash
python tools/rendering/project_reference_difference.py --case "$case_name"
```

Use the source mesh and cameras to project reference RGB differences onto
visible source surfaces. This uses geometry without attention. Outputs in
`05_06_geometry_difference/` are `source_surfaces.npz`, `projection.npz`, and
`overview.png`, with explicit validity for hidden/unknown regions. Requires Blender.

To export candidate binary masks from propagation or geometry results, run:

```bash
python tools/attn_analysis/2_export_difference_masks.py \
  "$case_dir/05_05_difference_propagation" "$case_dir/05_06_geometry_difference"
```

Read continuous difference maps and write `masks/` and `masks_overview.png`
in each directory. These are exploratory candidate regions, not generation controls.

## 11. DINO feature difference

```bash
python tools/attn_control_related/extract_dino_features/0_extract_dino_features.py \
  --case "$case_name" --code /path/to/dinov2 --checkpoint /path/to/dinov2_vits14_pretrain.pth
# Extraction already plots the results; this command redraws cached features:
python tools/attn_control_related/extract_dino_features/1_plot_dino_difference.py \
  --out "$case_dir/05_07_dino_features"
# Requires source_surfaces.npz from the geometry-difference step above:
python tools/attn_control_related/extract_dino_features/2_project_to_3d.py --case "$case_name"
```

`0_` extracts DINOv2 patch features for four source images and one target
reference, saving `05_07_dino_features/{features.npz,difference.npz,overview.png,config.json}`.
`1_` redraws the differences. `2_` projects feature differences onto visible
source surfaces, saving four-view reprojection plots, a point-cloud PLY, and
a colored mesh GLB under `geometry_projection/`.
