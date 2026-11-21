# Image-Based 3D Editing

## 0. Download a case

```bash
python tools/0_download_edithero.py --case canopy_removal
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

## 5. Reproduce the figure-head experiments

Run from the repository root. These examples require the existing local
`data/edithero/figure_head_replace/` pair; step 0 does not currently download this case.
Render both models first; the target reference is `1_render_views/target/rgb_000.png`.

### Editing options

- `--dataset` and `--case` select the rendered inputs. `--source-views DIR` and `--new-image FILE` can be used for custom inputs.
- `--solver`: `ddim-solver` (default), `miedit-solver` (SA-Solver), or `ddpm-solver` (reserved; not implemented).
- This entry point uses ImageDream only, not native MIEdit/SD3.5.
- SA options: `--source-only` for a round trip, `--w-union-mask [DIR]` for masked editing, and `--save-clean-steps` for per-step previews. Automatic masks support `figure_head_replace`, `plane_nose_replace`, `robot_cap_replace`, and `lantern_red_cap_replace`; other cases require an aligned mask directory. Masks union the source/target part renders at our cameras, with the existing 9-pixel max filter; official-view masks are not reused.
- `--mask-first-step-only` blends once; `--mask-start-step N` delays blending (default: every step from step 1).
- Defaults: DDIM **100 steps**, SA **27 steps**, seed **42**. The examples below use **27 steps for both solvers**. SA source-only reconstruction uses CFG **1.6**; target editing uses CFG **1**.
- `--source-prompt` sets the shared source/target text (default: empty). `--inversion-steps`, `--seed`, and `--out` override steps, seed, and output. `--imagedream-root` and `--imagedream-checkpoint` override model paths. See `python tools/5_edit.py --help` for all options.

### Example runs

```bash
dataset=edithero
case_name=figure_head_replace
case_dir="results/$dataset/$case_name"
python tools/1_render_views.py --dataset "$dataset" --case "$case_name" --state source
python tools/1_render_views.py --dataset "$dataset" --case "$case_name" --state target
edit() { PYTHONPATH=. python tools/5_edit.py --dataset "$dataset" --case "$case_name" --seed 42 --inversion-steps 27 "$@"; }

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
PYTHONPATH=. python tools/generate_target_only_sa.py --dataset "$dataset" --case "$case_name"
```

- Masked outputs: `edited_masked_*.png`. Per-step previews (04): `clean_steps/{pure,masked}/`.

Run rendering, 01–04 and target-only SA for the three new cases (download them first):

```bash
bash tools/5_batch_edit.sh
# Or select cases:
bash tools/5_batch_edit.sh plane_nose_replace robot_cap_replace
```

Each case saves `experiments_comparison.png`; run logs stay beside each experiment or in `logs/`. Rerunning overwrites the selected cases' outputs.
