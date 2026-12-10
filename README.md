# Image-Based 3D Editing

Local RTX 5090 setup and activation: [environment guide](docs/environment-5090.md).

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
bash tools/pipeline/2_batch_imagedream.sh   # all 7 cases, with and without descriptions
python tools/analysis/compare_views.py --dataset edithero --case canopy_removal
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
- SA options: `--source-only` for a round trip, `--w-union-mask [DIR]` for masked editing, and `--save-clean-steps` for per-step previews. Automatic masks support the cases listed in `tools/rendering/utils_union_masks.py`; other cases require an aligned mask directory. Masks union the source/target part renders at our cameras, with the existing 9-pixel max filter; official-view masks are not reused.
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

## SA presentation panels

```bash
python tools/analysis/utils_presentation_sa.py --dataset edithero --case car_leaf_replace
# Source / VAE / SA round-trip reconstruction only:
python tools/analysis/utils_presentation_sa.py --dataset edithero --case car_leaf_replace --reconstruction-only
# Four Source views / one Target reference / Pure SA:
python tools/analysis/utils_presentation_sa.py --dataset edithero --case car_leaf_replace --editing-only
# Add the SA + union-mask row:
python tools/analysis/utils_presentation_sa.py --dataset edithero --case car_leaf_replace --editing-only --with-mask
```

Saves `presentation/sa_main.png` (Source / Target GT / Pure SA / SA + mask)
and `presentation/sa_overview.png` (all SA comparisons) under the case's results.
`--reconstruction-only` instead saves the three-row `presentation/sa_reconstruction.png`.
`--editing-only` saves `presentation/sa_editing.png`, showing only Target View 0 as the reference.
The single Target reference sits to the right of Source. Add `--with-mask` to include an SA + mask row in `presentation/sa_editing_with_mask.png`.
Uses saved images only: shared crop/scale, larger labels, no DDIM rows or rerun.


## Cache attention results

Run each recording once. Existing cached results can be reused.

```bash
# All-layer self / image cross attention
PYTHONPATH=. python tools/pipeline/5_edit.py \
  --dataset edithero --case plane_nose_replace \
  --solver miedit-solver --inversion-steps 27 --seed 42 \
  --attention-config tools/attention/attention_all_layers_config.json \
  --out results/edithero/plane_nose_replace/attention_all_layers

# Single-layer spatial maps for all 16 image tokens
PYTHONPATH=. python tools/pipeline/5_edit.py \
  --dataset edithero --case plane_nose_replace \
  --solver miedit-solver --inversion-steps 27 --seed 42 \
  --attention-config tools/attention/attention_image_tokens_config.json \
  --out results/edithero/plane_nose_replace/05_01_attention_all_layers/image_token_spatial

# All-layer V / AV
PYTHONPATH=. python tools/pipeline/5_edit.py \
  --dataset edithero --case plane_nose_replace \
  --solver miedit-solver --inversion-steps 27 --seed 42 \
  --attention-config tools/attention/attention_values_config.json \
  --out results/edithero/plane_nose_replace/attention_values
```

## Visualize cached results

No inference. Commands below currently target `plane_nose_replace`.

```bash
# All-layer attention
python tools/attention/utils_plot_self_attention_time.py
python tools/attention/utils_plot_attention_time.py

# Per-token and all-token spatial maps
python tools/attention/utils_plot_image_tokens.py \
  --root results/edithero/plane_nose_replace/05_01_attention_all_layers/image_token_spatial/attention

# V / AV
python tools/attention/utils_plot_attention_values.py

# Query regions, pixel errors, mask comparison and sampling snapshots
python tools/attention/utils_preview_query_masks.py \
  --config tools/attention/attention_all_layers_config.json
python tools/analysis/utils_plot_pixel_errors.py
python tools/analysis/utils_compare_mask_blending.py
python tools/analysis/utils_plot_drift_steps.py
```

## P2P attention replacement trial

Edit `p2p_attn_control/p2p_config.json` for all P2P settings, including inputs,
model paths, sampling parameters and output location. Null input/output paths
are derived from `dataset` and `case`. Relative paths use the working directory.
The JSON is loaded as a plain dictionary and passed directly to the pipeline;
there is no separate config class. The output `config.json` records the complete
configuration with derived input/output paths filled in.

```bash
CUDA_VISIBLE_DEVICES=1 python p2p_attn_control/run_p2p.py
```

The single-run entry has no command-line options; edit the JSON to change the
experiment. Batch runs pass each case's configuration to an independent Python
process through stdin and call `run_p2p` directly. From Python:

```python
from p2p_attn_control.run_p2p import load_config, run_p2p

config = load_config("p2p_attn_control/p2p_config.json", case="plane_nose_replace")
run_p2p(config)
```

```bash
# Pure SA / self only / image cross only / both (one model load)
CUDA_VISIBLE_DEVICES=1 python p2p_attn_control/run_p2p.py

# Visualize saved results
python p2p_attn_control/utils_compare_p2p.py --case plane_nose_replace
```

Outputs: `results/edithero/plane_nose_replace/05_03_p2p_ablation/{differences_vs_target.png,metrics.json}`.
Experiment subdirectories: `baseline/`, `self/`, `cross/`, `both/`.
Set `modes` in the JSON to select runs; `cross_fraction` sets the image cross-attention replacement fraction.
Defaults: 27 steps, seed 42; self <=16x16 for the first 40% of steps,
image cross at all layers for the first 80%; text unchanged, no mask blending.


```bash
# Set "case": "robot_cap_replace" in p2p_config.json, then run:
CUDA_VISIBLE_DEVICES=1 python p2p_attn_control/run_p2p.py
python tools/rendering/render_part_masks.py --case robot_cap_replace
python p2p_attn_control/utils_compare_p2p.py --case robot_cap_replace
```


```bash
# Run/resume every local EditHero pair (render missing inputs automatically)
python p2p_attn_control/batch_p2p.py --gpus 1 7
python p2p_attn_control/utils_summarize_p2p_batch.py
```

Batch summary: `results/edithero/p2p_batch_summary.json`.

## Mask-free reference-query differences

```bash
python tools/attention/run_reference_query.py --case plane_nose_replace --verify
python tools/attention/run_reference_query.py --case car_leaf_replace --verify
# Regenerate images without loading the model:
python tools/attention/run_reference_query.py --case plane_nose_replace --plot-only
```

View `results/edithero/<case>/05_04_reference_query/overview.png` and the per-step,
per-layer `queries/*_overlay.png` or `*_heatmap.png`. No HTML is generated.
Defaults: 27 SA steps, seed 42, sampling observations at steps 5/14/23 and
32/16/8 spatial grids. No point selection, segmentation masks, target alpha,
or ground-truth part labels participate in analysis.

At matching sampling steps and layers, save source-reference Q and target-reference
Q (fifth spatial frame), and source reconstruction K (first four spatial frames).
Both reference Q banks query the **same source K**. Compute per-head
Jensen-Shannon divergence of the two attention distributions at each reference
position, divided by log(2), then average heads. This yields a nonnegative
reference change map in [0,1]. It assumes pixel-aligned source and target reference
views; spatial misalignment and sampling-branch drift can also cause differences.
The 16 resampled IP-conditioning tokens are not used.

For each head, the mean of source/target attention distributes reference query
changes to source keys. Normalize by incoming attention mass and sum over heads
and queries to form four source change maps. Source/target reference positions
are compared directly, not aligned by a learned correspondence. These are
candidate change signals, not guaranteed semantic edit regions.

`overview.png` shows inputs, continuous differences averaged equally across the
selected steps/layers, and automatic Otsu candidate masks. Thresholding uses
full-image aggregate maps with no GT/foreground filtering. The display uses a
shared case-level 99th-percentile range; raw [0,1] JSD values are in NPZ.
Otsu uses this clipped range, so candidates depend on that scaling; these masks
are exploratory outputs, not validated segmentations or generation controls.
Individual white-on-black candidate PNGs are saved in `queries/`.

Raw Q/K remain in `features/*.npz`; differences and aggregate maps are in
`queries/*.npz`. `--plot-only` replaces only derived images/data. `--record-steps`,
`--layers`, `--steps`, `--seed` and `--out` configure new runs. `--verify` runs
plain SA with the same loaded model first and checks exact inversion and pixel
equality; duplicate baseline outputs are removed after successful validation.

## Direct image difference propagated to four views

```bash
python tools/attention/propagate_reference_difference.py --case plane_nose_replace
python tools/attention/propagate_reference_difference.py --case car_leaf_replace
```

Requires saved Q/K from `run_reference_query.py`. View
`results/edithero/<case>/05_05_difference_propagation/overview.png` for continuous
reference D and four-view M, or `inputs_difference.png` for the aligned input pair
and direct difference. Per-step/layer PNGs are saved alongside the overview.
No model inference, geometry, segmentation, point selection, thresholding or
generation changes are performed in this step.

`D = mean_RGB(abs(source_view0 - target_reference))` uses the white-composited
256x256 RGB cache inputs. Area resize D to each query grid; compute
`A = softmax(Q_target_reference @ K_source.T / sqrt(dim))` per head,
jointly over four source views' keys, then average heads. Propagate using
`M(j) = sum_i D(i)*A(i,j) / sum_i A(i,j)` to normalize incoming attention mass.
Per-record M are bilinearly resized to 256x256 and averaged equally across the
cached steps/layers. Source-reference Q is not used in this variant.

Raw [0,1] values are saved in `D.npy`, per-record NPZ, and `aggregate.npz`
(keys `D`, `M`). D displays on 0–1; all M plots for one case share a 0–99th
percentile display range recorded in `config.json`. Display clipping is not
applied to saved arrays. Standalone `M_source_*.png` use this same colormap/range.
Diffuse attention can still spread changes to unrelated parts; these continuous
maps are candidates for later investigation.

## Geometry-only difference projection

```bash
python tools/rendering/project_reference_difference.py --case plane_nose_replace
python tools/rendering/project_reference_difference.py --case car_leaf_replace
```

Images: `results/edithero/<case>/05_06_geometry_difference/overview.png`. Uses aligned
source view 0 / target RGB differences, the **source** mesh, existing source
framing and cameras. No attention, semantic masks, thresholding or generation
changes. Requires Blender (`--blender` overrides its executable).

Ray-cast each view onto the source mesh, project the surface point into the
reference camera, and sample D only if the reference camera's first ray hit is
the same surface. This backward warp avoids sparse forward-splat holes. Source
geometry is treated as opaque triangles. Depth, positions, reference UV and
visibility are saved in `source_surfaces.npz`; `projection.npz` contains D, four
transferred M maps, explicit validity, and reference changes outside the source
silhouette. No target mesh geometry is read for projection.

The overview shows inputs, overlays, raw maps, and visibility coverage. Gray
means **unknown**, not no change; only source surfaces visible in the reference
have evidence. New geometry outside the source silhouette and hidden back
surfaces are not inferred. All D/M panels share one display scale. Pixel-center
self-projection, identity D round-trip and raycast/render silhouette agreement
are checked and recorded in `config.json` before images are generated.

## Experiment directory numbering

Within each `results/edithero/<case>/`:

| Directory | Purpose |
| --- | --- |
| `00_union_masks` | Prepare union masks |
| `01_*`–`04_*` | Existing reconstruction/editing experiments |
| `05_00_attention_part_masks` | Prepare attention analysis masks |
| `05_01_attention_all_layers` | All-layer attention |
| `05_02_attention_values` | V / AV analysis |
| `05_03_p2p_ablation` | P2P intervention ablations |
| `05_04_reference_query` | Reference Q/K cache and query differences |
| `05_05_difference_propagation` | Propagate direct image differences |
| `05_06_geometry_difference` | Geometry-only difference projection |

Numbers group experiments, not execution dependencies: `05_05` reads the cache from `05_04`.

Reference-query observation runs save only `features/`, `queries/`, `manifest.json` and `overview.png`. Inputs are referenced in the manifest; standard runs do not export source, reconstruction, edited images or inversion tensors. Explicit `--verify` / `--baseline` runs retain comparison exports for validation.

## DINO feature differences (05_09)

Extract DINOv2 ViT-S/14 patch features for the four source views and the target
reference using an existing local DINOv2 checkout and checkpoint:

```bash
python extract_dino_features/extract_dino_features.py --case plane_nose_replace \
  --code /path/to/dinov2 --checkpoint /path/to/dinov2_vits14_pretrain.pth

# Redraw from cached features without loading the model
python extract_dino_features/plot_dino_difference.py \
  --out results/edithero/plane_nose_replace/05_09_dino_features

# Requires source_surfaces.npz from the 05_06 geometry experiment
python tools/analysis/project_dino_to_3d.py --case plane_nose_replace
```

Requires PyTorch, NumPy, Pillow and Matplotlib; 3D visualization additionally uses
SciPy and trimesh. Extraction uses CUDA, 448-pixel inputs and a 32×32 patch grid.
`05_09_dino_features/` stores features, input paths, checkpoint SHA256 and PNG
comparisons of aligned source-view-0/target cosine distance (no PCA or threshold).
`geometry_projection/` stores four-view reprojection PNGs, raw maps with validity,
a point-cloud preview/PLY and a colored source mesh GLB. Only reference-visible
source surfaces receive evidence; this does not infer hidden or new geometry.
Mesh vertex colors are an approximate display of the exact cached reprojections.
