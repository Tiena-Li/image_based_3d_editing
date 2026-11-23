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

## 360° model previews

```bash
python tools/render_turntable.py                         # all local EditHero cases
python tools/render_turntable.py --case plane_nose_replace  # one case
```

Outputs: `data/edithero/<case>/turntable/{source,target,comparison}.gif`.
36 frames, 10 fps, 256×256 per model; same lighting, shared source/target framing,
40° elevation and 15° starting azimuth as step 1. PNG frames and render logs are kept alongside the GIFs.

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
- SA options: `--source-only` for a round trip, `--w-union-mask [DIR]` for masked editing, and `--save-clean-steps` for per-step previews. Automatic masks support the cases listed in `tools/utils_union_masks.py`; other cases require an aligned mask directory. Masks union the source/target part renders at our cameras, with the existing 9-pixel max filter; official-view masks are not reused.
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

Run rendering, 01–04 and target-only SA (download the cases first):

```bash
bash tools/5_batch_edit.sh
# Or select cases:
bash tools/5_batch_edit.sh plane_nose_replace robot_cap_replace
# Additional replacement cases:
bash tools/5_batch_edit.sh archer_shield_replace lantern_shade_replace car_leaf_replace robot_ring_replace
```

Each case saves `experiments_comparison.png`; run logs stay beside each experiment or in `logs/`. Rerunning overwrites the selected cases' outputs.

## SA presentation panels

```bash
python tools/utils_presentation_sa.py --dataset edithero --case car_leaf_replace
# Source / VAE / SA round-trip reconstruction only:
python tools/utils_presentation_sa.py --dataset edithero --case car_leaf_replace --reconstruction-only
# Four Source views / one Target reference / Pure SA:
python tools/utils_presentation_sa.py --dataset edithero --case car_leaf_replace --editing-only
# Add the SA + union-mask row:
python tools/utils_presentation_sa.py --dataset edithero --case car_leaf_replace --editing-only --with-mask
```

Saves `presentation/sa_main.png` (Source / Target GT / Pure SA / SA + mask)
and `presentation/sa_overview.png` (all SA comparisons) under the case's results.
`--reconstruction-only` instead saves the three-row `presentation/sa_reconstruction.png`.
`--editing-only` saves `presentation/sa_editing.png`, showing only Target View 0 as the reference.
The single Target reference sits to the right of Source. Add `--with-mask` to include an SA + mask row in `presentation/sa_editing_with_mask.png`.
Uses saved images only: shared crop/scale, larger labels, no DDIM rows or rerun.

## Record attention automatically

```bash
PYTHONPATH=. python tools/5_edit.py \
  --dataset edithero --case plane_nose_replace \
  --solver miedit-solver --inversion-steps 27 --seed 42 \
  --attention-config tools/attention_config.json \
  --out results/edithero/plane_nose_replace/debug_attention_stages
```

No debugger is needed. `MemoryEfficientCrossAttention.forward` calls the recorder
immediately before the existing xFormers attention calls. Without
`--attention-config`, recording is disabled; Q/K/V and attention outputs are unchanged.

Edit `tools/attention_config.json` to select:

- `layers`: module-name substrings; the example selects the first spatial transformer.
- `steps`: one-based model-prediction indices within each phase, not diffusion timesteps.
- `phases`: `inversion`, `reconstruction`, `edit` or `masked_edit`.
- `branches`: `source`, `target` or both; these describe the actual conditioning,
  not the selected query view. Unconditional CFG calls are not exported.
- `kinds`: `attn1`, `attn2_txt`, `attn2_img`.
- `view`: query frame, 0–3 for generated views or 4 for the reference.
- Exactly one selector: `point: [x,y]`, `box: [left,top,right,bottom]` or `mask`.

`"mask": "union"` prepares/reads the aligned case union mask **only to select query
tokens**. It does not enable latent blending. A custom aligned mask path also works.
The example queries View 0's edited part during inversion, Source reconstruction
and unmasked Target editing at steps 1/14/27, counted independently per phase/branch.

To inspect reference information entering a generated view, use **View Q → Reference
K/V** (`view=0..3`, reference column of attn1). `view=4` instead queries outward from
the reference; it is not the same direction. Neither map establishes causality alone.

Outputs separate inversion/sampling stages and Source/Target conditioning:

```text
<out>/attention/inversion/source/step_XX_tXXXX/
<out>/attention/sampling/source/reconstruction/step_XX_tXXXX/
<out>/attention/sampling/target/edit/step_XX_tXXXX/
<out>/attention/sampling/target/masked_edit/step_XX_tXXXX/
```

The last path is only populated when masked editing is actually run and
`masked_edit` is selected in `phases`; selecting a phase does not enable it.
For SA, `inversion` records model predictions used to prepare the inversion;
`scheduler.invert()` itself does not call attention. Inversion and sampling run
in opposite timestep orders, so compare actual `tXXXX` values, not just step indices.
Layer-named PNG titles and JSON include stage, phase, conditioning branch,
latent-blending status, timestep, layer, local query indices, per-head weights and
attn1 attention mass assigned to each frame. Images are rendered coordinate guides,
not current-step predictions. Recording adds runtime/storage, not a generation constraint.

## Inspect attention in the debugger

Pause in `MemoryEfficientCrossAttention.forward`, immediately before the relevant
`memory_efficient_attention` call, **after Q/K have been folded into heads**.
The same helper can still be called manually in Debug Console:

```python
from pathlib import Path
from tools.utils_attention import save_attention, query_indices

base = Path("results/edithero/plane_nose_replace")
images = [base / f"1_render_views/source/rgb_{index:03d}.png" for index in range(4)]
images.append(base / "1_render_views/target/rgb_000.png")

save_attention(q, k, kind="attn1", heads=self.heads, images=images,
               view=0, point=(140, 172), out="results/debug_attention/point.png")
```

Coordinates are original-image pixels: point `(x, y)` or box
`(left, top, right, bottom)` with exclusive right/bottom boundaries. Choose exactly
one selector; replace `point=...` above with either:

```python
box=(120, 152, 152, 184)
mask=base / "union_masks/mask_000.png"
```

The mask must be aligned to the queried frame; official dataset-view masks are
not aligned to our renders. White pixels select query tokens using max pooling.
Existing union masks must already exist; this helper does not render them.
`query_indices(side, mask=..., image_size=(256, 256))` also returns local token
indices separately, which can be passed as `indices=...` instead of a selector.

- `view=0..3`: generated-view queries; `view=4`: reference-frame queries.
- `kind="attn1"`: all-head spatial heatmaps over all five frames.
- `kind="attn2_txt"`: pass `q, k` before the text attention call.
- `kind="attn2_img"`: pass `q, k_ip` before the image attention call, after `k_ip` folding.
- Both attn2 modes plot condition-token bars, not reference-image spatial maps.
- Region queries are softmax-normalized over all keys individually, then averaged.
- During Source reconstruction, replace `images[-1]` with the Source `rgb_000.png`.
  Rendered images locate queries; they are not current-step clean predictions.
- PNG and JSON save selected indices and per-head weights. Use separate `out`
  filenames for each layer/step/branch; `label="target, layer name, t=..."` adds a title.
