#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONPATH=".$(test -z "${PYTHONPATH:-}" || printf ':%s' "$PYTHONPATH")"

if (( $# == 0 )); then
  set -- plane_nose_replace robot_cap_replace lantern_red_cap_replace
fi

for case_name in "$@"; do
  base="results/edithero/$case_name"
  mkdir -p "$base/logs"
  for state in source target; do
    echo "$case_name: render $state"
    python tools/pipeline/1_render_views.py --dataset edithero --case "$case_name" --state "$state" \
      > "$base/logs/render_$state.log" 2>&1
  done

  edit() {
    local output="$base/$1"
    shift
    mkdir -p "$output"
    echo "$case_name: $output"
    python tools/pipeline/5_edit.py --dataset edithero --case "$case_name" \
      --seed 42 --inversion-steps 27 --out "$output" "$@" > "$output/run.log" 2>&1
  }

  edit 01_4_source_roundtrip/sa --solver miedit-solver --source-only
  edit 02_1_target_pure_ddim_vs_sa/ddim --solver ddim-solver
  edit 02_1_target_pure_ddim_vs_sa/sa --solver miedit-solver
  edit 03_1_target_pure_sa_gt_mask --solver miedit-solver --w-union-mask
  edit 04_1_target_pure_sa_gt_mask_every_step --solver miedit-solver --w-union-mask --save-clean-steps
  echo "$case_name: target-only SA"
  python tools/pipeline/generate_target_only_sa.py --dataset edithero --case "$case_name" \
    > "$base/logs/target_only_sa.log" 2>&1
  python tools/attn_analysis/2_compare_edits.py --dataset edithero --case "$case_name"
done
