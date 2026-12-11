#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../.."

for case_dir in data/edithero/*/; do
  case_name=$(basename "$case_dir")
  for state in source target; do
    python tools/pipeline/1_render_views.py \
      --dataset edithero --case "$case_name" --state "$state"
  done
done
