#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONPATH=".$(test -z "${PYTHONPATH:-}" || printf ':%s' "$PYTHONPATH")"
config_file=$(mktemp /tmp/pipeline-edit.XXXXXX.json)
trap 'rm -f "$config_file"' EXIT

configure() {
  python - "$config_file" "$case_name" "$1" "$2" "$3" <<'PY'
import json, sys
from pathlib import Path
config = json.loads(Path('tools/pipeline/config.json').read_text())
config['common']['case'] = sys.argv[2]
config[sys.argv[3]][sys.argv[4]] = sys.argv[5]
Path(sys.argv[1]).write_text(json.dumps(config))
PY
}

if (( $# == 0 )); then
  set -- plane_nose_replace robot_cap_replace lantern_red_cap_replace
fi

for case_name in "$@"; do
  base="results/edithero/$case_name"
  mkdir -p "$base/logs"
  for state in source target; do
    echo "$case_name: render $state"
    configure render state "$state"
    python tools/pipeline/1_render_views.py --config "$config_file" \
      > "$base/logs/render_$state.log" 2>&1
  done

  edit() {
    local output="$base/$1"
    local profile="$2"
    mkdir -p "$output"
    echo "$case_name: $output"
    configure edit out "$output"
    python tools/pipeline/5_edit.py --config "$config_file" --profile "$profile" > "$output/run.log" 2>&1
  }

  edit 01_4_source_roundtrip/sa source_roundtrip
  edit 02_1_target_pure_ddim_vs_sa/ddim ddim
  edit 02_1_target_pure_ddim_vs_sa/sa sa
  edit 03_1_target_pure_sa_gt_mask sa_mask
  edit 04_1_target_pure_sa_gt_mask_every_step sa_mask_clean
  echo "$case_name: target-only SA"
  configure target_only out "$base/baseline_target_only_sa_from_noise"
  python tools/pipeline/generate_target_only_sa.py --config "$config_file" \
    > "$base/logs/target_only_sa.log" 2>&1
  python tools/attn_analysis/2_compare_edits.py --dataset edithero --case "$case_name"
done
