#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../.."
config_file=$(mktemp /tmp/pipeline-render.XXXXXX.json)
trap 'rm -f "$config_file"' EXIT

for case_dir in data/edithero/*/; do
  case_name=$(basename "$case_dir")
  for state in source target; do
    python - "$config_file" "$case_name" "$state" <<'PY'
import json, sys
from pathlib import Path
config = json.loads(Path('tools/pipeline/config.json').read_text())
config['common']['case'] = sys.argv[2]
config['render']['state'] = sys.argv[3]
Path(sys.argv[1]).write_text(json.dumps(config))
PY
    python tools/pipeline/1_render_views.py \
      --config "$config_file"
  done
done
