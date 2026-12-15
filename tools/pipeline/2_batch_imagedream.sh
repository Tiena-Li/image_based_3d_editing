#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../.."
config_file=$(mktemp /tmp/pipeline-generate.XXXXXX.json)
trap 'rm -f "$config_file"' EXIT

while IFS='|' read -r case_name text; do
  for mode in w_text wo_text; do
    prompt="$text"
    if [[ "$mode" == wo_text ]]; then
      prompt=""
    fi
    python - "$config_file" "$case_name" "$prompt" "$mode" <<'PY'
import json, sys
from pathlib import Path
config = json.loads(Path('tools/pipeline/config.json').read_text())
config['common']['case'] = sys.argv[2]
config['profiles']['batch_generate'] = {'generate': dict(
    text=sys.argv[3], name='own_render_az15_elev40_' + sys.argv[4])}
Path(sys.argv[1]).write_text(json.dumps(config))
PY
    python tools/pipeline/2_imagedream_inpaint.py --config "$config_file" --profile batch_generate
  done
done <<'CASES'
canopy_removal|a small house with an uncovered porch, without a porch canopy
chair_armrests_add|a chair with two mechanical metal armrests with curved hooks
microphone_grille_retexture|a microphone with an antique bronze grille, engraved vines and dark woven metal mesh
mushroom_removal|a cluster of mushrooms without a tall central mushroom
robot_arm_replace|a floating robot with a black articulated left arm and a claw hand
snowman_hat_removal|a snowman without a hat
tower_roof_removal|a stone tower without its blue conical roof
CASES
