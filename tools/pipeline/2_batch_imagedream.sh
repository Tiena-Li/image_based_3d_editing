#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../.."

while IFS='|' read -r case_name text; do
  for mode in w_text wo_text; do
    prompt="$text"
    if [[ "$mode" == wo_text ]]; then
      prompt=""
    fi
    python tools/pipeline/2_imagedream_inpaint.py \
      --dataset edithero --case "$case_name" \
      --ref_source own_render --camera_elev 40 \
      --text "$prompt" \
      --name "own_render_az15_elev40_$mode"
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
