#!/usr/bin/env bash
# Pack what the skill-chain and general-carry training need into one archive for a remote machine:
# the code, the robot models, the ketchup recordings (data/ketchup/<subject>/) and their retargeted
# hands, the bottle set; if built, the demo set (output/demos), the clips (output/clips/<clip>: demos.json,
# chain_config.yaml) and the v2 chain policies the general policies and the clips' skills warm-start
# from (each chosen run's config and selected checkpoint only).
#
#   bash scripts/pack_training_bundle.sh                 # -> fyp_training_bundle.tar.gz
#   bash scripts/pack_training_bundle.sh other_name.tar.gz
#
# Run it from Git Bash (Windows) or any POSIX shell, in or below the project folder.
set -euo pipefail
cd "$(dirname "$0")/.."

out="${1:-fyp_training_bundle.tar.gz}"
paths=(
  environment rl simulation retargeter from_video configs tests scripts
  requirements-train.txt
  assets/robots assets/bottles
  data/ketchup_grab_01.npz data/ketchup
  output/keypoints/ketchup_grab_01_power
)
for path in "${paths[@]}"; do
  if [ ! -e "$path" ]; then
    echo "missing: $path" >&2
    exit 1
  fi
done
# configs/general_carry_sac.yaml: the demo set and the warm-start policies (python -m rl.train_general).
if [ -f output/demos/demos.json ]; then
  paths+=(output/demos)
else
  echo "note: no output/demos/demos.json (python -m simulation.demos build); general-carry training needs it" >&2
fi
# The demo set with smoothed video hands (scripts/run_finetunes.sh smoothed); it also reads output/demos.
if [ -f output/demos_smooth/demos.json ]; then
  paths+=(output/demos_smooth)
fi
# Clips (python -m simulation.demos chain): their demo set and chain config, not their training output.
for clip in output/clips/*/; do
  [ -f "${clip}chain_config.yaml" ] && paths+=("${clip}demos.json" "${clip}chain_config.yaml")
done
for skill in output/bottle_chain_v2/skill_1_first_carry output/bottle_chain_v2/skill_2_left_pickup; do
  [ -f "$skill/done.json" ] || continue
  run=$(sed -n 's/^  "run": "\(.*\)",$/\1/p' "$skill/done.json")
  checkpoint=$(sed -n 's/^  "checkpoint": "\(.*\)",$/\1/p' "$skill/done.json")
  for path in "$skill/done.json" "$run/config.json" "$run/model/selected_checkpoint.json"       "$run/model/sac_$checkpoint.zip" "$run/normalization/vecnormalize_$checkpoint.pkl"; do
    if [ ! -f "$path" ]; then
      echo "missing: $path (the warm start of the general policies)" >&2
      exit 1
    fi
    paths+=("$path")
  done
done
# Windows line endings (CRLF) would break the shell scripts on Linux.
carriage_return=$(printf '\r')
crlf=$(grep -l "$carriage_return" scripts/*.sh || true)
if [ -n "$crlf" ]; then
  echo "CRLF line endings in: $crlf" >&2
  echo "convert them first:  sed -i 's/\\r\$//' <file>" >&2
  exit 1
fi
# The ARCTIC body, MANO and camera files are not used in training.
tar --exclude='__pycache__' --exclude='*.pyc' --exclude='*.smplx.npy' --exclude='*.mano.npy' --exclude='*.egocam.dist.npy' -czf "$out" "${paths[@]}"
ls -lh "$out"
echo "Copy it to the remote machine, e.g.:  scp -P <port> $out root@<host>:~/"
