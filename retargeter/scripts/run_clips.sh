#!/usr/bin/env bash
# Train the chains of several clips at once (python -m simulation.demos chain wrote each clip's
# chain_config.yaml), in the background, safe to log out of SSH. Each clip's driver gets an equal share
# of the CPUs (scripts/run_chain.sh --share). Rerunning continues where they were.
#
#   bash scripts/run_clips.sh output/clips/s10_ketchup_grab_01_33-280_estimated output/clips/s07_ketchup_grab_01_26-323_estimated
#   bash scripts/run_clips.sh output/clips/a output/clips/b -- --steps 100000   # rl.train_chain options for all
#
# Each trains into <clip>/chain:  tail -f <clip>/chain/driver.log;  bash scripts/status_chain.sh <clip>/chain
# Stop them all: bash scripts/stop_chain.sh
set -euo pipefail
cd "$(dirname "$0")/.."
clips=(); extra=()
while [ $# -gt 0 ]; do
  if [ "$1" = "--" ]; then shift; extra=("$@"); break; fi
  clips+=("${1%/}"); shift
done
if [ ${#clips[@]} -eq 0 ]; then
  echo "usage: bash scripts/run_clips.sh <clip folder>... [-- rl.train_chain options]" >&2
  exit 1
fi
for clip in "${clips[@]}"; do
  if [ ! -f "$clip/chain_config.yaml" ]; then
    echo "$clip has no chain_config.yaml: write it with python -m simulation.demos chain" >&2
    exit 1
  fi
done
for clip in "${clips[@]}"; do
  bash scripts/run_chain.sh --share "${#clips[@]}" --config "$clip/chain_config.yaml" --output-dir "$clip/chain" \
    ${extra[@]+"${extra[@]}"}
done
