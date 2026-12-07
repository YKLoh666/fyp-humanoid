#!/usr/bin/env bash
# Stop the skill-chain or general-policy training: the driver and every process it started (training runs,
# checkpoint selection, banks, evaluation). Rerun scripts/run_chain.sh to continue later;
# stopped training runs resume from their newest checkpoint.
set -uo pipefail
cd "$(dirname "$0")/.."

for file in output/*/driver.pid; do
  pid=$(cat "$file" 2>/dev/null || true)
  if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; then
    kill -TERM -- "-$pid" 2>/dev/null || kill -TERM "$pid"
  fi
done
# Anything left over (e.g. started without a process group of its own).
pkill -TERM -f "rl\.(train_chain|train_general|train_grasp|select_grasp_checkpoint|evaluate_chain|evaluate_general|evaluate_grasp|finetune_demo)" 2>/dev/null
sleep 3
pkill -KILL -f "rl\.(train_chain|train_general|train_grasp|select_grasp_checkpoint|evaluate_chain|evaluate_general|evaluate_grasp|finetune_demo)" 2>/dev/null
pkill -KILL -f "multiprocessing.spawn" 2>/dev/null
echo "stopped; rerun  bash scripts/run_chain.sh  (with the same options) to continue"
