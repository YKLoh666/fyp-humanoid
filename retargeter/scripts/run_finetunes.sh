#!/usr/bin/env bash
# The s02 single-segment fine-tunes (2026-12-07): can a fine-tune of v2 skill 1 learn s02's first right carry
# (segment 0), and with which hands? One run per variant, all in parallel in the background (safe to log out
# of SSH), sized to this machine's CPUs:
#
#   exact      the motion-capture hands
#   smoothed   the video estimate smoothed before retargeting (output/demos_smooth: Gaussian, sigma 3 frames)
#   estimated  the raw video estimate (WiLoR)
#
# Every run: the recording's own bottle (ketchup), v2's start noise (0.5 cm, 10 deg), the actor at the full
# learning rate, the person's approach replayed (act_from_grasp 3), warm start v2 skill 1, STEPS steps; then
# the checkpoint choice on validation seeds and the comparison with v2 zero-shot on test seeds (rl/finetune_demo.py).
#
#   bash scripts/run_finetunes.sh                    # all three
#   bash scripts/run_finetunes.sh smoothed exact     # only these
#   STEPS=200000 bash scripts/run_finetunes.sh
#
# Rerunning it after a stop or a reboot continues each unfinished run from its newest checkpoint.
# Follow:  tail -f output/finetune/s02_seg0_<variant>_easy.log
# Results: output/finetune/s02_seg0_<variant>_easy/evaluation/summary.json (the log ends with the table)
# Stop:    pkill -f rl.finetune_demo; pkill -f rl.train_grasp
set -euo pipefail
cd "$(dirname "$0")/.."
. .venv/bin/activate

variants=("$@")
if [ ${#variants[@]} -eq 0 ]; then variants=(exact smoothed estimated); fi
steps="${STEPS:-400000}"

# CPUs this container may use (cgroup v2 cpu.max; a Vast.ai instance showed 255 CPUs with a quota of 30.6).
cpus=$(env -u OMP_NUM_THREADS -u OMP_THREAD_LIMIT nproc)
if [ -r /sys/fs/cgroup/cpu.max ]; then
  quota=max; period=0
  read -r quota period < /sys/fs/cgroup/cpu.max || true
  case "$quota:$period" in
    *[!0-9:]* | :* | *:) ;;
    *) if [ "$period" -gt 0 ]; then
         limit=$(( (quota + period - 1) / period ))
         if [ "$limit" -lt "$cpus" ]; then cpus=$limit; fi
       fi ;;
  esac
elif [ -r /sys/fs/cgroup/cpu/cpu.cfs_quota_us ] && [ -r /sys/fs/cgroup/cpu/cpu.cfs_period_us ]; then
  # cgroup v1 (a Vast.ai instance: quota 3071999 / period 100000 = 30.7 CPUs of 128); -1 means no limit.
  quota=$(cat /sys/fs/cgroup/cpu/cpu.cfs_quota_us); period=$(cat /sys/fs/cgroup/cpu/cpu.cfs_period_us)
  if [ "$quota" -gt 0 ] && [ "$period" -gt 0 ]; then
    limit=$(( (quota + period - 1) / period ))
    if [ "$limit" -lt "$cpus" ]; then cpus=$limit; fi
  fi
fi
# Each run: n_envs simulation processes and one learner (about 0.7 GB each); n_envs divides the 20k-step checkpoints.
per_run=$(( cpus / ${#variants[@]} ))
n_envs=2
for fit in 8 5 4; do if [ $(( per_run - 1 )) -ge "$fit" ]; then n_envs=$fit; break; fi; done
workers=$(( per_run > 1 ? per_run : 1 ))
echo "$cpus CPUs: ${#variants[@]} runs x $n_envs environments, $steps steps each"

mkdir -p output/finetune
for variant in "${variants[@]}"; do
  case "$variant" in
    exact) source=(--source exact) ;;
    smoothed) source=(--source estimated --demos output/demos_smooth/demos.json) ;;
    estimated) source=(--source estimated) ;;
    *) echo "unknown variant: $variant (exact, smoothed, estimated)" >&2; exit 1 ;;
  esac
  name="s02_seg0_${variant}_easy"
  if pgrep -f "rl.finetune_demo .*output/finetune/$name\$" >/dev/null 2>&1; then
    echo "$variant: already running"
    continue
  fi
  nohup python -m rl.finetune_demo --demo s02_ketchup_grab_01 --side right --segment 0 \
    --init-from output/bottle_chain_v2/skill_1_first_carry --steps "$steps" --n-envs "$n_envs" \
    --checkpoint-frequency 20000 --act-from-grasp 3 --workers "$workers" \
    --env bottle_id=ketchup --env position_noise=0.005 --env yaw_noise_deg=10.0 \
    --sac actor_learning_rate_scale=1.0 "${source[@]}" --output-dir "output/finetune/$name" \
    >> "output/finetune/$name.log" 2>&1 < /dev/null &
  echo "$variant: pid $!, log output/finetune/$name.log"
done
