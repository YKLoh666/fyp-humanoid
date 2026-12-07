#!/usr/bin/env bash
# Start (or continue) the skill-chain training in the background, safe to log out of SSH.
# Rerunning it after a stop or a reboot continues where it was (rl/train_chain.py is resumable).
#
#   bash scripts/run_chain.sh                        # the whole chain, sized to this machine
#   bash scripts/run_chain.sh --single-grasps        # also retrain the two single grasps with slip
#   bash scripts/run_chain.sh --upto 2 --steps 3000  # any rl.train_chain options
#   bash scripts/run_chain.sh --n-envs 4 --workers 16  # instead of the sizing below
#   bash scripts/run_chain.sh --config configs/bottle_chain_sac.yaml --output-dir output/bottle_chain --n-envs 5
#   bash scripts/run_chain.sh --general              # the general one-hand carry policies (rl/train_general.py,
#                                                    # configs/general_carry_sac.yaml) into output/general
#   bash scripts/run_chain.sh --share 3 --config <clip>/chain_config.yaml --output-dir <clip>/chain
#                                                    # one of 3 drivers on this machine (scripts/run_clips.sh)
#
# Follow it:   tail -f <output dir>/driver.log           (default output/chain)
# Where it is: bash scripts/status_chain.sh <output dir>
# Stop it:     bash scripts/stop_chain.sh                (then rerun this script to continue)
set -euo pipefail
cd "$(dirname "$0")/.."
. .venv/bin/activate

# Sizing: each SAC run uses n_envs simulation processes plus one learner, about 0.7 GB each;
# 3 runs per skill train in parallel. 4 environments per run suits 16-32 CPUs.
# (nproc alone would report OMP_NUM_THREADS if that is set in the shell.)
cpus=$(env -u OMP_NUM_THREADS -u OMP_THREAD_LIMIT nproc)
# A container may get fewer CPUs than the host shows (cgroup v2 cpu.max holds "quota period";
# a Vast.ai instance showed 255 CPUs with a quota of 30.6).
if [ -r /sys/fs/cgroup/cpu.max ]; then
  quota=max; period=0
  read -r quota period < /sys/fs/cgroup/cpu.max || true
  case "$quota:$period" in
    *[!0-9:]* | :* | *:) ;;  # "max" (no limit) or unreadable
    *) if [ "$period" -gt 0 ]; then
         limit=$(( (quota + period - 1) / period ))
         if [ "$limit" -lt "$cpus" ]; then cpus=$limit; fi
       fi ;;
  esac
fi
n_envs=4
if [ "$cpus" -ge 48 ]; then n_envs=8; fi
if [ "$cpus" -lt 16 ]; then n_envs=2; fi
workers=$(( cpus > 2 ? cpus - 2 : 1 ))
if [ "$workers" -gt 24 ]; then workers=24; fi
# --n-envs / --workers on the command line replace the sizing; the rest goes to rl.train_chain.
out=output/chain
driver=rl.train_chain
args=()
while [ $# -gt 0 ]; do
  case "$1" in
    --general) driver=rl.train_general; out=output/general; shift ;;
    --n-envs) n_envs="$2"; n_envs_given=yes; shift 2 ;;
    --n-envs=*) n_envs="${1#*=}"; n_envs_given=yes; shift ;;
    --workers) workers="$2"; shift 2 ;;
    --workers=*) workers="${1#*=}"; shift ;;
    --share) share="$2"; shift 2 ;;
    --share=*) share="${1#*=}"; shift ;;
    --output-dir) out="$2"; args+=("$1" "$2"); shift 2 ;;
    --output-dir=*) out="${1#*=}"; args+=("$1"); shift ;;
    *) args+=("$1"); shift ;;
  esac
done

mkdir -p "$out"
if [ -n "${share:-}" ]; then
  # One of $share drivers (a clip's chain each, scripts/run_clips.sh): sized to its share of the CPUs,
  # 2 runs per skill (a clip's seeds_per_skill), n_envs a divisor of the 10k-step checkpoints.
  if [ -f "$out/driver.pid" ] && kill -0 "$(cat "$out/driver.pid")" 2>/dev/null; then
    echo "$out is already training (pid $(cat "$out/driver.pid"))"
    exit 1
  fi
  cpus=$(( cpus / share )); if [ "$cpus" -lt 1 ]; then cpus=1; fi
  if [ -z "${n_envs_given:-}" ]; then
    want=$(( cpus / 2 - 1 )); n_envs=1
    for fit in 8 5 4 2; do if [ "$want" -ge "$fit" ]; then n_envs=$fit; break; fi; done
  fi
  workers=$(( cpus > 1 ? cpus : 1 ))
else
  # One driver at a time: two would share the CPUs and slow both.
  if pgrep -f "rl\.train_(chain|general)" >/dev/null 2>&1; then
    echo "a training driver is already running (pgrep -af 'rl.train_'); stop it first: bash scripts/stop_chain.sh"
    exit 1
  fi
fi
# The general policies train 6 runs at once (2 hands x 3 seeds), each n_envs simulations + a learner.

# The SAC updates are the bottleneck on CPU (about 45 ms each on a desktop CPU); a GPU makes them
# several times faster. The simulation always runs on CPU.
device=cpu
if python -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)" 2>/dev/null; then device=cuda; fi

# No MUJOCO_GL here: training never renders (for videos on a headless machine: MUJOCO_GL=egl, needs libEGL).
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
# In its own process group (setsid), so that scripts/stop_chain.sh stops the driver and every
# training, selection and evaluation process it started, together.
launcher=()
if command -v setsid >/dev/null 2>&1; then launcher=(setsid); fi
if [ "$driver" = rl.train_general ]; then
  if [ -z "${n_envs_given:-}" ]; then n_envs=$(( cpus / 6 - 1 )); if [ "$n_envs" -lt 1 ]; then n_envs=1; fi; fi
  driver_args=(--n-envs "$n_envs" --device "$device")
else
  driver_args=(--n-envs "$n_envs" --workers "$workers" --device "$device")
fi
${launcher[@]+"${launcher[@]}"} nohup python -m "$driver" "${driver_args[@]}" \
  ${args[@]+"${args[@]}"} >> "$out/driver.log" 2>&1 < /dev/null &
echo $! > "$out/driver.pid"
echo "started $driver (pid $!; $cpus CPUs; $n_envs envs per run, learner on $device)"
echo "log: tail -f $out/driver.log"
echo "status: bash scripts/status_chain.sh $out"
