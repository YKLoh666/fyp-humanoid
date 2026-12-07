#!/usr/bin/env bash
# Pack what the skill-chain training needs into one archive for a remote machine (about 30 MB):
# the code, the robot models, the ketchup_grab_01 recording and its retargeted hands, the bottle set.
#
#   bash scripts/pack_training_bundle.sh                 # -> fyp_training_bundle.tar.gz
#   bash scripts/pack_training_bundle.sh other_name.tar.gz
#
# Run it from Git Bash (Windows) or any POSIX shell, in or below the project folder.
set -euo pipefail
cd "$(dirname "$0")/.."

out="${1:-fyp_training_bundle.tar.gz}"
paths=(
  environment rl simulation retargeter configs tests scripts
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
# Windows line endings (CRLF) would break the shell scripts on Linux.
carriage_return=$(printf '\r')
crlf=$(grep -l "$carriage_return" scripts/*.sh || true)
if [ -n "$crlf" ]; then
  echo "CRLF line endings in: $crlf" >&2
  echo "convert them first:  sed -i 's/\\r\$//' <file>" >&2
  exit 1
fi
tar --exclude='__pycache__' --exclude='*.pyc' -czf "$out" "${paths[@]}"
ls -lh "$out"
echo "Copy it to the remote machine, e.g.:  scp -P <port> $out root@<host>:~/"
