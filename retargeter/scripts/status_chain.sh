#!/usr/bin/env bash
# One snapshot of the skill-chain training, to read or paste back: whether the driver runs,
# where it is, each skill's bank and choice, each training run's recent episodes, the machine.
# It is printed and also saved to <chain>/status.txt (open it in VS Code: Ctrl+P, chain/status.txt).
#
#   bash scripts/status_chain.sh                 # output/chain
#   bash scripts/status_chain.sh other/chain/dir
cd "$(dirname "$0")/.."
chain="${1:-output/chain}"
python="${PYTHON:-.venv/bin/python}"
out="$chain/status.txt"
mkdir -p "$chain"

{
echo "== $(date '+%Y-%m-%d %H:%M') =="
pid=$(cat "$chain/driver.pid" 2>/dev/null)
if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; then echo "driver: running (pid $pid)"; else echo "driver: NOT running"; fi
cat "$chain/progress.json" 2>/dev/null && echo

echo "== driver.log, last 12 lines =="
tail -n 12 "$chain/driver.log" 2>/dev/null

echo "== skills and runs (training episodes: the last 200) =="
"$python" - "$chain" <<'PYTHON'
import csv
import json
import math
import sys
from pathlib import Path

chain = Path(sys.argv[1])


def mean(rows, key):
    values = []
    for row in rows:
        try:
            value = float(row.get(key) or "nan")
        except ValueError:
            continue
        if not math.isnan(value):
            values.append(value)
    return sum(values) / len(values) if values else None


def run_summary(run: Path) -> str:
    rows = []
    path = run / "training" / "episodes.csv"
    if path.is_file():
        with path.open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
    if not rows:
        state = "not started" if not run.is_dir() else "starting"
        return f"{run.name:8s} {state}"
    last = rows[-200:]
    success = sum(r.get("success") == "True" for r in last) / len(last)
    text = f"{run.name:8s} step {int(float(rows[-1]['timesteps'])):>7d}  success {success:4.0%}"
    if "lost" in last[-1]:
        # The other failures reached the end but failed the end check (for a carry: the put-down).
        text += f" (lost {sum(r.get('lost') == 'True' for r in last) / len(last):.0%})"
    for label, key, form in (("held", "held_fraction", ".2f"), ("mean end frame", "end_frame", ".0f"), ("lift", "lift_ratio", ".2f")):
        value = mean(last, key)
        if value is not None:
            text += f"  {label} {value:{form}}"
    flags = []
    if (run / "trained.json").is_file() or (run / "model" / "sac_final.zip").is_file():
        flags.append("trained")
    selected = run / "model" / "selected_checkpoint.json"
    if selected.is_file():
        choice = json.loads(selected.read_text(encoding="utf-8"))
        flags.append(f"selected {choice['checkpoint']} (validation success {choice['success_rate']:.0%})")
    log = run / "train.log"
    if log.is_file() and "Traceback" in log.read_text(encoding="utf-8", errors="replace")[-20000:]:
        flags.append("ERROR in train.log")
    if flags:
        text += "  [" + ", ".join(flags) + "]"
    # How the successful episodes did it: the robot's lift as a share of the person's, the
    # largest turn of the bottle inside the gripping hand (held needs <= 25 deg), fingers in
    # contact, and the mean following error.
    ok = [r for r in last if r.get("success") == "True"]
    detail = []
    for label, key, form, unit in (
        ("rise", "first_carry_rise_ratio", ".2f", ""),
        ("in-hand turn", "max_in_hand_rotation_deg", ".0f", " deg"),
        ("fingers", "mean_fingers_in_contact", ".1f", ""),
        ("error", "mean_position_error_cm", ".1f", " cm"),
    ):
        value = mean(ok, key)
        if value is not None:
            detail.append(f"{label} {value:{form}}{unit}")
    if detail:
        text += f"\n             on its {len(ok)} successes: " + ", ".join(detail)
    # Bottle-general chains: success per bottle family (episodes in brackets).
    families = {}
    for row in last:
        if row.get("condition_bottle_family"):
            families.setdefault(row["condition_bottle_family"], []).append(row.get("success") == "True")
    if families:
        text += "\n             by family: " + ", ".join(
            f"{family} {sum(wins) / len(wins):.0%} ({len(wins)})" for family, wins in sorted(families.items()))
    # General policies (a demo set): success per person, hand source and segment kind.
    for label, key in (("person", "condition_subject"), ("hands", "condition_hand_source"), ("kind", "condition_segment_kind")):
        groups = {}
        for row in last:
            if row.get(key):
                groups.setdefault(row[key], []).append(row.get("success") == "True")
        if groups:
            text += f"\n             by {label}: " + ", ".join(
                f"{name} {sum(wins) / len(wins):.0%} ({len(wins)})" for name, wins in sorted(groups.items()))
    return text


skills = sorted(chain.glob("skill_*"), key=lambda p: int(p.name.split("_")[1]))
skills += [chain / side for side in ("right", "left") if (chain / side).is_dir()]  # general policies
for skill in skills:
    line = skill.name
    bank = skill / "bank.json"
    if bank.is_file():
        info = json.loads(bank.read_text(encoding="utf-8"))
        line += (f"  | bank: {info['train_states']} start states ({info['train_success_rate']:.0%} of chain "
                 f"episodes reach it), {len(info['by_seed'])} validation; failed in {info['failed_in'] or '-'}")
    done = skill / "done.json"
    if done.is_file():
        choice = json.loads(done.read_text(encoding="utf-8"))
        line += f"  | DONE: {Path(choice['run']).name}, {choice['checkpoint']}, validation success {choice['success_rate']:.0%}"
    print(line)
    for run in sorted(skill.glob("seed_*")):
        print("    " + run_summary(run))
if not skills:
    print("(no skill or side started yet)")

singles = sorted(Path("output/rl").glob("*_slip_seed_*"))
if singles:
    print("single grasps (with slip):")
    for run in singles:
        print(f"    {run.parent.name}/{run.name}: " + run_summary(run).split(None, 1)[1])

summary = chain / "evaluation" / "summary.json"
if summary.is_file():
    result = json.loads(summary.read_text(encoding="utf-8"))
    print("test evaluation:", {name: f"{c['all']['success_rate'] if 'all' in c else c['success_rate']:.0%} success"
                               for name, c in result["controllers"].items()})
PYTHON

echo "== machine =="
uptime
free -g | head -2
df -h . | tail -1
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total --format=csv,noheader
fi
} 2>&1 | tee "$out"
if command -v code >/dev/null 2>&1; then
  echo "(saved to $out; open it in VS Code with: code $out)"
else
  echo "(saved to $out; open it in VS Code with Ctrl+P, then type ${out#output/})"
fi
