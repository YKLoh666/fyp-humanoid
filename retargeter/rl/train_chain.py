"""Train the skill chain of ``configs/arctic_chain_sac.yaml`` skill by skill; safe to stop and rerun.

    python -m rl.train_chain                                  # everything, into output/chain
    python -m rl.train_chain --upto 2 --steps 3000 --seeds-per-skill 1 --n-envs 1 \\
        --bank-seeds 100-109 --validation-seeds 60-63 --checkpoint-frequency 1000 \\
        --output-dir output/chain_smoke                       # a quick plumbing check
    python -m rl.train_chain --config configs/bottle_chain_sac.yaml --output-dir output/bottle_chain
                                                              # skills 1-2 on many bottles

For each skill, in order (``rl/chain.py``):

1. state bank (all but the first skill): chain episodes through the skills
   already trained (their chosen policies), from the bank seeds (training
   starts) and the validation seeds; the successful ones' end states;
2. training: ``seeds_per_skill`` SAC runs (``python -m rl.train_grasp`` on a
   generated ``train.yaml``), in parallel processes;
3. choice: ``rl.select_grasp_checkpoint`` on each run's validation seeds that
   reached the skill, then the best run (``done.json``).

A rerun skips finished skills and steps, resumes stopped training runs from
their newest checkpoint and rebuilds nothing that exists. Logs go to
``<output>/<skill>/seed_<n>/train.log``; ``<output>/progress.json`` says
where the chain is. At the end, ``rl.evaluate_chain`` on the test seeds.

``--single-grasps`` also retrains the first grasp and the left pickup on their
own with the slip input (``configs/arctic_grasp_sac.yaml`` and
``configs/arctic_left_pickup_sac.yaml``, ``output/rl/*_slip_seed_<n>``),
alongside the chain, to compare with the runs from before the slip fix.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import yaml

from rl.chain import (
    DEFAULT_CONFIG,
    DEFAULT_OUTPUT,
    Skill,
    build_bank,
    default_workers,
    load_bank,
    load_chain,
    relative_path,
    skill_training_payload,
)
from rl.evaluate_grasp import parse_seeds
from rl.residual_rl_utils import PROJECT_ROOT, expand_seed_range

SINGLE_GRASPS = (
    ("configs/arctic_grasp_sac.yaml", "ketchup_grasp_held_slip"),
    ("configs/arctic_left_pickup_sac.yaml", "ketchup_left_pickup_slip"),
)
TRAINED = "trained.json"


def log(message: str) -> None:
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {message}", flush=True)


def _seed_text(seeds: list[int]) -> str:
    return ",".join(str(seed) for seed in seeds)


# --- training runs (subprocesses) ---------------------------------------------------------
def training_state(run_dir: Path, total_steps: int) -> str:
    """``done``, ``resume`` (a stopped run with a checkpoint) or ``new``."""
    if (run_dir / TRAINED).is_file() or (run_dir / "model" / "sac_final.zip").is_file():
        return "done"
    steps = [
        int(path.stem.rsplit("_", 1)[1]) for path in (run_dir / "model").glob("sac_step_*.zip")
        if (run_dir / "normalization" / f"vecnormalize_{path.stem.removeprefix('sac_')}.pkl").is_file()
    ]
    if steps and max(steps) >= total_steps:
        return "done"  # stopped after its last checkpoint, before the final save
    return "resume" if steps else "new"


def start_training(config: Path, seed: int, run_dir: Path) -> subprocess.Popen | None:
    payload = yaml.safe_load(Path(config).read_text(encoding="utf-8"))
    state = training_state(run_dir, int(payload["sac"]["total_timesteps"]))
    if state == "done":
        return None
    run_dir.mkdir(parents=True, exist_ok=True)
    command = [
        sys.executable, "-m", "rl.train_grasp", "--config", str(config), "--seed", str(seed),
        "--output-dir", str(run_dir), *(["--resume"] if state == "resume" else []),
    ]
    log(f"{'resuming' if state == 'resume' else 'starting'} {relative_path(run_dir)}")
    handle = (run_dir / "train.log").open("a", encoding="utf-8")
    handle.write(f"\n=== {time.strftime('%Y-%m-%d %H:%M:%S')} {' '.join(command)}\n")
    handle.flush()
    process = subprocess.Popen(command, cwd=PROJECT_ROOT, stdout=handle, stderr=subprocess.STDOUT)
    process.run_dir = run_dir  # type: ignore[attr-defined]
    process.log_handle = handle  # type: ignore[attr-defined]
    return process


def finish_training(processes: list[subprocess.Popen]) -> list[Path]:
    """Wait for the runs; mark the finished ones. The run directories that failed."""
    failed = []
    for process in processes:
        code = process.wait()
        process.log_handle.close()  # type: ignore[attr-defined]
        run_dir: Path = process.run_dir  # type: ignore[attr-defined]
        if code == 0:
            (run_dir / TRAINED).write_text(json.dumps({"finished": time.strftime("%Y-%m-%d %H:%M:%S")}), encoding="utf-8")
            log(f"trained {relative_path(run_dir)}")
        else:
            log(f"training failed: {relative_path(run_dir)} (exit {code}, see train.log)")
            failed.append(run_dir)
    return failed


def train_runs(runs: list[tuple[Path, int, Path]], attempts: int = 3) -> None:
    """Train (config, seed, run directory) runs in parallel; a failed run (e.g. out of memory)
    is resumed from its newest checkpoint, up to ``attempts`` times in all."""
    pending = runs
    for attempt in range(attempts):
        processes = [process for config, seed, run_dir in pending if (process := start_training(config, seed, run_dir))]
        failed = set(finish_training(processes))
        pending = [run for run in pending if run[2] in failed]
        if not pending:
            return
        if attempt + 1 < attempts:
            log(f"retrying {len(pending)} run(s)")
    raise RuntimeError("training failed: " + "; ".join(relative_path(run[2]) for run in pending) + " (see train.log)")


def select(run_dirs: list[Path], seeds: list[int]) -> dict[Path, dict[str, Any]]:
    """``rl.select_grasp_checkpoint`` for each run (in parallel); the selection of each."""
    processes = []
    for run_dir in run_dirs:
        selected = run_dir / "model" / "selected_checkpoint.json"
        if selected.is_file() and json.loads(selected.read_text(encoding="utf-8")).get("validation_seeds") == seeds:
            continue
        command = [sys.executable, "-m", "rl.select_grasp_checkpoint", "--experiment-dir", str(run_dir), "--seeds", _seed_text(seeds)]
        handle = (run_dir / "select.log").open("w", encoding="utf-8")
        processes.append((run_dir, handle, subprocess.Popen(command, cwd=PROJECT_ROOT, stdout=handle, stderr=subprocess.STDOUT)))
    for run_dir, handle, process in processes:
        code = process.wait()
        handle.close()
        if code != 0:
            raise RuntimeError(f"checkpoint selection failed for {relative_path(run_dir)} (see select.log)")
    return {
        run_dir: json.loads((run_dir / "model" / "selected_checkpoint.json").read_text(encoding="utf-8"))
        for run_dir in run_dirs
    }


# --- the chain ----------------------------------------------------------------------------
def write_progress(output: Path, entry: dict[str, Any]) -> None:
    path = output / "progress.json"
    progress = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    progress.update(entry, updated=time.strftime("%Y-%m-%d %H:%M:%S"))
    path.write_text(json.dumps(progress, indent=2), encoding="utf-8")


def train_skill(
    payload: dict[str, Any], skills: list[Skill], skill: Skill, chosen: list[Path], output: Path, args: argparse.Namespace
) -> Path:
    """One skill: bank, training, choice. Returns the chosen run's directory."""
    skill_dir = output / skill.label
    done = skill_dir / "done.json"
    if done.is_file():
        return PROJECT_ROOT / json.loads(done.read_text(encoding="utf-8"))["run"]
    skill_dir.mkdir(parents=True, exist_ok=True)
    validation = args.validation_seeds
    bank_path = None
    if skill.index > 0:
        bank_path = skill_dir / "bank.pkl"
        if not (bank_path.is_file() and (skill_dir / "bank.json").is_file()):
            log(f"{skill.label}: building the state bank through {skill.index} skill(s) "
                f"({len(args.bank_seeds)} training + {len(validation)} validation episodes)")
            started = time.time()
            info = build_bank(
                payload, skills[: skill.index], chosen, bank_path,
                train_seeds=args.bank_seeds, by_seeds=validation, workers=args.workers,
            )
            info["seconds"] = round(time.time() - started)
            (skill_dir / "bank.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
        info = json.loads((skill_dir / "bank.json").read_text(encoding="utf-8"))
        log(f"{skill.label}: bank has {info['train_states']} training states "
            f"({info['train_success_rate']:.0%} of the chain episodes reach it; failed in {info['failed_in']}) "
            f"and {len(info['by_seed'])} validation states")
        if info["train_states"] < args.min_bank_states or not info["by_seed"]:
            raise RuntimeError(
                f"{skill.label}: only {info['train_states']} training / {len(info['by_seed'])} validation start "
                f"states reach this skill (need {args.min_bank_states} / 1). The skills before it need to "
                f"succeed more often; see {relative_path(skill_dir / 'bank.json')}."
            )
        validation = [seed for seed in validation if seed in set(load_bank(bank_path)["by_seed"])]
    training = skill_training_payload(payload, skill, relative_path(bank_path) if bank_path else None)
    config_path = skill_dir / "train.yaml"
    config_path.write_text(yaml.safe_dump(training, sort_keys=False), encoding="utf-8")

    run_dirs = [skill_dir / f"seed_{seed}" for seed in range(args.seeds_per_skill)]
    write_progress(output, {"skill": skill.label, "stage": "training"})
    train_runs([(config_path, seed, run_dir) for seed, run_dir in enumerate(run_dirs)])
    write_progress(output, {"skill": skill.label, "stage": "choosing a checkpoint"})
    log(f"{skill.label}: choosing checkpoints on validation seeds {_seed_text(validation)}")
    selections = select(run_dirs, validation)
    for run_dir, selection in selections.items():
        log(f"  {run_dir.name}: {selection['checkpoint']}  score {selection['score']:.2f}  "
            f"success {selection['success_rate']:.0%}  held {selection['held_fraction']:.2f}")
    best_dir, best = max(selections.items(), key=lambda item: (item[1]["score"], -run_dirs.index(item[0])))
    done.write_text(
        json.dumps(
            {
                "skill": skill.label,
                "run": relative_path(best_dir),
                "checkpoint": best["checkpoint"],
                "score": best["score"],
                "success_rate": best["success_rate"],
                "validation_seeds": validation,
                "runs": {relative_path(path): selection for path, selection in selections.items()},
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    log(f"{skill.label}: chose {relative_path(best_dir)} ({best['checkpoint']}, validation success {best['success_rate']:.0%})")
    return best_dir


def single_grasp_runs(args: argparse.Namespace) -> list[tuple[Path, Path]]:
    """(config, run directory) of the single-grasp retraining runs."""
    return [
        (PROJECT_ROOT / config, PROJECT_ROOT / "output" / "rl" / f"{name}_seed_{seed}")
        for config, name in SINGLE_GRASPS
        for seed in range(args.seeds_per_skill)
    ]


def finish_single_grasps(processes: list[subprocess.Popen], args: argparse.Namespace) -> None:
    finish_training(processes)
    train_runs([(config, int(run_dir.name.rsplit("_", 1)[1]), run_dir) for config, run_dir in single_grasp_runs(args)])
    for config, run_dir in single_grasp_runs(args):
        if (run_dir / "evaluation_selected" / "summary.json").is_file():
            continue
        payload = yaml.safe_load(config.read_text(encoding="utf-8"))
        validation = sorted(expand_seed_range(payload, "validation"))
        select([run_dir], validation)
        test = sorted(expand_seed_range(payload, "test"))
        command = [sys.executable, "-m", "rl.evaluate_grasp", "--experiment-dir", str(run_dir), "--checkpoint", "selected",
                   "--seeds", f"{test[0]}-{test[-1]}"]
        with (run_dir / "evaluate.log").open("w", encoding="utf-8") as handle:
            subprocess.run(command, cwd=PROJECT_ROOT, stdout=handle, stderr=subprocess.STDOUT, check=True)
        log(f"evaluated {relative_path(run_dir)} (see evaluate.log)")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the skill chain over the whole ARCTIC sequence (resumable).")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--upto", type=int, default=None, help="Stop after this skill (1-based; default all).")
    parser.add_argument("--seeds-per-skill", type=int, default=None, help="SAC runs per skill (default chain.seeds_per_skill).")
    parser.add_argument("--steps", type=int, default=None, help="SAC steps per run (default sac.total_timesteps).")
    parser.add_argument("--n-envs", type=int, default=None, help="Environments per run (gradient steps follow, one per env step).")
    parser.add_argument("--checkpoint-frequency", type=int, default=None)
    parser.add_argument("--device", default=None, help="Learner device, e.g. cuda (default sac.device, cpu).")
    parser.add_argument("--workers", type=int, default=default_workers(), help="Processes for state banks and evaluation.")
    parser.add_argument("--bank-seeds", default=None, help="Episode seeds of the training start states (default chain.bank_seeds).")
    parser.add_argument("--validation-seeds", default=None, help="Default seeds.validation.")
    parser.add_argument("--test-seeds", default=None, help="Default seeds.test.")
    parser.add_argument("--min-bank-states", type=int, default=None)
    parser.add_argument("--single-grasps", action="store_true", help="Also retrain the first grasp and left pickup with slip.")
    parser.add_argument("--no-evaluate", action="store_true", help="Skip the final chain evaluation.")
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    payload, skills = load_chain(args.config)
    chain = dict(payload.get("chain") or {})
    sac = dict(payload.get("sac") or {})
    if args.steps is not None:
        sac["total_timesteps"] = args.steps
    if args.n_envs is not None:
        sac["n_envs"] = args.n_envs
        sac["gradient_steps"] = args.n_envs
    if args.checkpoint_frequency is not None:
        sac["checkpoint_frequency"] = args.checkpoint_frequency
    if args.device is not None:
        sac["device"] = args.device
    if sac.get("learning_starts", 0) >= sac.get("total_timesteps", 1):
        sac["learning_starts"] = max(1, sac["total_timesteps"] // 4)
    # rl.train_grasp needs this too; checked here so that the driver stops at once, not after starting the runs.
    n_envs, every = int(sac.get("n_envs", 1)), int(sac.get("checkpoint_frequency", 0))
    if every and every % n_envs:
        fits = sorted(n for n in range(1, 13) if every % n == 0)
        raise SystemExit(f"checkpoint_frequency {every} is not a multiple of --n-envs {n_envs}: use --n-envs one of "
                         f"{fits}, or a --checkpoint-frequency that {n_envs} divides")
    payload["sac"] = sac
    seed_range = lambda name: sorted(expand_seed_range(payload, name))
    bank = chain.get("bank_seeds", {"start": 100, "end": 399})
    args.bank_seeds = parse_seeds(args.bank_seeds) if args.bank_seeds else list(range(int(bank["start"]), int(bank["end"]) + 1))
    args.validation_seeds = parse_seeds(args.validation_seeds) if args.validation_seeds else seed_range("validation")
    args.test_seeds = parse_seeds(args.test_seeds) if args.test_seeds else seed_range("test")
    args.seeds_per_skill = args.seeds_per_skill or int(chain.get("seeds_per_skill", 3))
    args.min_bank_states = args.min_bank_states if args.min_bank_states is not None else int(chain.get("min_bank_states", 10))
    overlap = set(args.test_seeds) & (set(args.validation_seeds) | set(args.bank_seeds))
    if overlap:
        raise SystemExit(f"test seeds overlap the bank or validation seeds: {sorted(overlap)}")
    upto = len(skills) if args.upto is None else max(1, min(args.upto, len(skills)))

    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    (output / "chain_config.yaml").write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    log(f"chain of {len(skills)} skills -> {relative_path(output)}; training skills 1-{upto}, "
        f"{args.seeds_per_skill} run(s) of {sac['total_timesteps']} steps each, {sac.get('n_envs', 1)} env(s) per run, "
        f"learner on {sac.get('device', 'cpu')}")

    single = []
    if args.single_grasps:
        single = [process for config, run_dir in single_grasp_runs(args)
                  if (process := start_training(config, int(run_dir.name.rsplit("_", 1)[1]), run_dir))]

    chosen: list[Path] = []
    for skill in skills[:upto]:
        started = time.time()
        write_progress(output, {"skill": skill.label, "stage": "starting", "skills_done": len(chosen)})
        chosen.append(train_skill(payload, skills, skill, chosen, output, args))
        log(f"{skill.label} done ({(time.time() - started) / 3600:.1f} h)")
    write_progress(output, {"skill": None, "stage": "trained", "skills_done": len(chosen)})

    if not args.no_evaluate:
        log(f"evaluating the chain of {len(chosen)} skill(s) on test seeds {_seed_text(args.test_seeds)}")
        command = [sys.executable, "-m", "rl.evaluate_chain", "--chain-dir", str(output), "--seeds",
                   _seed_text(args.test_seeds), "--workers", str(args.workers)]
        subprocess.run(command, cwd=PROJECT_ROOT, check=True)
        if chain.get("evaluate_bottles") and not (output / "evaluation_bottles" / "summary.json").is_file():
            # Bottle-general chains: every test bottle on every test seed, and a ketchup-only first skill to compare.
            command += ["--bottles", str(chain["evaluate_bottles"])]
            specialist = chain.get("specialist")
            if specialist and (PROJECT_ROOT / specialist / "model" / "selected_checkpoint.json").is_file():
                command += ["--specialist", str(PROJECT_ROOT / specialist)]
            compare = chain.get("compare")  # an earlier bottle chain, to compare on the same bottles and seeds
            if compare and any((PROJECT_ROOT / compare).glob("skill_*/done.json")):
                command += ["--compare", str(PROJECT_ROOT / compare)]
            log(f"evaluating on the {chain['evaluate_bottles']} bottles")
            subprocess.run(command, cwd=PROJECT_ROOT, check=True)
    if single:
        log("waiting for the single-grasp runs")
    if args.single_grasps:
        finish_single_grasps(single, args)
    write_progress(output, {"stage": "finished"})
    log("finished")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
