"""Evaluate the general one-hand carry policies on every segment of the test people's recordings.

    python -m rl.evaluate_general --output-dir output/general                  # the final test
    python -m rl.evaluate_general --split all --controllers specialist,replay,grip_rule \\
        --evaluation-dir output/general/probe                                  # baseline before training

Episodes: every one-hand segment (``segment_kinds``) of each side's recordings in ``--split`` (test:
s05 and s10, people no policy trained on), x each hand source the segment is usable with (exact
motion capture; estimated, as from a video), x ``--seeds`` (each seed draws a test bottle, its mass,
friction and start error; default ``general.test_seeds``, 80-99).

Controllers, all on the same episodes:

* ``general``: the side's chosen general policy (``<output>/<side>/done.json``), zero-shot on these people;
* ``specialist``: the v2 chain skill of that hand (one window of s01; ``general.specialists``);
* ``replay``: the retargeted motion, no residual;
* ``grip_rule``: the replay with the hand-tuned contact-aware grip (``--grip``).

Writes ``<evaluation-dir>/episodes.csv`` (one row per episode) and ``summary.json``: per controller and
side, by segment kind, hand source and subject; exact McNemar tests of ``general`` against the
other controllers on the paired episodes. Default ``<output>/evaluation``.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from environment.arctic_sequence_env import SIDES, ArcticSequenceEnv
from rl.chain import default_workers, load_policy, relative_path
from rl.evaluate_grasp import TASKS, parse_seeds, summarize
from rl.residual_rl_utils import PROJECT_ROOT, load_yaml_config
from rl.train_general import DEFAULT_CONFIG, DEFAULT_OUTPUT, chosen_run, side_payload
from rl.train_grasp import config_from_mapping
from simulation.demos import KINDS, SOURCES, SPLITS, load_demo_set

CONTROLLERS = ("general", "specialist", "replay", "grip_rule")
# Episode metrics kept per row (besides success and lost): what summarize() reads, the put-down, the bottle.
METRICS = (
    *TASKS["sequence"]["summary"], "final_on_block", "final_tilt_deg", "frames", "return",
    "condition_bottle", "condition_bottle_family", "condition_mass", "condition_friction",
)


# --- episodes -------------------------------------------------------------------------------
def episodes(
    payload: dict[str, Any], sides: list[str], split: str, sources: list[str], seeds: list[int],
    recordings: set[str] | None = None,
) -> list[dict[str, Any]]:
    """Every (side, recording, segment, hand source, seed) of the split (or of ``recordings``), as dicts."""
    environment = payload.get("environment") or {}
    demos = load_demo_set(environment["demos"])
    kinds = tuple(environment.get("segment_kinds") or KINDS)
    jobs = []
    for side in sides:
        for demo_id in sorted(demos):
            demo = demos[demo_id]
            if (recordings is not None and demo_id not in recordings) or (
                recordings is None and split != "all" and demo.split != split
            ):
                continue
            for index, segment in demo.side_segments(side, kinds):
                for source in sources:
                    if index not in dict(demo.side_segments(side, kinds, source)):
                        continue  # the estimate loses the hand for too long in this segment
                    jobs += [
                        {"side": side, "demo": demo_id, "subject": demo.subject, "split": demo.split, "segment": index,
                         "kind": segment.kind, "start": segment.start, "end": segment.end, "source": source, "seed": seed}
                        for seed in seeds
                    ]
    return jobs


def run_demo_episode(env: ArcticSequenceEnv, job: dict[str, Any], policy=None) -> dict[str, Any]:
    observation, _ = env.reset(
        seed=int(job["seed"]), options={"demo": job["demo"], "segment": int(job["segment"]), "hand_source": job["source"]}
    )
    total = 0.0
    while True:
        action = np.zeros(env.action_size) if policy is None else policy(observation)
        observation, reward, terminated, truncated, info = env.step(action)
        total += reward
        if terminated or truncated:
            return {**info["episode_metrics"], "return": total}


# --- workers ----------------------------------------------------------------------------------
_WORKER: dict[str, Any] = {}


def _init_worker(
    payload: dict[str, Any], runs: dict[tuple[str, str], str | None], grip: float, checkpoint: str, threads: int
) -> None:
    import torch

    torch.set_num_threads(threads)
    _WORKER.update(payload=payload, runs=runs, grip=grip, checkpoint=checkpoint, envs={}, policies={})


def _controller(controller: str, side: str):
    """The worker's environment and policy of one controller and side (built once)."""
    key = (controller, side)
    if key not in _WORKER["envs"]:
        mapping = side_payload(_WORKER["payload"], side)["environment"]
        config = config_from_mapping("sequence", mapping)
        if controller == "grip_rule":
            config = replace(config, grip=_WORKER["grip"])
        env = ArcticSequenceEnv(config)
        run = _WORKER["runs"].get(key)
        _WORKER["envs"][key] = env
        _WORKER["policies"][key] = load_policy(PROJECT_ROOT / run, env, _WORKER["checkpoint"]) if run else None
    return _WORKER["envs"][key], _WORKER["policies"][key]


def _run_job(arguments: tuple[str, dict[str, Any]]) -> dict[str, Any]:
    controller, job = arguments
    env, policy = _controller(controller, job["side"])
    metrics = run_demo_episode(env, job, policy)
    row = {"controller": controller, **job, "success": bool(metrics["success"]), "lost": bool(metrics["lost"])}
    row.update({key: metrics.get(key) for key in METRICS})
    return row


def run_episodes(
    payload: dict[str, Any], runs: dict[tuple[str, str], str | None], jobs: list[dict[str, Any]], controllers: list[str],
    *, workers: int | None = None, grip: float = 0.6, checkpoint: str = "selected",
) -> list[dict[str, Any]]:
    """Every job with every controller, in worker processes. ``runs``: (controller, side) -> the policy's
    run folder (relative to the project), None for the replay and the grip rule."""
    work = [(controller, job) for controller in controllers for job in jobs]
    workers = max(1, min(workers or default_workers(), len(work)))
    threads = max(1, (os.cpu_count() or 1) // workers)
    started = time.time()
    rows = []
    with ProcessPoolExecutor(workers, initializer=_init_worker, initargs=(payload, runs, grip, checkpoint, threads)) as pool:
        for count, row in enumerate(pool.map(_run_job, work, chunksize=max(1, len(work) // (8 * workers))), 1):
            rows.append(row)
            if count % 50 == 0 or count == len(work):
                print(f"  {count}/{len(work)} ({time.time() - started:.0f} s, {workers} workers)", flush=True)
    return rows


def write_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


# --- statistics -----------------------------------------------------------------------------
def mcnemar(rows: list[dict[str, Any]], first: str, second: str) -> dict[str, Any] | None:
    """Exact McNemar test of two controllers on the episodes both ran (paired by everything but the
    controller): how often only one of them succeeded, and the two-sided p-value."""
    from scipy.stats import binomtest

    def outcomes(name: str) -> dict[tuple, bool]:
        return {_pair_key(row): bool(row["success"]) for row in rows if row["controller"] == name}

    a, b = outcomes(first), outcomes(second)
    paired = sorted(set(a) & set(b))
    if not paired:
        return None
    only_first = sum(a[key] and not b[key] for key in paired)
    only_second = sum(b[key] and not a[key] for key in paired)
    discordant = only_first + only_second
    p_value = 1.0 if discordant == 0 else float(binomtest(only_first, discordant, 0.5).pvalue)
    return {"episodes": len(paired), f"only_{first}": only_first, f"only_{second}": only_second, "p_value": p_value}


def _pair_key(row: dict[str, Any]) -> tuple:
    return (row["side"], row["demo"], int(row["segment"]), row["source"], int(row["seed"]))


def _summary(rows: list[dict[str, Any]], upright_deg: float) -> dict[str, Any]:
    keep = ("episodes", "success_rate", "lost_rate", "mean_held_fraction", "mean_survived_fraction",
            "mean_max_in_hand_rotation_deg", "successful_mean_held_fraction")
    summary = {key: value for key, value in summarize(rows, "sequence").items() if key in keep}
    carries = [row for row in rows if row["kind"] == "carry"]
    if carries:
        # A carry ends with the bottle set down upright on the block (part of its success).
        summary["upright_put_down_rate"] = float(np.mean([
            bool(row["final_on_block"]) and float(row["final_tilt_deg"]) <= upright_deg for row in carries
        ]))
    return summary


def summarize_rows(
    rows: list[dict[str, Any]], controllers: list[str], upright_deg: float = 15.0, reference: str = "general"
) -> dict[str, Any]:
    """Per controller and side, by kind, source and subject; McNemar of ``reference`` against the others."""
    result: dict[str, Any] = {"controllers": {}, "mcnemar": {}}
    for controller in controllers:
        own = [row for row in rows if row["controller"] == controller]
        if not own:
            continue
        by_side: dict[str, Any] = {}
        for side in sorted({row["side"] for row in own}):
            side_rows = [row for row in own if row["side"] == side]
            entry = {"all": _summary(side_rows, upright_deg)}
            for field in ("kind", "source", "subject"):
                entry[f"by_{field}"] = {
                    value: _summary([row for row in side_rows if row[field] == value], upright_deg)
                    for value in sorted({row[field] for row in side_rows})
                }
            by_side[side] = entry
        result["controllers"][controller] = {"all": _summary(own, upright_deg), "sides": by_side}
    if reference in controllers:
        for other in controllers:
            if other != reference and (test := mcnemar(rows, reference, other)) is not None:
                result["mcnemar"][f"{reference}_vs_{other}"] = test
    return result


def print_table(summary: dict[str, Any]) -> None:
    print(f"{'controller':12s} {'side':6s} {'group':22s} {'episodes':>8s} {'success':>8s} {'lost':>6s} {'held':>6s}")
    for controller, entry in summary["controllers"].items():
        for side, side_entry in entry["sides"].items():
            groups = [("all", side_entry["all"])]
            for field in ("kind", "source", "subject"):
                groups += [(f"{field} {value}", value_summary) for value, value_summary in side_entry[f"by_{field}"].items()]
            for label, group in groups:
                held = group.get("mean_held_fraction")
                print(f"{controller:12s} {side:6s} {label:22s} {group['episodes']:8d} {group['success_rate']:8.0%} "
                      f"{group['lost_rate']:6.0%} {'' if held is None else format(held, '6.2f')}")
    for name, test in summary["mcnemar"].items():
        print(f"{name}: {test}")


# --- main -----------------------------------------------------------------------------------
def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate the general one-hand carry policies on unseen people.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT, help="The trained policies (train_general).")
    parser.add_argument("--evaluation-dir", type=Path, default=None, help="Default: <output-dir>/evaluation.")
    parser.add_argument("--demos", default=None, help="Another demo set (default: the config's environment.demos).")
    parser.add_argument("--split", default="test", choices=(*SPLITS, "all"))
    parser.add_argument("--sides", default=",".join(SIDES))
    parser.add_argument("--sources", default=",".join(SOURCES))
    parser.add_argument("--seeds", default=None, help="Default: the config's general.test_seeds (80-99).")
    parser.add_argument("--controllers", default=",".join(CONTROLLERS))
    parser.add_argument("--checkpoint", default="selected", help="selected, final or step_<n>, for every policy run.")
    parser.add_argument("--grip", type=float, default=0.6, help="Grip of the grip-rule baseline.")
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--limit", type=int, default=None, help="Only the first N episodes per controller (a smoke test).")
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    payload = load_yaml_config(args.config)
    if args.demos:
        payload["environment"] = {**payload["environment"], "demos": args.demos}
    general = payload.get("general") or {}
    sides = [side for side in args.sides.split(",") if side]
    sources = [source for source in args.sources.split(",") if source]
    controllers = [name for name in args.controllers.split(",") if name]
    for name, values, allowed in (("sides", sides, SIDES), ("sources", sources, SOURCES), ("controllers", controllers, CONTROLLERS)):
        if not values or any(value not in allowed for value in values):
            raise ValueError(f"--{name}: a comma-separated subset of {allowed}")
    if args.seeds:
        seeds = parse_seeds(args.seeds)
    else:
        test_seeds = general.get("test_seeds") or {"start": 80, "end": 99}
        seeds = list(range(int(test_seeds["start"]), int(test_seeds["end"]) + 1))
    output = args.output_dir if args.output_dir.is_absolute() else PROJECT_ROOT / args.output_dir
    evaluation = args.evaluation_dir or output / "evaluation"
    evaluation = evaluation if evaluation.is_absolute() else PROJECT_ROOT / evaluation
    runs: dict[tuple[str, str], str | None] = {}
    for side in sides:
        for controller in controllers:
            if controller == "general":
                runs[(controller, side)] = relative_path(chosen_run(output / side))
            elif controller == "specialist":
                source = (general.get("specialists") or {}).get(side)
                if not source:
                    raise ValueError(f"general.specialists has no {side} policy")
                runs[(controller, side)] = relative_path(chosen_run(source))
            else:
                runs[(controller, side)] = None

    jobs = episodes(payload, sides, args.split, sources, seeds)
    if not jobs:
        raise RuntimeError(f"no {sides} segment in split {args.split} of {payload['environment']['demos']}")
    if args.limit:
        jobs = jobs[: args.limit]
    segments = {(job["side"], job["demo"], job["segment"]) for job in jobs}
    print(f"{len(jobs) * len(controllers)} episodes: {len(segments)} segment(s) x sources x {len(seeds)} seed(s) x "
          f"{len(controllers)} controller(s)", flush=True)
    started = time.time()
    rows = run_episodes(payload, runs, jobs, controllers, workers=args.workers, grip=args.grip, checkpoint=args.checkpoint)
    evaluation.mkdir(parents=True, exist_ok=True)
    write_rows(evaluation / "episodes.csv", rows)
    summary = summarize_rows(rows, controllers, float(payload["environment"].get("upright_tilt_deg", 15.0)))
    summary.update(
        split=args.split, seeds=seeds, sources=sources, grip_rule_grip=args.grip, runs={f"{c}/{s}": r for (c, s), r in runs.items()},
        demos=payload["environment"]["demos"], seconds=round(time.time() - started),
    )
    (evaluation / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print_table(summary)
    print(f"written: {relative_path(evaluation / 'episodes.csv')}, {relative_path(evaluation / 'summary.json')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
