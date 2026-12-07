"""Optional: fine-tune a general one-hand carry policy on one recording, then compare it with zero-shot.

    python -m rl.finetune_demo --demo s05_ketchup_grab_01 --side left --source estimated
    python -m rl.finetune_demo --demos output/demos_myvideo/demos.json --demo me_bottle_01 --side right \\
        --source estimated                                         # a new video's own demo set
    python -m rl.finetune_demo --demo s02_ketchup_grab_01 --side right --segment 0 --source exact \\
        --init-from output/bottle_chain_v2/skill_1_first_carry     # one segment, from a v2 policy

The general policy (``rl.train_general``) already runs on a new recording with no training. This
trains it further on that recording only, for when its zero-shot result is not good enough:

1. training: ``rl.train_grasp`` warm-started from ``--init-from`` (default ``<general>/<side>``), every
   episode one of the recording's segments of ``--side`` (``demo_id``), with the hands of ``--source``
   (a new video has only the estimated ones), the training bottles and physics randomisation;
   ``--steps`` (default 100k, about an hour at 35 steps/s with 4 environments);
2. choice: ``rl.select_grasp_checkpoint`` on validation seeds (other bottles and physics, the same
   recording);
3. comparison: the fine-tuned and the starting policy (``zero_shot``) on the test seeds, every segment of
   the recording of that side (or ``--segment``), exact McNemar test.

Output: ``<output>/train.yaml``, ``seed_0/`` (the run), ``evaluation/`` (episodes.csv, summary.json).
Default output: ``output/finetune/<demo>_<side>_<source>``.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import yaml

from environment.arctic_sequence_env import SIDES
from rl.chain import relative_path
from rl.evaluate_general import episodes, print_table, run_episodes, summarize_rows, write_rows
from rl.evaluate_grasp import parse_seeds
from rl.residual_rl_utils import PROJECT_ROOT, load_yaml_config
from rl.train_chain import log, select, train_runs
from rl.train_general import DEFAULT_CONFIG, DEFAULT_OUTPUT, chosen_run, side_payload
from simulation.demos import SOURCES, load_demo_set


def finetune_payload(
    payload: dict[str, Any], side: str, demo_id: str, source: str | None, init_from: Path, sac: dict[str, Any],
    segment: int | None = None,
) -> dict[str, Any]:
    """The ``rl.train_grasp`` config: the side's general config on one recording (or one of its
    segments), warm-started."""
    training = side_payload(payload, side, sac)
    environment = dict(training["environment"])
    environment.update(demo_id=demo_id, segment=segment, hand_source=source)
    if source is not None:
        environment["hand_sources"] = None
    training.update(
        experiment=f"finetune_{demo_id}_{side}", environment=environment,
        sac={**training["sac"], "init_from": relative_path(chosen_run(init_from))},
    )
    return training


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune a general one-hand policy on one recording.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--demos", default=None, help="Demo set holding the recording (default: the config's).")
    parser.add_argument("--demo", required=True, help="The recording's id in the demo set.")
    parser.add_argument("--side", required=True, choices=SIDES)
    parser.add_argument("--segment", type=int, default=None, help="Only this segment (its index in the demo set).")
    parser.add_argument("--source", default="estimated", choices=(*SOURCES, "mixed"),
                        help="Hands to train and test with (mixed: the config's hand_sources).")
    parser.add_argument("--init-from", type=Path, default=None, help="Default: <general output>/<side>.")
    parser.add_argument("--general-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--steps", type=int, default=100_000)
    parser.add_argument("--n-envs", type=int, default=4)
    parser.add_argument("--checkpoint-frequency", type=int, default=10_000)
    parser.add_argument("--validation-seeds", default="60-79")
    parser.add_argument("--test-seeds", default="80-99")
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--act-from-grasp", type=int, default=None,
                        help="The policy acts from this many frames before the person's grasp; before that the hand "
                             "replays the approach (a warm start's approach habits knock another person's bottle over).")
    parser.add_argument("--env", action="append", default=[], metavar="KEY=VALUE",
                        help="Environment setting for training, choice and comparison (YAML value), e.g. "
                             "bottle_id=ketchup (the video's own bottle) or position_noise=0.005; repeatable.")
    parser.add_argument("--sac", action="append", default=[], metavar="KEY=VALUE",
                        help="SAC setting (YAML value), e.g. actor_learning_rate_scale=1.0; repeatable.")
    return parser.parse_args()


def parse_settings(items: list[str]) -> dict[str, Any]:
    """``KEY=VALUE`` strings to a mapping, each value read as YAML (``0.005``, ``ketchup``, ``[0.1, 0.2]``)."""
    settings = {}
    for item in items:
        key, separator, value = item.partition("=")
        if not separator or not key.strip():
            raise ValueError(f"expected KEY=VALUE, got {item!r}")
        settings[key.strip()] = yaml.safe_load(value)
    return settings


def main() -> int:
    args = _parse_args()
    payload = load_yaml_config(args.config)
    if args.act_from_grasp is not None:
        payload["environment"] = {**payload["environment"], "act_from_grasp": args.act_from_grasp}
    payload["environment"] = {**payload["environment"], **parse_settings(args.env)}
    if args.demos:
        payload["environment"] = {**payload["environment"], "demos": args.demos}
    demos = load_demo_set(payload["environment"]["demos"])
    if args.demo not in demos:
        raise ValueError(f"{args.demo} is not in {payload['environment']['demos']} ({sorted(demos)})")
    source = None if args.source == "mixed" else args.source
    kinds = tuple(payload["environment"].get("segment_kinds") or ("carry", "pickup"))
    usable = demos[args.demo].side_segments(args.side, kinds, source)
    if args.segment is not None:
        usable = [(index, segment) for index, segment in usable if index == args.segment]
    if not usable:
        raise ValueError(f"{args.demo} has no {args.side} segment usable with the {args.source} hands")
    general = args.general_dir if args.general_dir.is_absolute() else PROJECT_ROOT / args.general_dir
    init_from = args.init_from or general / args.side
    name = f"{args.demo}_{args.side}" + (f"_segment{args.segment}" if args.segment is not None else "") + f"_{args.source}"
    output = args.output_dir or PROJECT_ROOT / "output" / "finetune" / name
    output = output if output.is_absolute() else PROJECT_ROOT / output
    output.mkdir(parents=True, exist_ok=True)
    if args.checkpoint_frequency % args.n_envs:
        raise ValueError("--checkpoint-frequency must be a multiple of --n-envs")
    sac = {
        "total_timesteps": args.steps, "n_envs": args.n_envs, "gradient_steps": args.n_envs,
        "checkpoint_frequency": args.checkpoint_frequency, **parse_settings(args.sac),
    }
    training = finetune_payload(payload, args.side, args.demo, source, init_from, sac, args.segment)
    config_path = output / "train.yaml"
    config_path.write_text(yaml.safe_dump(training, sort_keys=False), encoding="utf-8")
    log(f"fine-tuning {relative_path(chosen_run(init_from))} on {args.demo} ({args.side}: "
        + ", ".join(f"{segment.kind} {segment.start}-{segment.end}" for _, segment in usable)
        + f"; {args.source} hands), {args.steps} steps")
    run_dir = output / "seed_0"
    train_runs([(config_path, 0, run_dir)])
    validation = parse_seeds(args.validation_seeds)
    selection = select([run_dir], validation)[run_dir]
    log(f"chose {selection['checkpoint']}: validation success {selection['success_rate']:.0%}, held {selection['held_fraction']:.2f}")

    sources = list(SOURCES) if source is None else [source]
    jobs = episodes(payload, [args.side], "all", sources, parse_seeds(args.test_seeds), recordings={args.demo})
    if args.segment is not None:
        jobs = [job for job in jobs if job["segment"] == args.segment]
    controllers = ["finetuned", "zero_shot"]
    runs = {("finetuned", args.side): relative_path(run_dir), ("zero_shot", args.side): relative_path(chosen_run(init_from))}
    started = time.time()
    rows = run_episodes(payload, runs, jobs, controllers, workers=args.workers)
    write_rows(output / "evaluation" / "episodes.csv", rows)
    summary = summarize_rows(
        rows, controllers, float(payload["environment"].get("upright_tilt_deg", 15.0)), reference="finetuned"
    )
    summary.update(
        demo=args.demo, side=args.side, segment=args.segment, source=args.source, steps=args.steps, selection=selection,
        runs={f"{c}/{s}": r for (c, s), r in runs.items()}, seconds=round(time.time() - started),
    )
    (output / "evaluation" / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print_table(summary)
    log(f"written: {relative_path(output / 'evaluation' / 'summary.json')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
