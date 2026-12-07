"""Evaluate the trained skill chain over the whole ARCTIC sequence, against the replay and the grip rule.

    python -m rl.evaluate_chain --chain-dir output/chain --seeds 80-99
    python -m rl.evaluate_chain --chain-dir output/chain --video 80     # also an MP4 of seed 80

Each test episode runs the chain from the recorded start (frame 31) through every
trained skill (``done.json`` of each skill in the chain directory), each skill
starting where the previous one ended; it succeeds only if every skill does,
the last one ending with the bottle put down upright and let go. Controllers on
the same seeds (mass, friction, start error), all with the chain's playback,
object-relative replay and success measure (``chain_config.yaml``):

* ``chain``: the trained skills (selected checkpoints);
* ``replay``: zero action in every skill (the retargeted motion, anchored);
* ``grip_rule``: the replay with the contact-aware grip (``--grip``, default 0.6).

Writes ``<chain-dir>/evaluation/episodes.csv`` (one row per controller, seed and
skill run) and ``summary.json``, and prints, per controller, full-sequence
success, how far the episodes got and each skill's success rate (of the
episodes that reached it).

Bottle-general chains (``configs/bottle_chain_sac.yaml``):

    python -m rl.evaluate_chain --chain-dir output/bottle_chain --bottles test \\
        --specialist output/chain/skill_1_first_carry/seed_0

runs every controller on each bottle of ``--bottles`` (a split, ``real`` for the
ketchup and the scans, or ids) for every seed, and ``--specialist`` adds a
ketchup-only first-skill run (``ketchup_only``, its own observation, skill 1
only). Writes ``<chain-dir>/evaluation_bottles/`` (episodes.csv, summary.json)
and prints, per bottle and per family: chain success, first-skill success, and,
on the successful first-skill episodes, held fraction, the bottle's largest turn
in the hand, fingers in contact and how much of the person's lift was made.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np

from rl.chain import ChainResult, build_envs, close_envs, default_workers, load_chain, load_policy, run_chain, run_chains
from rl.evaluate_grasp import parse_seeds
from rl.residual_rl_utils import PROJECT_ROOT


def chosen_runs(chain_dir: Path, skills) -> list[Path]:
    """The chosen run of each trained skill, in order, up to the first untrained one."""
    runs = []
    for skill in skills:
        done = chain_dir / skill.label / "done.json"
        if not done.is_file():
            break
        runs.append(PROJECT_ROOT / json.loads(done.read_text(encoding="utf-8"))["run"])
    return runs


def summarize_chain(results: dict[int, ChainResult], skills) -> dict[str, Any]:
    episodes = list(results.values())
    count = max(len(episodes), 1)
    reached_end = [result.skills[-1]["end_frame"] for result in episodes]  # where lost, or the window's end
    per_skill = []
    for skill in skills:
        rows = [result.skills[skill.index] for result in episodes if len(result.skills) > skill.index]
        carried = [row for row in rows if row["carry_frames"] > 0]
        per_skill.append(
            {
                "skill": skill.label,
                "reached": len(rows),
                "success_rate": float(np.mean([row["success"] for row in rows])) if rows else None,
                "lost_rate": float(np.mean([row["lost"] for row in rows])) if rows else None,
                "mean_held_fraction": float(np.mean([row["held_fraction"] for row in carried])) if carried else None,
                "mean_position_error_cm": float(np.mean([row["mean_position_error_cm"] for row in rows])) if rows else None,
                "max_in_hand_rotation_deg": float(np.mean([row["max_in_hand_rotation_deg"] for row in carried])) if carried else None,
                "mean_slip_speed_cm_s": float(np.mean([row["mean_slip_speed_cm_s"] for row in carried])) if carried else None,
                "mean_playback_rate": float(np.mean([row["mean_playback_rate"] for row in rows])) if rows else None,
            }
        )
    return {
        "episodes": len(episodes),
        "success_rate": sum(result.success for result in episodes) / count,
        "mean_skills_completed": float(np.mean([len(result.skills) - (0 if result.success else 1) for result in episodes])),
        "mean_last_frame": float(np.mean(reached_end)),
        "failed_in": {
            skills[index].label: sum(result.failed_skill == index for result in episodes)
            for index in sorted({result.failed_skill for result in episodes if result.failed_skill is not None})
        },
        "skills": per_skill,
    }


def print_summary(summaries: dict[str, dict[str, Any]], skills) -> None:
    print(f"\n{'controller':12s} {'success':>8s} {'skills done':>12s} {'last frame':>11s}  failed in")
    for name, summary in summaries.items():
        print(f"{name:12s} {summary['success_rate']:8.0%} {summary['mean_skills_completed']:12.1f} "
              f"{summary['mean_last_frame']:11.0f}  {summary['failed_in']}")
    print("\nper skill: success of the episodes that reached it (reached), held fraction, in-hand rotation")
    header = f"{'skill':28s}" + "".join(f"{name:>26s}" for name in summaries)
    print(header)
    for skill in skills:
        cells = []
        for summary in summaries.values():
            row = summary["skills"][skill.index] if skill.index < len(summary["skills"]) else None
            if not row or not row["reached"]:
                cells.append(f"{'-':>26s}")
                continue
            held = "-" if row["mean_held_fraction"] is None else f"{row['mean_held_fraction']:.2f}"
            rotation = "-" if row["max_in_hand_rotation_deg"] is None else f"{row['max_in_hand_rotation_deg']:.0f}"
            cells.append(f"{row['success_rate']:>8.0%} ({row['reached']:2d}) {held:>5s} {rotation:>4s}deg")
        print(f"{skill.label:28s}" + "".join(cells))


def record_chain(payload, skills, runs, seed: int, path: Path, label: str, *, grip: float | None = None) -> None:
    """MP4 of one chain episode in simulated real time (slowed playback shows slowed)."""
    import cv2
    import mujoco

    envs = build_envs(payload, skills, **({} if grip is None else {"grip": grip}), ghost=True)
    policies = [None if run is None else load_policy(run, env) for run, env in zip(runs, envs)]
    scene = envs[0].scene
    width, height = 640, 480
    scene.model.vis.global_.offwidth = max(scene.model.vis.global_.offwidth, width)
    scene.model.vis.global_.offheight = max(scene.model.vis.global_.offheight, height)
    renderer = mujoco.Renderer(scene.model, height=height, width=width)
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (2 * width, height))
    cameras = []

    def on_frame(index, env, info) -> None:
        if not cameras:
            for azimuth, elevation in ((-90.0, -20.0), (180.0, -10.0)):
                camera = mujoco.MjvCamera()
                camera.lookat[:] = env.scene.object_pose()[:3, 3] + np.array([0.0, 0.0, 0.08])
                camera.distance, camera.azimuth, camera.elevation = 0.9, azimuth, elevation
                cameras.append(camera)
        images = []
        for camera in cameras:
            renderer.update_scene(env.scene.data, camera)
            images.append(renderer.render())
        image = cv2.cvtColor(np.concatenate(images, axis=1), cv2.COLOR_RGB2BGR)
        state = "" if info is None else ("carrying" if info["carrying"] else "") + (", held" if info["held"] else "")
        text = f"{label} seed {seed}  {skills[index].label}  frame {env.frame}  rate {env._rate():.2f}  {state}"
        cv2.putText(image, text, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
        writer.write(image)

    try:
        result = run_chain(envs, policies, seed, on_frame=on_frame)
        verdict = "success" if result.success else f"failed in {skills[result.failed_skill].label}"
        print(f"{label}: {path} ({verdict})")
    finally:
        writer.release()
        renderer.close()
        close_envs(envs)


def _mean(values) -> float | None:
    values = [float(v) for v in values if v is not None and not np.isnan(float(v))]
    return float(np.mean(values)) if values else None


def bottle_list(selection: str, bottles: dict) -> list[str]:
    """A split name, ``real`` (the ketchup and the scans) or comma-separated bottle ids."""
    from simulation.bottles import SPLITS, bottle_ids

    if selection in SPLITS:
        return bottle_ids(bottles, selection)
    if selection == "real":
        return sorted(bottle_id for bottle_id, spec in bottles.items() if spec.family in ("ketchup", "scan"))
    ids = [part.strip() for part in selection.split(",") if part.strip()]
    unknown = [bottle_id for bottle_id in ids if bottle_id not in bottles]
    if unknown:
        raise SystemExit(f"unknown bottles: {unknown}")
    return ids


def specialist_payload(run_dir: Path, skill, bottle_set: str) -> dict[str, Any]:
    """A one-skill chain payload in which a run trained on the ketchup alone replays as it was trained,
    on the bottles of ``bottle_set``."""
    trained = json.loads((Path(run_dir) / "config.json").read_text(encoding="utf-8"))
    environment = {"observe_slip": False, **trained["environment"], "bottles": bottle_set}
    return {"environment": environment, "skills": [{"name": skill.name, "start": skill.start, "end": skill.end,
                                                     "sides": list(skill.sides)}]}


def bottle_summary(rows: list[dict[str, Any]], skill_count: int) -> dict[str, Any]:
    """Per-episode rows (one per skill run) of one controller -> chain and per-skill results; stability
    on each skill's successful episodes."""
    episodes = {}
    for row in rows:
        episodes.setdefault((row["bottle"], row["seed"]), []).append(row)
    summary = {
        "episodes": len(episodes),
        "chain_success_rate": float(np.mean([bool(r[0]["chain_success"]) for r in episodes.values()])) if episodes else None,
        "skills": [],
    }
    for index in range(skill_count):
        runs = [r for r in rows if r["skill"] == index]
        wins = [r for r in runs if r["success"]]
        summary["skills"].append(
            {
                "reached": len(runs),
                "success_rate": float(np.mean([r["success"] for r in runs])) if runs else None,
                # Failures split: lost on the way, or carried to the end and not set down upright on the block.
                "lost_rate": float(np.mean([bool(r["lost"]) for r in runs])) if runs else None,
                "held_fraction": _mean(r["held_fraction"] for r in wins),
                "max_in_hand_rotation_deg": _mean(r["max_in_hand_rotation_deg"] for r in wins),
                "fingers_in_contact": _mean(r["mean_fingers_in_contact"] for r in wins),
                "rise_ratio": _mean(r["first_carry_rise_ratio"] for r in wins),
            }
        )
    return summary


def evaluate_bottles(args: argparse.Namespace, payload, skills, runs, controllers: list[str]) -> int:
    from simulation.bottles import load_bottle_set

    bottle_set = (payload.get("environment") or {}).get("bottles")
    if not bottle_set:
        raise SystemExit("--bottles needs a chain trained with a bottle set (environment.bottles)")
    bottles = load_bottle_set(bottle_set)
    ids = bottle_list(args.bottles, bottles)
    seeds = parse_seeds(args.seeds)
    evaluated = skills[: len(runs)] if "chain" in controllers else skills
    entries = []
    for name in controllers:
        entries.append((name, payload, evaluated, runs if name == "chain" else [None] * len(evaluated),
                        {"grip": args.grip} if name == "grip_rule" else {}))
    if args.specialist:
        entries.append(("ketchup_only", specialist_payload(args.specialist, skills[0], bottle_set), skills[:1],
                        [args.specialist], {}))
    if args.compare:
        # An earlier bottle chain, replayed under its own config (its rewards may differ; what it sees does not).
        compare_payload, compare_skills = load_chain(args.compare / "chain_config.yaml")
        compare_runs = chosen_runs(args.compare, compare_skills)
        if not compare_runs:
            raise SystemExit(f"--compare: no trained skill in {args.compare}")
        entries.append(("previous", compare_payload, compare_skills[: len(compare_runs)], compare_runs, {}))
    output = args.chain_dir / "evaluation_bottles"
    output.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    for name, entry_payload, entry_skills, entry_runs, overrides in entries:
        print(f"{name}: {len(ids)} bottles x {len(seeds)} seeds", flush=True)
        results = run_chains(entry_payload, entry_skills, entry_runs, seeds, workers=args.workers, overrides=overrides,
                             keep_states=False, bottles=ids)
        for (bottle, seed), result in sorted(results.items()):
            for metrics in result.skills:
                rows.append({"controller": name, "bottle": bottle, "family": bottles[bottle].family, "seed": seed,
                             "skill_label": entry_skills[metrics["skill"]].label, "chain_success": result.success,
                             "chain_skills": len(entry_skills), **metrics})
    with (output / "episodes.csv").open("w", newline="", encoding="utf-8") as handle:
        fields = list(dict.fromkeys(key for row in rows for key in row))
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    names = [entry[0] for entry in entries]
    families = list(dict.fromkeys(bottles[bottle_id].family for bottle_id in ids))
    groups = {**{bottle_id: [bottle_id] for bottle_id in ids},
              **{f"family {family}": [b for b in ids if bottles[b].family == family] for family in families},
              "all": ids}
    summary: dict[str, Any] = {"seeds": seeds, "bottles": ids, "skills": [s.label for s in evaluated],
                               "runs": [str(r) for r in runs], "specialist": str(args.specialist or ""),
                               "compare": str(args.compare or ""), "results": {}}
    for group, members in groups.items():
        summary["results"][group] = {}
        for name, _, entry_skills, _, _ in entries:
            selected = [row for row in rows if row["controller"] == name and row["bottle"] in members]
            summary["results"][group][name] = bottle_summary(selected, len(entry_skills))
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\nper bottle: chain success | first skill: success, held, in-hand turn, fingers, rise "
          "(stability on its successful episodes)")
    print(f"{'bottle':28s}" + "".join(f"{name:>44s}" for name in names))
    for group in groups:
        cells = []
        for name in names:
            result = summary["results"][group][name]
            first = result["skills"][0]
            text = lambda value, form: "-" if value is None else format(value, form)
            chain = "-" if result["chain_success_rate"] is None else f"{result['chain_success_rate']:.0%}"
            cells.append(f"{chain:>5s} | {text(first['success_rate'], '.0%'):>4s} {text(first['held_fraction'], '.2f'):>5s} "
                         f"{text(first['max_in_hand_rotation_deg'], '.0f'):>4s}deg {text(first['fingers_in_contact'], '.1f'):>4s} "
                         f"{text(first['rise_ratio'], '.2f'):>5s}")
        print(f"{group:28s}" + "".join(f"{cell:>44s}" for cell in cells))
    print(f"\n{output / 'summary.json'}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate the skill chain over the whole sequence.")
    parser.add_argument("--chain-dir", type=Path, default=PROJECT_ROOT / "output" / "chain")
    parser.add_argument("--config", type=Path, default=None, help="Default <chain-dir>/chain_config.yaml.")
    parser.add_argument("--seeds", default="80-99")
    parser.add_argument("--controllers", default="chain,replay,grip_rule")
    parser.add_argument("--grip", type=float, default=0.6, help="Grip of the grip-rule baseline.")
    parser.add_argument("--workers", type=int, default=default_workers())
    parser.add_argument("--video", type=int, action="append", default=[], help="Also render this seed (repeatable).")
    parser.add_argument("--bottles", default=None,
                        help="Bottle-general chain: evaluate on these bottles (a split, 'real', or comma-separated ids).")
    parser.add_argument("--specialist", type=Path, default=None,
                        help="With --bottles: also a ketchup-only first-skill run (e.g. output/chain/skill_1_first_carry/seed_0).")
    parser.add_argument("--compare", type=Path, default=None,
                        help="With --bottles: also an earlier bottle chain directory (as 'previous'), e.g. output/bottle_chain.")
    args = parser.parse_args()
    config = args.config or args.chain_dir / "chain_config.yaml"
    payload, skills = load_chain(config)
    runs = chosen_runs(args.chain_dir, skills)
    controllers = [name.strip() for name in args.controllers.split(",") if name.strip()]
    if "chain" in controllers and not runs:
        parser.error(f"no trained skill in {args.chain_dir} (no {skills[0].label}/done.json)")
    if runs and len(runs) < len(skills):
        print(f"Only skills 1-{len(runs)} are trained: evaluating the chain up to {skills[len(runs) - 1].label}.")
    if args.bottles:
        return evaluate_bottles(args, payload, skills, runs, controllers)
    evaluated = skills[: len(runs)] if "chain" in controllers else skills
    seeds = parse_seeds(args.seeds)
    output = args.chain_dir / "evaluation"
    output.mkdir(parents=True, exist_ok=True)

    summaries: dict[str, dict[str, Any]] = {}
    rows: list[dict[str, Any]] = []
    for name in controllers:
        controller_runs = runs if name == "chain" else [None] * len(evaluated)
        overrides = {"grip": args.grip} if name == "grip_rule" else {}
        print(f"{name}: {len(seeds)} episodes", flush=True)
        results = run_chains(payload, evaluated, controller_runs, seeds, workers=args.workers, overrides=overrides, keep_states=False)
        summaries[name] = summarize_chain(results, evaluated)
        for seed in seeds:
            for metrics in results[seed].skills:
                rows.append({"controller": name, "seed": seed, "skill_label": evaluated[metrics["skill"]].label,
                             "chain_success": results[seed].success, **metrics})
    with (output / "episodes.csv").open("w", newline="", encoding="utf-8") as handle:
        fields = list(dict.fromkeys(key for row in rows for key in row))
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    (output / "summary.json").write_text(
        json.dumps({"seeds": seeds, "skills": [s.label for s in evaluated], "runs": [str(r) for r in runs],
                    "controllers": summaries}, indent=2),
        encoding="utf-8",
    )
    print_summary(summaries, evaluated)
    for seed in args.video:
        for name in controllers:
            record_chain(
                payload, evaluated, runs if name == "chain" else [None] * len(evaluated), seed,
                output / f"{name}_seed{seed}.mp4", name, grip=args.grip if name == "grip_rule" else None,
            )
    print(f"\n{output / 'summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
