"""Small command-line interface for data audit, training, tuning and evaluation."""

import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import yaml

from .config import Config, RefinementConfig
from .data import load_recordings, prepare, relative
from .evaluate import classical, export, write_evaluation
from .train import checkpoint, fit
from .tuning import training_config, tune_baselines, tune_models


def load_config(path):
    values = yaml.safe_load(Path(path).read_text()) if path else {}
    return RefinementConfig(**(values or {}))


def main(argv=None, command=None):
    descriptions = {
        "baselines": "Optuna-tune classical baselines on validation recordings.",
        "tune": "Optuna-tune learned models, save selected parameters, and retrain each model.",
        "evaluate": "Evaluate tuned methods and save/print accuracy, temporal metrics and coverage.",
    }
    parser = argparse.ArgumentParser(description=descriptions.get(command, __doc__))
    if command is None:
        parser.add_argument(
            "command",
            choices=(
                "audit",
                "train",
                "tune",
                "baselines",
                "evaluate",
                "export",
                "visualise",
                "annotate",
            ),
        )
    else:
        parser.set_defaults(command=command)
    work = Config().work_dir
    default_output = {
        "baselines": work / "refinement/baselines",
        "tune": work / "refinement/models",
        "evaluate": work / "results/eval",
    }.get(command, work / "refinement")
    parser.set_defaults(epochs=None, patience=None, batch=None, trials=20, occlusion_balanced=None)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--sequences", type=Path, default=Config().seq_dir)
    parser.add_argument("--output", type=Path, default=default_output)
    if command in (None, "tune", "baselines"):
        parser.add_argument(
            "--trials",
            type=int,
            default=20,
            help="total Optuna trials per method/architecture (default: 20)",
        )
    if command in (None, "train", "tune"):
        parser.add_argument("--epochs", type=int, help="maximum epochs per trial and final run")
        parser.add_argument("--patience", type=int, help="early stopping patience")
        parser.add_argument("--batch", type=int, help="training batch size")
        parser.add_argument(
            "--occlusion-balanced",
            action=argparse.BooleanOptionalAction,
            default=None,
            help="use geometry labels for balanced training sampling only",
        )
    if command in (None, "tune"):
        parser.add_argument(
            "--models",
            nargs="+",
            choices=("mk_tcn", "vanilla_tcn", "smoothnet"),
            default=["mk_tcn", "vanilla_tcn", "smoothnet"],
            help="architectures to tune and retrain (default: all three)",
        )
    if command in (None, "evaluate", "export", "visualise", "annotate"):
        parser.add_argument("--checkpoint", action="append", type=Path, default=[])
        parser.add_argument("--split", choices=("train", "val", "test"), default="test")
    if command in (None, "evaluate", "visualise"):
        parser.add_argument("--filters", type=Path, help="validation-selected classical settings")
    if command in (None, "export", "visualise"):
        parser.add_argument("--sequence", help="subject/sequence for export/visualisation")
    if command in (None, "evaluate"):
        parser.add_argument(
            "--models-dir",
            type=Path,
            default=work / "refinement/models",
            help="discover trained models here when no --checkpoint is supplied",
        )
        parser.add_argument(
            "--classical-only", action="store_true", help="evaluate without learned models"
        )
    args = parser.parse_args(argv)
    cfg, config = Config(), load_config(args.config)
    overrides = {
        key: getattr(args, key)
        for key in ("epochs", "patience", "batch", "occlusion_balanced")
        if getattr(args, key) is not None
    }
    config = replace(config, **overrides)
    if args.trials < 1:
        parser.error("--trials must be positive")
    if args.command == "annotate":
        from .visibility import annotate_sequences, occlusion_previews

        report = annotate_sequences(args.sequences, cfg, args.output)
        print(json.dumps(report, indent=2))
        print(occlusion_previews(args.sequences, cfg, args.output / "previews"))
        return
    if args.command == "audit":
        from .audit import audit

        recordings = load_recordings(args.sequences, cfg=cfg)
        report = audit(recordings, cfg, args.output / "audit.json")
        print(json.dumps({k: v for k, v in report.items() if k != "tracks"}, indent=2))
        return
    if args.command in ("train", "tune"):
        training = load_recordings(args.sequences, ("train",), cfg)
        validation = load_recordings(args.sequences, ("val",), cfg)
        if args.command == "train":
            config = training_config(config, training)
            print("best validation MPJPE20", fit(training, validation, config, args.output))
        else:
            tune_models(
                training,
                validation,
                config,
                list(dict.fromkeys(args.models)),
                args.output,
                args.trials,
            )
        return
    if args.command == "baselines":
        recordings = load_recordings(args.sequences, ("val",), cfg)
        settings = tune_baselines(recordings, config, args.output, args.trials)
        write_evaluation(recordings, config, args.output / "validation", filters=settings)
        print(f"Selected baseline parameters: {args.output / 'filters.json'}")
        return
    if args.command == "evaluate":
        if args.classical_only and args.checkpoint:
            parser.error("--classical-only cannot be combined with --checkpoint")
        if not args.checkpoint and not args.classical_only:
            args.checkpoint = sorted(args.models_dir.glob("*/best.pt"))
            if not args.checkpoint:
                parser.error(
                    "no trained models found; provide --checkpoint, --models-dir, or --classical-only"
                )
        if args.filters is None:
            default_filters = Config().work_dir / "refinement" / "baselines" / "filters.json"
            if default_filters.exists():
                args.filters = default_filters
            else:
                parser.error("provide validation-tuned --filters (run 03_tune_baseline.py first)")
    models = {}
    for path in args.checkpoint:
        name = path.parent.name
        if name in models:
            parser.error("checkpoint parent directories must have distinct names")
        models[name] = checkpoint(path)
    if models:
        configs = [c for _, c in models.values()]
        if any(
            c.scale != config.scale
            or c.common_radius != config.common_radius
            or c.min_detections != config.min_detections
            or c.max_gap != config.max_gap
            for c in configs
        ):
            parser.error("checkpoint preprocessing and evaluation config disagree")
        if config.common_radius > min(c.radius for c in configs):
            parser.error("common scoring radius must fit every model")
    recordings = load_recordings(args.sequences, (args.split,), cfg)
    if args.command == "evaluate":
        filters = json.loads(args.filters.read_text()) if args.filters else None
        training = load_recordings(args.sequences, ("train",), cfg)
        confidences, speeds = [], []
        for r in training:
            for side in range(2):
                pose, valid = relative(r.gt[:, side])
                speed_valid = valid[1:, 1:].all(-1) & valid[:-1, 1:].all(-1)
                speeds.extend(
                    np.linalg.norm(np.diff(pose[:, 1:], axis=0), axis=-1).mean(-1)[speed_valid]
                    * 30000
                )
                detection = np.isfinite(r.raw[:, side]).all((1, 2))
                confidence = r.confidence[:, side]
                confidences.extend(confidence[detection & np.isfinite(confidence)])
        if not confidences or not speeds:
            parser.error("training data is required to establish confidence and motion strata")
        strata = {
            "confidence": np.quantile(confidences, [1 / 3, 2 / 3]).tolist(),
            "speed": np.quantile(speeds, [1 / 3, 2 / 3]).tolist(),
        }
        write_evaluation(recordings, config, args.output, models, filters, strata)
        (args.output / "evaluation.json").write_text(
            json.dumps(
                {
                    "split": args.split,
                    "recordings": [r.key for r in recordings],
                    "config": asdict(config),
                    "checkpoints": [str(p) for p in args.checkpoint],
                    "filters": filters,
                    "filters_source": str(args.filters),
                    "test_exposure": "s05/s10 had prior exploratory exposure",
                    "occlusion_annotations": {
                        r.key: r.metadata.get("occlusion_annotation") for r in recordings
                    },
                },
                indent=2,
            )
        )
        print((args.output / "summary.txt").read_text(), end="")
        print(f"Results saved to {args.output.resolve()}")
        return
    if not models or not args.sequence or (args.command == "export" and len(models) != 1):
        parser.error(
            "export needs one checkpoint; visualise needs at least one; both need --sequence"
        )
    recording = next((r for r in recordings if r.key == args.sequence), None)
    if recording is None:
        parser.error("sequence is absent from the requested split")
    paths = {}
    for (name, (model, own)), checkpoint_path in zip(models.items(), args.checkpoint):
        suffix = "" if len(models) == 1 else "_" + name
        path = export(
            recording,
            model,
            own,
            args.output / (recording.key.replace("/", "_") + suffix + ".npz"),
            checkpoint_path=checkpoint_path,
        )
        paths[name] = path
        print(path)
    if args.command == "visualise":
        from .viz import export_overlay_video, visualize

        sources = {"GT": {side: recording.gt[:, i] for i, side in enumerate(("left", "right"))}}
        filters = (
            json.loads(args.filters.read_text())
            if args.filters
            else {"moving_average": 7, "savgol": 7}
        )
        for method in ("raw", "linear", "hermite", *filters):
            sources[method] = {}
            for side, label in enumerate(("left", "right")):
                data = prepare(recording, side, config)
                pose = classical(data, method, filters.get(method, 7))
                support = data["available"] if method == "raw" else data["native"]
                pose[~support] = np.nan
                if side == 0:
                    pose[..., 0] *= -1
                # Translation is display-only, consistently shared by all refiners.
                with np.load(next(iter(paths.values()))) as archive:
                    wrist = archive["wrist_display_camera"][:, side]
                sources[method][label] = (
                    recording.raw[:, side] if method == "raw" else pose + wrist[:, None]
                )
        status = []
        with np.load(next(iter(paths.values()))) as archive:
            available = archive["joint_availability"].all(-1)
            supported = archive["output_valid_mask"]
            for t in range(len(recording.raw)):
                status.append(
                    "  ".join(
                        f"{label}: "
                        + (
                            "detected"
                            if available[t, i]
                            else "reconstructed"
                            if supported[t, i]
                            else "unsupported"
                        )
                        for i, label in enumerate(("L", "R"))
                    )
                )
        for name, path in paths.items():
            with np.load(path) as archive:
                absolute = (
                    archive["joints_refined_relative"] + archive["wrist_display_camera"][:, :, None]
                )
                sources[name] = {label: absolute[:, i] for i, label in enumerate(("left", "right"))}
        stem = args.output / recording.key.replace("/", "_")
        title = recording.key + " — wrist-relative refiners at detector wrist (display only)"
        visualize(
            sources, stride=2, title=title, frame_indices=recording.frame_indices, status=status
        ).write_html(stem.with_suffix(".html"))
        export_overlay_video(
            recording.image_paths,
            sources,
            recording.intrinsics,
            stem.with_suffix(".mp4"),
            frame_indices=recording.frame_indices,
            status=status,
            caption="Refiners use detector wrist (display only)",
        )


if __name__ == "__main__":
    main()
