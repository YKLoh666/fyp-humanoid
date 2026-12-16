"""Run the hand-motion study from data pairing to trajectory export."""

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

from hand_motion._core.config import Config, MotionConfig, NeuralConfig

COMMANDS = {
    "build": "Pair ARCTIC ground truth with frozen WiLoR predictions",
    "tune": "Fit fixed rotations and tune stabilizers on validation",
    "train": "Train residual models and select validation checkpoints",
    "evaluate": "Compare methods with ground truth",
    "report": "Render an evaluation directory as HTML",
    "refine": "Export trajectories from frozen predictions",
    "visualise": "Visualise one recording",
    "annotate": "Generate optional external-occlusion diagnostics",
}


def add_arguments(parser, command):
    from hand_motion._core.refinement.motion import METHODS

    work = Config().work_dir / "study"
    input_help = (
        "paired-recording directory" if command == "annotate" else "recording directory or .npz"
    )
    parser.add_argument("--sequences", type=Path, default=Config().seq_dir, help=input_help)
    parser.add_argument("--output", type=Path, help="output directory")
    if command == "annotate":
        return
    parser.add_argument("--config", type=Path, help="base motion settings as YAML")
    if command == "tune":
        parser.add_argument("--trials", type=int, default=20)
        parser.add_argument("--methods", nargs="+", choices=("savgol", "one_euro", "structured_init"))
        parser.add_argument("--fit-calibration-only", action="store_true")
        return
    parser.add_argument("--parameters", type=Path, help="saved tuning parameters.json")
    parser.add_argument("--neural-dir", type=Path, default=work / "models")
    if command == "train":
        parser.add_argument("--epochs", type=int, default=100)
        parser.add_argument("--batch", type=int, default=32)
        return
    parser.add_argument("--split", choices=("train", "val", "test", "all"), default="test")
    parser.add_argument("--methods", nargs="+", choices=METHODS)
    parser.add_argument("--sequence", required=command == "visualise", help="subject/recording")


def main(argv=None, command=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "video":
        from hand_motion._core.demo.video import main as video_main

        video_main(argv[1:])
        return
    if command is not None:
        argv.insert(0, command)
    parser = argparse.ArgumentParser(prog="hand-motion", description=__doc__)
    subcommands = parser.add_subparsers(dest="command", required=True)
    parsers = {
        name: subcommands.add_parser(name, help=help_text, description=help_text)
        for name, help_text in COMMANDS.items()
    }
    # Configure only the selected command so top-level help needs no ML imports.
    if argv and argv[0] in parsers:
        selected = argv[0]
        subparser = parsers[selected]
        if selected == "build":
            from hand_motion._core.data.build_cli import add_arguments as build_arguments

            build_arguments(subparser)
        elif selected == "report":
            subparser.add_argument("results", type=Path, help="evaluation directory")
            subparser.add_argument(
                "--reference", type=Path, help="reference evaluation on the same recordings"
            )
            subparser.add_argument(
                "--subset", choices=("detected", "common", "gaps"), default="detected"
            )
            subparser.add_argument(
                "--output", type=Path, help="destination for the HTML and figures"
            )
        else:
            add_arguments(subparser, selected)
    args = parser.parse_args(argv)
    if args.command == "build":
        from hand_motion._core.data.build_cli import run

        run(args, parsers["build"])
    elif args.command == "report":
        from hand_motion._core.evaluation.report import render_report

        print(
            render_report(
                args.results, subset=args.subset, reference=args.reference, output=args.output
            )
        )
    else:
        run_study(args, parsers[args.command])


def run_study(args, parser):
    from hand_motion._core.data import load_recordings

    work = Config().work_dir / "study"
    if args.command == "annotate":
        from hand_motion._core.data.visibility import annotate_sequences, occlusion_previews

        output = args.output or work / "occlusion"
        annotate_sequences(args.sequences, Config(), output)
        print(occlusion_previews(args.sequences, Config(), output / "previews"))
        return
    if args.config:
        import yaml

        config = MotionConfig(**(yaml.safe_load(args.config.read_text()) or {}))
    else:
        config = MotionConfig()
    if args.command == "tune":
        from hand_motion._core.evaluation.tuning import fit_rotation_calibration, tune

        output = args.output or work / "tuning"
        calibration = output / "calibration.json"
        if args.fit_calibration_only or not calibration.exists():
            fit_rotation_calibration(
                load_recordings(args.sequences, ("train",)), calibration, config.min_detections
            )
            print(f"Training-only constant-rotation control: {calibration}")
        if not args.fit_calibration_only:
            methods = args.methods or ("savgol", "one_euro", "structured_init")
            tune(load_recordings(args.sequences, ("val",)), config, output, args.trials, methods)
        return

    from hand_motion._core.refinement.motion import METHODS

    parameters = args.parameters or work / "tuning/parameters.json"
    if args.parameters is not None and not parameters.is_file():
        parser.error(f"parameter file does not exist: {parameters}")
    selected = json.loads(parameters.read_text()) if parameters.is_file() else {}
    if not isinstance(selected, dict) or (args.parameters is not None and not selected):
        parser.error(f"expected saved method settings in {parameters}")
    if not selected:
        print("Using untuned base stabilizer defaults.")
    configs = {
        method: MotionConfig(**selected.get(
            method, selected.get("structured_init", selected.get("stabilized", asdict(config)))
        ))
        for method in METHODS
    }
    if args.command == "train":
        from hand_motion._core.refinement.pipeline import train_pipeline

        train_pipeline(
            load_recordings(args.sequences, ("train",)),
            load_recordings(args.sequences, ("val",)),
            configs["structured_init"],
            NeuralConfig(
                epochs=args.epochs,
                batch=args.batch,
            ),
            args.output or args.neural_dir,
            parameters,
        )
        return

    from hand_motion._core.refinement.pipeline import STUDY_METHODS, verify_policy

    methods = args.methods or (["refined"] if args.command == "refine" else list(STUDY_METHODS))
    checkpoints = {
        **{
            m: args.neural_dir / "policy.json"
            for m in ("orientation_refined", "wrist_refined", "refined")
        },
        "const_rot_control": parameters.parent / "calibration.json",
    }
    if "const_rot_control" in methods and not checkpoints["const_rot_control"].is_file() and args.methods is None:
        methods.remove("const_rot_control")
        print("Fixed rotation unavailable. Use tune --fit-calibration-only to fit it.")
    for method in methods:
        if method in checkpoints and not checkpoints[method].is_file():
            parser.error(f"{method} requires {checkpoints[method]}")

    if any(m in methods for m in ("orientation_refined", "wrist_refined", "refined")):
        policy = verify_policy(
            args.neural_dir / "policy.json",
            runtime_only=True,
            parameters_path=parameters,
        )
        if args.split == "test" and policy["test_subject"] != "s06":
            parser.error("pipeline has a different held-out subject")
    source = args.sequences
    if source.is_dir() and args.sequence:
        candidate = source / f"{args.sequence}.npz"
        if candidate.is_file():
            source = candidate
    split = None if args.split == "all" else (args.split,)
    records = load_recordings(source, split)
    if args.sequence:
        records = [r for r in records if r.key == args.sequence]
        if not records:
            parser.error("sequence is absent from the selected split")

    if args.command == "evaluate":
        from hand_motion._core.evaluation.evaluate import summarize_outputs

        summarize_outputs(records, configs, args.output or work / "eval", methods, checkpoints)
    elif args.command == "refine":
        from hand_motion._core.refinement.export import export

        output = args.output or work / "refined"
        for recording in records:
            for method in methods:
                print(
                    export(
                        recording, configs[method], output / method, method, checkpoints.get(method)
                    )
                )
    else:
        from hand_motion._core.evaluation.visualization import compare_recording

        for path in compare_recording(
            records[0], configs, methods, checkpoints, args.output or work / "visualisation"
        ):
            print(path)


if __name__ == "__main__":
    main()
