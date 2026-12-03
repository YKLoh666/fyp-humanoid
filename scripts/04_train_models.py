"""Optuna-tune learned models, freeze parameters, then retrain each selected model."""

from fyp_humanoid.cli import main

if __name__ == "__main__":
    main(command="tune")
