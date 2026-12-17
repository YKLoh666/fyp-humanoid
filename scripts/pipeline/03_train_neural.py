"""Train small residual models from frozen WiLoR sequences; no RGB network training."""

from hand_motion._core.cli import main

if __name__ == "__main__":
    main(command="train")
