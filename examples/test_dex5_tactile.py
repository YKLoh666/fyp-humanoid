from __future__ import annotations

"""Run OakInk -> MANO -> Dex5 -> MuJoCo -> tactile logging without RL.

Example:

    python -m examples.test_dex5_tactile \
        --oakink-hand "D:\\OakInk\\hand_param.pkl" \
        --mano-root "D:\\MANO" \
        --viewer

All grasp-simulation arguments accepted by
`simulation.oakink_dex5_grasp_eval` are available. Tactile output defaults to
`output/oakink_dex5_tactile` and can be changed with
`--tactile-output-dir`.
"""

import sys
from pathlib import Path


if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from simulation.oakink_dex5_grasp_eval import main


if __name__ == "__main__":
    raise SystemExit(main(force_tactile=True))