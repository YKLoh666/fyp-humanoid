from __future__ import annotations

import sys
import unittest
from unittest.mock import patch

from rl.evaluate_residual import _parse_args


class ResidualEvaluationCliTests(unittest.TestCase):
    def test_no_randomization_override_parses_to_empty_modes(self) -> None:
        argv = [
            "evaluate_residual.py",
            "--experiment-dir",
            "output/rl/example",
            "--controller",
            "both",
            "--seeds",
            "80-81",
            "--randomization",
            "none",
        ]
        with patch.object(sys, "argv", argv):
            args = _parse_args()
        self.assertEqual(args.randomization_modes, ())


if __name__ == "__main__":
    unittest.main()