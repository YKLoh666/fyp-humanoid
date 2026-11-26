from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from simulation.search_oakink_bottle_grasps import (
    CSV_COLUMNS,
    Q_REF_COLUMNS,
    export_best,
    find_grasps,
    rank_successes,
)


def _row(path: str, success: bool, torque: float, tracking: float) -> dict[str, str]:
    row = {column: "" for column in CSV_COLUMNS}
    row.update(
        path=path,
        status="simulated",
        success=str(success),
        torque_saturation=str(torque),
        mean_tracking_error=str(tracking),
        retarget_loss="0.0001",
    )
    for index, column in enumerate(Q_REF_COLUMNS):
        row[column] = str(0.01 * index)
    return row


class SearchOakInkBottleGraspsTests(unittest.TestCase):
    def test_grasp_order_is_fixed_and_limit_is_a_prefix(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ("a", "b", "c", "d", "e"):
                (root / name).mkdir()
                (root / name / "hand_param.pkl").write_bytes(b"")
            everything = find_grasps([root], None, seed=0)
            self.assertEqual(len(everything), 5)
            self.assertEqual(everything, find_grasps([root], None, seed=0))
            self.assertEqual(find_grasps([root], 3, seed=0), everything[:3])

    def test_ranking_prefers_low_torque_and_tracking_error(self) -> None:
        rows = [
            _row("saturated", True, 0.95, 0.90),
            _row("failed", False, 0.10, 0.05),
            _row("comfortable", True, 0.30, 0.10),
        ]
        ranked = rank_successes(rows)
        self.assertEqual([row["path"] for row in ranked], ["comfortable", "saturated"])

    def test_export_writes_a_sequence_the_evaluator_can_load(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            export_best([_row("comfortable", True, 0.3, 0.1)], 1, Path(directory))
            q_ref = np.load(Path(directory) / "best_01" / "q_ref_sequence.npy")
            self.assertEqual(q_ref.shape, (1, 16))
            np.testing.assert_allclose(q_ref[0], 0.01 * np.arange(16), atol=1e-6)
            self.assertEqual(np.load(Path(directory) / "best_01" / "retarget_losses.npy").shape, (1,))


if __name__ == "__main__":
    unittest.main()
