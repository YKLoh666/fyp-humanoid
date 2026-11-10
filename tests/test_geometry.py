import numpy as np
import pytest

from fyp_humanoid.core import bone_lengths, palm_axes


def hand_points():
    points = np.zeros((21, 3), dtype=np.float64)
    points[5] = [1.0, 0.0, 0.0]
    points[9] = [0.0, 1.0, 0.0]
    points[17] = [-1.0, 0.0, 0.0]
    return points


def test_palm_axes_are_orthonormal():
    axes = palm_axes(hand_points())

    np.testing.assert_allclose(axes.T @ axes, np.eye(3))
    np.testing.assert_allclose(np.linalg.det(axes), 1.0)


def test_palm_axes_reject_middle_mcp_at_wrist():
    points = hand_points()
    points[9] = 0.0

    with pytest.raises(ValueError, match="middle MCP"):
        palm_axes(points)


def test_palm_axes_reject_collinear_index_and_pinky_mcps():
    points = hand_points()
    points[17] = points[5]

    with pytest.raises(ValueError, match="index and pinky"):
        palm_axes(points)


def test_bone_lengths_are_computed_for_each_bone():
    points = hand_points()

    lengths = bone_lengths(points)

    assert lengths.shape == (20,)
    np.testing.assert_allclose(lengths[4], 1.0)
