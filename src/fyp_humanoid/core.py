from __future__ import annotations

import numpy as np

# --------------------------------------------------------------------------- constants
# MCP = metacarpophalangeal joint, the knuckle
WRIST, INDEX_MCP, MIDDLE_MCP, RING_MCP, PINKY_MCP = 0, 5, 9, 13, 17
HANDS = ("left", "right")
BONES = [(0, 1), (1, 2), (2, 3), (3, 4),
         (0, 5), (5, 6), (6, 7), (7, 8),
         (0, 9), (9, 10), (10, 11), (11, 12),
         (0, 13), (13, 14), (14, 15), (15, 16),
         (0, 17), (17, 18), (18, 19), (19, 20)]


def palm_axes(P: np.ndarray) -> np.ndarray:
    """Palm frame of a wrist-centred hand P (21,3).
    Columns are the interface x, y, z axes, written in the axes P is expressed in."""
    y = P[MIDDLE_MCP]
    y_norm = np.linalg.norm(y) 
    if y_norm == 0:
        raise ValueError("cannot construct palm frame: middle MCP overlaps the wrist")
    y = y / y_norm
    x = P[INDEX_MCP] - P[PINKY_MCP]
    
    # since x is not perpendicular to y, we remove the y component from x to get the x axis
    # (x dot y) is scalar projection of x onto y, multiply by y to get the y component vector for subtraction
    x = x - y * (x @ y) 
    x_norm = np.linalg.norm(x)
    if x_norm == 0:
        raise ValueError("cannot construct palm frame: index and pinky MCPs are collinear")
    x = x / x_norm
    
    # z is the cross product of x and y, which is guaranteed to be perpendicular to both
    z = np.cross(x, y)

    # Final shape is (3,3) where columns are the x, y, z axes of the palm frame,
    # the rotation matrix from palm frame to original frame
    return np.stack([x, y, z], axis=1)


def bone_lengths(J: np.ndarray) -> np.ndarray:
    a, b = np.array(BONES).T
    return np.linalg.norm(J[..., b, :] - J[..., a, :], axis=-1)
