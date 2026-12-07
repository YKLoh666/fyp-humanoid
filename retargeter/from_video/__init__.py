"""From a video's hand estimate (hand_motion, origin/refactored) to the retargeter's input.

``world``: camera coordinates to the world frame (z up, metres) the retargeter and the scene use.
``clean``: fill short gaps of an estimate and mark the frames it cannot be trusted in.

See ``docs/HAND_MOTION_INTEGRATION.md``.
"""
