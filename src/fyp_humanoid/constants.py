"""Shared constants. Joint order everywhere: OpenPose-21
(0 wrist, 1-4 thumb, 5-8 index, 9-12 middle, 13-16 ring, 17-20 pinky)."""

SIDES = ("left", "right")
N_JOINTS = 21
WRIST, THUMB_TIP, INDEX_TIP = 0, 4, 8
FINGERTIPS = (4, 8, 12, 16, 20)
IMG_W, IMG_H = 840, 600            # ARCTIC ego images after the 0.3 resize

BONE_PARENTS = [-1, 0, 1, 2, 3, 0, 5, 6, 7, 0, 9, 10, 11, 0, 13, 14, 15, 0, 17, 18, 19]

# ARCTIC order: 0 wrist | thumb 13-16 | index 1-3,17 | middle 4-6,18 | ring 10-12,19 | pinky 7-9,20
ARCTIC_TO_OPENPOSE = [0, 13, 14, 15, 16, 1, 2, 3, 17, 4, 5, 6, 18, 10, 11, 12, 19, 7, 8, 9, 20]
# MANO fingertip vertices (thumb..pinky). Verified in the pilot: GT built with these matches ARCTIC's stored joints.
TIP_VERTEX_IDS = [744, 320, 443, 554, 671]
