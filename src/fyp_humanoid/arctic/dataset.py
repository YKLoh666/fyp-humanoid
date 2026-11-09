from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..core import HANDS
from ..detection import HandDetection
from ..normalization import PalmFrameNormalizer
from ..sequence import HandSequence
from .coordinates import (  # noqa: F401
    CROP_SIZE,
    EGO_SCALE,
    crop_box,
    crop_to_full,
    full_to_crop,
    gt_frame,
    image_number,
    ioi_offset,
    map_points,
)
from .core import MANO_TO_OPENPOSE
from .diagnostics import find_array, joint_order_report
from .images import ImageSequence
from .paths import ImageName, ResolvedImage, parse_imgname, resolve_frame

ARCTIC_FPS = 30.0

# --------------------------------------------------------------------------- dataset / sequence
class ArcticDataset:
    """One ARCTIC split and one image view.

    prefer: which image variant to use when both exist ('cropped' or 'full'). Whether 2D points are mapped to
    crop or full coordinates is decided per frame from the file actually resolved, so points and pixels cannot
    silently disagree.
    joint_perm: source-joint order -> OpenPose order (see MANO_TO_OPENPOSE).
    """

    def __init__(self, root, split: str, view: int = 1, prefer: str = "cropped",
                 joint_perm: np.ndarray = MANO_TO_OPENPOSE):
        if prefer not in {"cropped", "full"}:
            raise ValueError("prefer must be 'cropped' or 'full'")
        self.root, self.split_name, self.view, self.prefer = Path(root), split, int(view), prefer
        self.joint_perm = np.asarray(joint_perm)
        raw = np.load(self.root / "splits" / f"{split}.npy", allow_pickle=True)
        self.split = raw.item() if raw.ndim == 0 else raw
        self.data = self.split["data_dict"]
        with open(self.root / "meta" / "misc.json") as f:
            self.misc = json.load(f)
        self._index: dict[str, dict[int, ImageName]] | None = None

    @property
    def sequences(self) -> list[str]:
        return sorted(self.data)

    def sequence(self, name: str) -> ArcticSequence:
        if name not in self.data:
            raise KeyError(f"unknown sequence {name!r}; available: {self.sequences[:5]}")
        return ArcticSequence(self, name)

    def images_of(self, key: str) -> dict[int, ImageName]:
        """{image number: ImageName} for one sequence in this view. The index is built once per dataset."""
        if self._index is None:
            idx: dict[str, dict[int, ImageName]] = {}
            for p in self.split["imgnames"]:
                n = parse_imgname(p)
                if n.view == self.view:
                    idx.setdefault(n.key, {})[n.frame] = n
            self._index = idx
        return self._index.get(key, {})


class ArcticSequence:
    """Annotations and images for one sequence of an ArcticDataset (GT frame indices throughout)."""

    def __init__(self, dataset: ArcticDataset, name: str):
        self.dataset, self.name = dataset, name
        self.subject, self.sequence_name = name.split("/", 1)
        self.data = dataset.data[name]
        self.cam = self.data["cam_coord"]
        self.img2d = self.data["2d"]
        self.offset = ioi_offset(dataset.misc, self.subject)
        self.images = dataset.images_of(name)
        self._joints: dict[str, np.ndarray] = {}

    # ---- sizes and validity
    @property
    def frame_count(self) -> int:
        return np.asarray(self.cam["joints.right"]).shape[0]

    def valid_mask(self, hand: str) -> np.ndarray:
        """(T,) bool: GT flag of `hand` in this view for every GT frame."""
        self._check_hand(hand)
        key = "is_valid" if hand == "right" else f"{hand}_valid"
        return np.asarray(find_array(self.data, key))[:, self.dataset.view].astype(bool)

    def valid(self, frame_gt: int, hand: str = "right") -> bool:
        return bool(self.valid_mask(hand)[frame_gt])

    @staticmethod
    def _check_hand(hand: str):
        if hand not in HANDS:
            raise ValueError("hand must be 'left' or 'right'")

    # ---- images
    def image(self, frame_gt: int) -> ResolvedImage:
        try:
            name = self.images[image_number(frame_gt, self.offset)]
        except KeyError as e:
            raise KeyError(f"no image for GT frame {frame_gt} in {self.name}, view {self.dataset.view}") from e
        return resolve_frame(name.raw, self.dataset.root, prefer=self.dataset.prefer)

    def available_frames(self) -> list[int]:
        """GT frames that have an image entry in this view and a file on disk."""
        out = []
        for f in range(self.frame_count):
            n = self.images.get(image_number(f, self.offset))
            if n is not None and resolve_frame(n.raw, self.dataset.root, self.dataset.prefer).path.exists():
                out.append(f)
        return out

    def image_sequence(self, frames=None, **kwargs) -> ImageSequence:
        """Frames for the given GT indices (default: every available frame), in that order.
        All files must be the same variant (all crops or all full-resolution)."""
        frames = self.available_frames() if frames is None else [int(f) for f in frames]
        if not frames:
            raise ValueError(f"no frames available for {self.name}, view {self.dataset.view}")
        resolved = [self.image(f) for f in frames]
        missing = [f for f, r in zip(frames, resolved) if not r.path.exists()]
        if missing:
            raise FileNotFoundError(f"{len(missing)} image files missing, first GT frames: {missing[:5]}")
        kinds = {r.cropped for r in resolved}
        if len(kinds) > 1:
            raise ValueError("mix of cropped and full-resolution files; set prefer= or download one variant")
        return ImageSequence([r.path for r in resolved], label=self.name, frame_ids=frames,
                             cropped=kinds.pop(), **kwargs)

    # ---- geometry
    def bbox(self, frame_gt: int) -> np.ndarray:
        """Stored (cx, cy, scale) in full-resolution pixels. Check with describe() whether it is per hand or per view."""
        return np.asarray(self.data["bbox"])[frame_gt, self.dataset.view]

    def image_scale(self, frame_gt: int, cropped: bool | None = None) -> float:
        """Image pixels per full-resolution pixel for this frame. A focal length or offset measured in
        full-resolution pixels must be multiplied by this to be valid in the image you actually use."""
        if cropped is None:
            cropped = self.image(frame_gt).cropped
        if not cropped:
            return 1.0
        return EGO_SCALE if self.dataset.view == 0 else CROP_SIZE / crop_box(self.bbox(frame_gt))[2]

    def _raw_joints(self, hand: str) -> np.ndarray:
        arr = np.asarray(self.cam[f"joints.{hand}"], dtype=np.float64)
        if arr.ndim == 4:                                   # (T, views, 21, 3)
            arr = arr[:, self.dataset.view]
        if arr.ndim != 3 or arr.shape[1:] != (21, 3):
            raise ValueError(f"cam_coord['joints.{hand}'] has shape {arr.shape}; expected (T,21,3) or (T,V,21,3). "
                             f"Inspect with describe(seq.cam).")
        return arr

    def joints_cam(self, hand: str, scale: float = 1.0) -> np.ndarray:
        """(T,21,3) GT joints in the stored camera frame, OpenPose order. `scale` converts to metres
        (1.0 if the data is already metres, 1e-3 if millimetres: see check_joint_order()['units_guess'])."""
        self._check_hand(hand)
        if hand not in self._joints:
            self._joints[hand] = self._raw_joints(hand)[:, self.dataset.joint_perm]
        return self._joints[hand] * scale

    def points(self, frame_gt: int, hand: str = "right", cropped: bool | None = None) -> np.ndarray:
        """(21,2) GT 2D joints, OpenPose order, in the pixel space of the image used for this frame.
        cropped=None follows the file actually resolved; pass True/False to force a space."""
        self._check_hand(hand)
        if cropped is None:
            cropped = self.image(frame_gt).cropped
        pts = np.asarray(self.img2d[f"joints.{hand}"])[frame_gt, self.dataset.view]
        pts = np.asarray(pts, dtype=np.float64)[self.dataset.joint_perm]
        return map_points(pts, self.bbox(frame_gt), cropped=cropped, view=self.dataset.view)

    def hand_box(self, frame_gt: int, cropped: bool) -> np.ndarray:
        """(4,) x1,y1,x2,y2 of the stored box in the image space used. For crops this is the whole crop."""
        x0, y0, side = crop_box(self.bbox(frame_gt))
        corners = np.array([[x0, y0], [x0 + side, y0 + side]])
        return map_points(corners, self.bbox(frame_gt), cropped=cropped, view=self.dataset.view).reshape(4)

    # ---- GT as a HandSequence
    def gt_sequence(self, frames=None, hands=HANDS, cropped: bool | None = None, size=None,
                    scale: float = 1.0) -> HandSequence:
        """GT as a HandSequence (backend 'arctic_gt'), index-aligned with image_sequence(frames).

        kp = GT joints in the camera frame (metres if scale is right), kp2d in the image space used,
        det_conf = 1. Invalid hands are left out, as undetected hands are in a model's output.
        `size` = (width, height) of the images; taken from image_sequence() when omitted."""
        frames = self.available_frames() if frames is None else [int(f) for f in frames]
        if cropped is None or size is None:
            imgs = self.image_sequence(frames)
            cropped = imgs.cropped if cropped is None else cropped
            size = (imgs.width, imgs.height) if size is None else size
        valid = {h: self.valid_mask(h) for h in hands}
        out = []
        for f in frames:
            d = {}
            for h in hands:
                if valid[h][f]:
                    d[h] = HandDetection(side=h, kp=(self.joints_cam(h, scale)[f]).astype(np.float32),
                                         det_conf=1.0, bbox=self.hand_box(f, cropped).astype(np.float32),
                                         kp2d=self.points(f, h, cropped).astype(np.float32))
            out.append(d)
        return HandSequence("arctic_gt", ARCTIC_FPS, tuple(size), out,
                            meta={"sequence": self.name, "view": self.dataset.view, "cropped": bool(cropped),
                                  "frames": frames, "joint_order": "openpose", "scale_to_metres": scale})

    def check_joint_order(self, hand: str = "right") -> dict:
        """joint_order_report on this sequence's raw joints with the dataset's permutation."""
        raw = self._raw_joints(hand)
        valid = self.valid_mask(hand)
        return joint_order_report(raw[valid] if valid.any() else raw, self.dataset.joint_perm)


def gt_kp_local(gt: HandSequence, normalizer=None) -> dict[str, np.ndarray]:
    """GT -> {side: (T,21,3)} kp_local, through the same normalizer path a model's output takes.
    Default is PalmFrameNormalizer (needs only keypoints, which GT has)."""
    normalizer = (normalizer or PalmFrameNormalizer()).fit(gt)
    return normalizer.transform_sequence(gt)
