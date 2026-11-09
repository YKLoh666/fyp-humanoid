from __future__ import annotations

import os

import numpy as np

from ..core import WRIST
from ..detection import HandDetection
from .base import HandBackend


class MediaPipeBackend(HandBackend):
    """MediaPipe HandLandmarker (tasks API).

    kp: world landmarks (metres), re-rooted on the wrist (kp - kp[0]). They keep the camera
        orientation of the hand, so normalisation needs PalmFrameNormalizer. MediaPipe's landmark
        order already matches ours.
    det_conf: the handedness SCORE (confidence in the left/right label). The tasks API exposes
        no per-hand detection score, and this is not the same quantity as WiLoR's YOLO box
        score, so confidence-vs-error comparisons across the two models are not like-for-like.
    bbox: min/max of the 2D landmarks, in pixels (not clipped to the image).
    Handedness: the Tasks API reports the subject's left/right hands. Video(mirrored=True)
        un-mirrors frames before they reach this backend, so no additional label swap is needed.
    running_mode: "video" uses the tracker (temporal smoothing, one detection then tracking);
        "image" detects every frame independently. Run both to separate tracking effects.
    """
    name = "mediapipe"
    SWAP_HANDEDNESS = False
    MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
                 "hand_landmarker/float16/1/hand_landmarker.task")

    def __init__(self, model_path="hand_landmarker.task", running_mode="video", num_hands=2,
                 min_detection_conf=0.1, min_presence_conf=0.1, min_tracking_conf=0.5,
                 _landmarker_factory=None):
        """Detection/presence thresholds are deliberately low, like WiLoR's hand_conf, so weak
        detections are kept and can be filtered later on det_conf."""
        if running_mode not in ("video", "image"):
            raise ValueError("running_mode must be 'video' or 'image'")
        self.model_path, self.running_mode, self.num_hands = model_path, running_mode, num_hands
        self.min_detection_conf = min_detection_conf
        self.min_presence_conf = min_presence_conf
        self.min_tracking_conf = min_tracking_conf
        self._factory = _landmarker_factory          # tests inject a fake landmarker here
        self._lm = None
        self._frame_i, self._dt_ms, self._last_ts = 0, 33.3, -1

    @classmethod
    def download_model(cls, path="hand_landmarker.task"):
        import urllib.request
        urllib.request.urlretrieve(cls.MODEL_URL, path)
        return path

    def _create_landmarker(self):
        if self._factory is not None:
            return self._factory()
        if not os.path.exists(self.model_path):
            raise FileNotFoundError(f"{self.model_path} not found. Run "
                                    f"MediaPipeBackend.download_model('{self.model_path}') "
                                    f"(or get it from the MediaPipe docs).")
        from mediapipe.tasks.python import BaseOptions, vision
        mode = vision.RunningMode.VIDEO if self.running_mode == "video" else vision.RunningMode.IMAGE
        return vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=self.model_path), running_mode=mode,
            num_hands=self.num_hands, min_hand_detection_confidence=self.min_detection_conf,
            min_hand_presence_confidence=self.min_presence_conf,
            min_tracking_confidence=self.min_tracking_conf))

    def start(self, fps, size):
        self.finish()
        self._lm = self._create_landmarker()         # fresh tracker and fresh timestamps per video
        self._frame_i, self._dt_ms, self._last_ts = 0, 1000.0 / fps, -1

    def finish(self):
        if self._lm is not None:
            self._lm.close()
            self._lm = None

    def _make_image(self, frame_rgb):
        import mediapipe as mp
        return mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(frame_rgb))

    def detect(self, frame_rgb):
        if self._lm is None:
            raise RuntimeError("call start() first (HandEstimator.run does this)")
        image = self._make_image(frame_rgb)
        if self.running_mode == "video":
            ts = max(round(self._frame_i * self._dt_ms), self._last_ts + 1)  # strictly increasing
            self._frame_i, self._last_ts = self._frame_i + 1, ts
            result = self._lm.detect_for_video(image, ts)
        else:
            result = self._lm.detect(image)
        h, w = frame_rgb.shape[:2]
        return self.result_to_detections(result, w, h, swap=self.SWAP_HANDEDNESS)

    @staticmethod
    def result_to_detections(result, width, height, swap=False) -> list[HandDetection]:
        dets = []
        for lm2d, lm3d, hand in zip(result.hand_landmarks, result.hand_world_landmarks,
                                    result.handedness):
            world = np.array([[p.x, p.y, p.z] for p in lm3d], dtype=np.float32)
            xy = np.array([[p.x * width, p.y * height] for p in lm2d], dtype=np.float32)
            label = hand[0].category_name.lower()
            if swap:
                label = "left" if label == "right" else "right"
            dets.append(HandDetection(
                side=label, kp=world - world[WRIST], det_conf=float(hand[0].score),
                bbox=np.array([*xy.min(axis=0), *xy.max(axis=0)], dtype=np.float32), kp2d=xy))
        return dets

    def default_normalizer(self):
        from ..normalization import PalmFrameNormalizer
        return PalmFrameNormalizer()

    def params(self):
        return {"running_mode": self.running_mode, "num_hands": self.num_hands,
                "min_detection_conf": self.min_detection_conf,
                "min_presence_conf": self.min_presence_conf,
                "min_tracking_conf": self.min_tracking_conf,
                "det_conf_kind": "handedness_score", "handedness_swapped": self.SWAP_HANDEDNESS}
