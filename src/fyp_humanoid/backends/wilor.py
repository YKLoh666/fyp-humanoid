from __future__ import annotations

import numpy as np

from ..detection import WiLoRDetection
from .base import HandBackend


class WiLoRBackend(HandBackend):
    name = "wilor"

    def __init__(self, pipe=None, hand_conf: float = 0.1, device=None, dtype=None):
        """hand_conf is deliberately low: the pipeline's default (0.3) silently drops weak
        detections that you want to study. Filter on det_conf later in your own code."""
        if pipe is None:
            import torch
            from wilor_mini.pipelines.wilor_hand_pose3d_estimation_pipeline import (
                WiLorHandPose3dEstimationPipeline,
            )
            device = device or (torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))
            pipe = WiLorHandPose3dEstimationPipeline(device=device, dtype=dtype or torch.float32,
                                                     verbose=False)
        self.pipe = pipe
        self.hand_conf = hand_conf

    def detect(self, frame_rgb):
        det = self.pipe.hand_detector(frame_rgb, conf=self.hand_conf, verbose=False)[0]
        if len(det.boxes) == 0:
            return []
        data = det.boxes.data.cpu().numpy()                    # (N,6): x1,y1,x2,y2,conf,cls
        outs = self.pipe.predict_with_bboxes(frame_rgb, data[:, :4], data[:, 5])
        dets = []
        for out, row in zip(outs, data):
            p = out["wilor_preds"]
            dets.append(WiLoRDetection(
                side="right" if float(row[5]) == 1.0 else "left",
                kp=np.asarray(p["pred_keypoints_3d"][0], dtype=np.float32),
                det_conf=float(row[4]),
                bbox=np.asarray(row[:4], dtype=np.float32),
                kp2d=np.asarray(p["pred_keypoints_2d"][0], dtype=np.float32).reshape(21, 2),
                betas=np.asarray(p["betas"][0], dtype=np.float32),
                global_orient=np.asarray(p["global_orient"][0], dtype=np.float32).reshape(3),
                hand_pose=np.asarray(p["hand_pose"][0], dtype=np.float32),
                cam_t=np.asarray(p["pred_cam_t_full"][0], dtype=np.float32),
                focal=float(p["scaled_focal_length"]),
            ))
        return dets

    def default_normalizer(self):
        from ..normalization import WiLoRNormalizer
        return WiLoRNormalizer()

    def params(self):
        return {"hand_conf": self.hand_conf, "det_conf_kind": "yolo_box_score"}
