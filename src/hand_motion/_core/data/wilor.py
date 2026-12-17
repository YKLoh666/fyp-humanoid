"""WiLoR-mini inference with caching helpers. Heavy imports (cv2, wilor_mini) are lazy."""
import itertools
from collections import deque
from concurrent.futures import ThreadPoolExecutor

import numpy as np


def get_device():
    import torch
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class LazyPipe:
    """Loads WiLoR only when something actually needs inference."""

    def __init__(self, dtype="float32"):
        self.dtype, self._pipe = dtype, None

    def get(self):
        if self._pipe is None:
            import torch
            from wilor_mini.pipelines.wilor_hand_pose3d_estimation_pipeline import (
                WiLorHandPose3dEstimationPipeline,
            )
            self._pipe = WiLorHandPose3dEstimationPipeline(
                device=get_device(), dtype=getattr(torch, self.dtype), verbose=False)
        return self._pipe


def read_rgb(path):
    import cv2
    return cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)


def iter_frames(paths, prefetch=16):
    """Yield RGB frames in order; a thread reads ahead so the GPU is not waiting on disk."""
    with ThreadPoolExecutor(2) as ex:
        it, futs = iter(paths), deque()
        for p in itertools.islice(it, prefetch):
            futs.append(ex.submit(read_rgb, p))
        while futs:
            f = futs.popleft()
            nxt = next(it, None)
            if nxt is not None:
                futs.append(ex.submit(read_rgb, nxt))
            yield f.result()


def slim(box, hand):
    """Keep only what downstream code needs (small cache, decoupled from the pipeline's output format)."""
    p = hand["wilor_preds"]
    return {"box": np.asarray(box[:4], np.float64), "conf": float(box[4]), "is_right": bool(hand["is_right"]),
            "kp3d": np.asarray(p["pred_keypoints_3d"])[0], "cam": np.asarray(p["pred_cam"]).reshape(3),
            "global_orient": np.asarray(p["global_orient"]), "hand_pose": np.asarray(p["hand_pose"]),
            "betas": np.asarray(p["betas"]) if "betas" in p else None}


def infer_frame(pipe, frame, conf):
    boxes = pipe.hand_detector(frame, conf=conf, verbose=False)[0].boxes.data.cpu().numpy().reshape(-1, 6)
    preds = pipe.predict_with_bboxes(frame, bboxes=boxes[:, :4], is_rights=boxes[:, 5]) if len(boxes) else []
    assert len(preds) == len(boxes), f"{len(boxes)} boxes but {len(preds)} predictions"
    return [slim(b, h) for b, h in zip(boxes, preds)]


def run_wilor_seq(pipe, paths, conf, prefetch=16, pbar=None):
    dets = []
    for frame in iter_frames(paths, prefetch):
        dets.append(infer_frame(pipe, frame, conf))
        if pbar is not None:
            pbar.update(1)
    return dets
