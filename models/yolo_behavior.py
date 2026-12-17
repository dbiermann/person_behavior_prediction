"""Behaviour head on a frozen YOLO26 (Ultralytics) detector.

Features: the three neck outputs (strides 8 / 16 / 32) that YOLO's Detect head reads,
i.e. layers 16, 19 and 22 in yolo26s. Input: RGB in [0, 1], letterboxed to 640 x 640.

Person detections (for evaluation on detector boxes): YOLO26's NMS-free one-to-one head
(``end2end``), the top MAX_DET boxes per image, class 0 (COCO "person").
"""

import os
from pathlib import Path

import torch

from .behavior_module import BehaviorModule

MODELS_DIR = Path(os.environ.get("MODELS_DIR", "/workspace/models"))
PERSON = 0  # COCO class index
MAX_DET = 300


class YoloBehaviorModule(BehaviorModule):
    resize_mode = "letterbox"  # how JAADDataModule should resize frames for this detector

    def __init__(self, weights: str = str(MODELS_DIR / "pretrained" / "yolo26s.pt"),
                 input_size: int = 640, **kwargs):
        super().__init__(**kwargs)
        self.save_hyperparameters()
        from ultralytics import YOLO

        det = YOLO(weights).model  # ultralytics DetectionModel
        # Use YOLO26's NMS-free one-to-one head; Ultralytics' predictor otherwise defaults to the
        # one-to-many head + NMS. Output: (B, MAX_DET, 6) = x1 y1 x2 y2 score class.
        det.end2end = True
        det.model[-1].max_det = MAX_DET
        self.backbone = det
        self._layers = list(det.model)
        self._save = set(det.save)
        self._detect_from = list(self._layers[-1].f)  # e.g. [16, 19, 22]
        self.feature_strides = [int(s) for s in det.stride]
        self._freeze_backbone()

        with torch.no_grad():
            feats = self.extract_features(torch.zeros(1, 3, input_size, input_size))
        self.feature_channels = [f.shape[1] for f in feats]
        self._build_head()

    def extract_features(self, images):
        """Runs every layer except Detect, as DetectionModel._predict_once does."""
        y, x = [], images
        for m in self._layers[:-1]:
            if m.f != -1:
                x = y[m.f] if isinstance(m.f, int) else [x if j == -1 else y[j] for j in m.f]
            x = m(x)
            y.append(x if m.i in self._save else None)
        return [y[i] for i in self._detect_from]

    def detect_persons(self, feats):
        out = self._layers[-1](list(feats))
        out = out[0] if isinstance(out, tuple) else out  # eval mode: (predictions, raw outputs)
        return [o[o[:, 5] == PERSON][:, :5] for o in out]
