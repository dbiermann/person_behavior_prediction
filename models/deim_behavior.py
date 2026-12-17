"""Behaviour head on a frozen DEIM (D-FINE, HGNetv2 backbone) detector.

Features: the HybridEncoder outputs (3 x 256 channels, strides 8 / 16 / 32) that DEIM's
transformer decoder reads. Input: RGB in [0, 1] resized (stretched) to 640 x 640 without mean/std
normalisation, as in DEIM's tools/inference/torch_inf.py. The encoder's positional embedding is
fixed to eval_spatial_size (640 x 640), so the input size must stay 640.

Checkpoint: DEIM-D-FINE-S COCO from the DEIM README, in models/pretrained/; downloaded with gdown
if missing.
"""

import os
from pathlib import Path

import torch
from torchvision.ops import box_convert

from ._repo_import import repo_imports
from .behavior_module import BehaviorModule

MODELS_DIR = Path(os.environ.get("MODELS_DIR", "/workspace/models"))
PERSON = 0  # COCO class index in DEIM's 80 outputs (its post-processor maps it to COCO id 1)
DEIM_DIR = MODELS_DIR / "DEIM"
# Google Drive ids of the official COCO checkpoints (DEIM README, DEIM-D-FINE table).
DEIM_CHECKPOINTS = {
    "n": "1ZPEhiU9nhW4M5jLnYOFwTSLQC1Ugf62e",
    "s": "1tB8gVJNrfb6dhFvoHJECKOF5VpkthhfC",
    "m": "18Lj2a6UN6k_n_UzqnJyiaiLGpDzQQit8",
    "l": "1PIRf02XkrA2xAD3wEiKE2FaamZgSGTAr",
    "x": "1dPtbgtGgq1Oa7k_LgH1GXPelg1IVeu0j",
}


def ensure_deim_checkpoint(size: str) -> Path:
    path = MODELS_DIR / "pretrained" / f"deim_dfine_hgnetv2_{size}_coco.pth"
    if not path.exists():
        import gdown

        path.parent.mkdir(parents=True, exist_ok=True)
        gdown.download(id=DEIM_CHECKPOINTS[size], output=str(path))
    return path


def load_deim(size: str = "s"):
    """Builds DEIM-D-FINE-<size> from its config and loads the COCO weights (deploy mode)."""
    ckpt = torch.load(ensure_deim_checkpoint(size), map_location="cpu", weights_only=False)
    state = ckpt["ema"]["module"] if "ema" in ckpt else ckpt["model"]
    with repo_imports(DEIM_DIR):  # DEIM's `engine` package, isolated from DEIMv2's
        from engine.core import YAMLConfig

        cfg = YAMLConfig(str(DEIM_DIR / "configs" / "deim_dfine" / f"deim_hgnetv2_{size}_coco.yml"))
        cfg.yaml_cfg["HGNetv2"]["pretrained"] = False  # full detector weights are loaded below
        model = cfg.model
        model.load_state_dict(state)
        return model.deploy()


def detr_person_detections(outputs, input_size):
    """DEIM / DEIMv2 decoder output -> per image (Q, 5): x1 y1 x2 y2 person-score in input pixels.

    The decoder's queries are one-to-one (no NMS needed); scores are per-class sigmoids, as in
    DEIM's PostProcessor with use_focal_loss. Boxes are normalised cx cy w h of the square input.
    """
    scores = outputs["pred_logits"][..., PERSON].sigmoid()
    boxes = box_convert(outputs["pred_boxes"], "cxcywh", "xyxy") * input_size
    return [torch.cat([b, s[:, None]], dim=1) for b, s in zip(boxes, scores)]


class DeimBehaviorModule(BehaviorModule):
    resize_mode = "stretch"  # how JAADDataModule should resize frames for this detector

    def __init__(self, size: str = "s", input_size: int = 640, **kwargs):
        super().__init__(**kwargs)
        self.save_hyperparameters()
        assert input_size == 640, "DEIM's encoder positional embedding is fixed to 640 x 640"
        deim = load_deim(size)  # the decoder is kept: it produces the person detections
        self.backbone = deim
        self._freeze_backbone()
        self.feature_strides = [8, 16, 32]

        with torch.no_grad():
            feats = self.extract_features(torch.zeros(1, 3, input_size, input_size))
        self.feature_channels = [f.shape[1] for f in feats]
        self._build_head()

    def detect_persons(self, feats):
        return detr_person_detections(self.backbone.decoder(feats), self.hparams.input_size)

    def extract_features(self, images):
        return self.backbone.encoder(self.backbone.backbone(images))
