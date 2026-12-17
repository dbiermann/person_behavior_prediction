"""Behaviour head on a frozen DEIMv2 detector (default: DEIMv2-S, DINOv3 ViT-Tiny backbone).

Features: the HybridEncoder outputs (3 x 192 channels for S, strides 8 / 16 / 32) that DEIMv2's
decoder reads. Input: RGB in [0, 1] resized (stretched) to 640 x 640, then ImageNet mean/std
normalisation (done here in extract_features), as in DEIMv2's tools/inference/torch_inf.py.

Weights: the official checkpoints on the Hugging Face Hub (Intellindust/DEIMv2_*_COCO), cached in
~/.cache/huggingface. They are loaded with DEIMv2's own code (models/DEIMv2, cloned by
scripts/setup.sh), following the repo's hf_models.ipynb; transformers has no converted DINOv3 ones.
"""

import os
from pathlib import Path

import torch
from torch import nn

from ._repo_import import repo_imports
from .behavior_module import BehaviorModule
from .deim_behavior import detr_person_detections

MODELS_DIR = Path(os.environ.get("MODELS_DIR", "/workspace/models"))
DEIMV2_DIR = MODELS_DIR / "DEIMv2"
DEIMV2_HF_REPOS = {
    "s": "Intellindust/DEIMv2_DINOv3_S_COCO",
    "m": "Intellindust/DEIMv2_DINOv3_M_COCO",
    "l": "Intellindust/DEIMv2_DINOv3_L_COCO",
    "x": "Intellindust/DEIMv2_DINOv3_X_COCO",
}
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def load_deimv2(size: str = "s", with_decoder: bool = True):
    """Builds DEIMv2-DINOv3-<size> and loads its COCO weights from the Hugging Face Hub."""
    with repo_imports(DEIMV2_DIR):  # DEIMv2's `engine` package, isolated from DEIM's
        from engine.backbone import DINOv3STAs
        from engine.deim import DEIMTransformer, HybridEncoder
        from huggingface_hub import PyTorchModelHubMixin

        class DEIMv2(nn.Module, PyTorchModelHubMixin):  # as in DEIMv2's hf_models.ipynb
            def __init__(self, config):
                super().__init__()
                self.backbone = DINOv3STAs(**config["DINOv3STAs"])
                self.encoder = HybridEncoder(**config["HybridEncoder"])
                self.decoder = DEIMTransformer(**config["DEIMTransformer"])

        model = DEIMv2.from_pretrained(DEIMV2_HF_REPOS[size])  # strict: every key must match
    if not with_decoder:
        del model.decoder  # only backbone + encoder are needed for features
    return model.eval()


class Deimv2BehaviorModule(BehaviorModule):
    resize_mode = "stretch"  # how JAADDataModule should resize frames for this detector

    def __init__(self, size: str = "s", input_size: int = 640, **kwargs):
        super().__init__(**kwargs)
        self.save_hyperparameters()
        assert input_size == 640, "DEIMv2's encoder positional embedding is fixed to 640 x 640"
        self.backbone = load_deimv2(size)  # with decoder: it produces the person detections
        self._freeze_backbone()
        self.feature_strides = [8, 16, 32]
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1), persistent=False)

        with torch.no_grad():
            feats = self.extract_features(torch.zeros(1, 3, input_size, input_size))
        self.feature_channels = [f.shape[1] for f in feats]
        self._build_head()

    def detect_persons(self, feats):
        return detr_person_detections(self.backbone.decoder(feats), self.hparams.input_size)

    def extract_features(self, images):
        x = (images - self.mean) / self.std
        return self.backbone.encoder(self.backbone.backbone(x))
