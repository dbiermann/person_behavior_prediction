"""Shared LightningModule: frozen detector backbone + small trainable "looking" head.

For each pedestrian box the head pools the detector's multi-scale feature maps (RoIAlign on the
stride-8/16/32 maps the detection head itself reads) and predicts one binary label:
is the pedestrian looking (at the ego vehicle)? Subclasses only provide the frozen feature extractor
(see yolo_behavior.py, deim_behavior.py).
"""

import lightning as L
import torch
import torch.nn.functional as F
from torch import nn
from torchmetrics import MetricCollection
from torchmetrics.aggregation import SumMetric
from torchmetrics.classification import (
    BinaryAccuracy,
    BinaryAUROC,
    BinaryAveragePrecision,
    BinaryF1Score,
)
from torchvision.ops import box_iou, roi_align


class RoIBehaviorHead(nn.Module):
    """Per-box multi-scale RoIAlign -> one conv -> coarse pooling -> small MLP -> one "looking"
    logit per box.

    Kept deliberately small (~0.2M parameters with the defaults): JAAD's training split has only
    ~320 distinct pedestrians, and a large head memorises them.
    """

    def __init__(self, in_channels, strides, dim=64, roi_size=(12, 6), pool_size=(3, 2),
                 hidden=64, dropout=0.5):
        super().__init__()
        self.strides = list(strides)
        self.roi_size = roi_size
        # 1x1 projections bring every level to the same width (YOLO's levels differ).
        self.proj = nn.ModuleList(nn.Conv2d(c, dim, 1) for c in in_channels)
        n = len(in_channels) * dim
        self.conv = nn.Sequential(
            nn.Conv2d(n, dim, 3, padding=1, bias=False), nn.BatchNorm2d(dim), nn.ReLU(inplace=True),
        )
        # Pool the 12 x 6 RoI grid down to a coarse 3 x 2 grid instead of flattening it: this keeps
        # the rough layout (the top third holds the head, which carries most of the looking signal)
        # with 12x fewer inputs to the MLP.
        self.pool = nn.AdaptiveAvgPool2d(pool_size)
        self.mlp = nn.Sequential(
            nn.Flatten(), nn.Dropout(dropout), nn.Linear(dim * pool_size[0] * pool_size[1], hidden),
            nn.ReLU(inplace=True), nn.Dropout(dropout), nn.Linear(hidden, 1),
        )

    def forward(self, feats, boxes):
        """feats: list of (B, C_l, H_l, W_l); boxes: list of B tensors (K_i, 4) in input pixels."""
        pooled = [
            roi_align(proj(f), boxes, self.roi_size, spatial_scale=1.0 / s,
                      sampling_ratio=2, aligned=True)
            for proj, f, s in zip(self.proj, feats, self.strides)
        ]
        x = self.pool(self.conv(torch.cat(pooled, dim=1)))
        return self.mlp(x).squeeze(1)  # (sum K_i,)


def match_detections(det_boxes, det_scores, gt_boxes, ignore_boxes, iou_threshold=0.5):
    """Greedy one-to-one matching of detections to annotated boxes, highest score first (as in
    COCO evaluation). A detection takes the unmatched annotated box it overlaps most, if that
    IoU >= iou_threshold. Annotated boxes are the labelled pedestrians (gt_boxes, K) followed by the
    other annotated people (ignore_boxes, M); a detection matched to an ignore box is not used.

    Returns a LongTensor (N,): index into gt_boxes for each detection, -1 if unmatched or ignored.
    """
    n, k = len(det_boxes), len(gt_boxes)
    det_to_gt = torch.full((n,), -1, dtype=torch.long)
    targets = torch.cat([gt_boxes, ignore_boxes]).float().cpu()
    if n == 0 or len(targets) == 0:
        return det_to_gt
    iou = box_iou(det_boxes.float().cpu(), targets)
    taken = torch.zeros(len(targets), dtype=torch.bool)
    for d in torch.argsort(det_scores.float().cpu(), descending=True).tolist():
        cand = iou[d].masked_fill(taken, -1.0)
        j = int(cand.argmax())
        if cand[j] >= iou_threshold:
            taken[j] = True
            if j < k:
                det_to_gt[d] = j
    return det_to_gt


class BehaviorModule(L.LightningModule):
    """Base class. Subclasses set ``self.backbone`` (frozen nn.Module), ``feature_channels``,
    ``feature_strides`` and implement
    - ``extract_features(images) -> list[Tensor]``, images float RGB in [0, 1], (B, 3, S, S);
    - ``detect_persons(feats) -> list[Tensor (N_i, 5)]``: the detector's own person boxes from
      those features, x1 y1 x2 y2 score in input pixels (all candidates, unthresholded).

    Training always uses JAAD's annotated boxes. Validation and test use, by default
    (eval_boxes="detected"), the detector's own person boxes: every detection with
    score >= det_score_threshold gets a looking probability from the head and is matched to the
    annotated pedestrians (IoU >= match_iou) to find its label. Logged per stage:
      look_ap, look_auroc, look_f1, look_acc  on detections matched to a labelled pedestrian
      look_ap_e2e, look_auroc_e2e             on all labelled pedestrians; a missed one scores 0
      det_recall                              share of labelled pedestrians that were detected
    With eval_boxes="annotated" the annotated boxes are used and only the look_* metrics are logged.
    """

    feature_channels: list
    feature_strides: list

    def __init__(self, lr=1e-4, weight_decay=0.05, head_dim=64, head_hidden=64, dropout=0.5,
                 roi_size=(12, 6), pool_size=(3, 2), use_pos_weight=True,
                 eval_boxes="detected", det_score_threshold=0.3, match_iou=0.5):
        """weight_decay: AdamW weight decay on the head (see configure_optimizers).
        dropout: dropout before each linear layer of the head (see RoIBehaviorHead).
        eval_boxes: "detected" (detector's own person boxes) or "annotated" (JAAD boxes) for
        validation and test; training always uses the annotated boxes."""
        super().__init__()
        assert eval_boxes in ("detected", "annotated"), eval_boxes
        self.lr, self.weight_decay = lr, weight_decay
        self.use_pos_weight = use_pos_weight
        self.eval_boxes = eval_boxes
        self.det_score_threshold = det_score_threshold
        self.match_iou = match_iou
        self.head_kwargs = {"dim": head_dim, "hidden": head_hidden, "dropout": dropout,
                            "roi_size": tuple(roi_size), "pool_size": tuple(pool_size)}
        self.register_buffer("pos_weight", torch.tensor(1.0))
        self.metrics = nn.ModuleDict({
            stage: MetricCollection({
                "ap": BinaryAveragePrecision(), "auroc": BinaryAUROC(),
                "f1": BinaryF1Score(), "acc": BinaryAccuracy(),
            }, prefix=f"{stage}/look_")
            for stage in ("val", "test")
        })
        self.e2e_metrics = nn.ModuleDict({
            stage: MetricCollection({"ap_e2e": BinaryAveragePrecision(), "auroc_e2e": BinaryAUROC()},
                                    prefix=f"{stage}/look_")
            for stage in ("val", "test")
        })
        self.det_counts = nn.ModuleDict({
            stage: nn.ModuleDict({"found": SumMetric(), "total": SumMetric()})
            for stage in ("val", "test")
        })

    # --- frozen backbone -------------------------------------------------------------------
    def _build_head(self):
        self.head = RoIBehaviorHead(self.feature_channels, self.feature_strides, **self.head_kwargs)

    def _freeze_backbone(self):
        self.backbone.eval()
        for p in self.backbone.parameters():
            p.requires_grad_(False)

    def train(self, mode=True):
        super().train(mode)
        self.backbone.eval()  # keep frozen BatchNorm statistics fixed
        return self

    def extract_features(self, images):
        raise NotImplementedError

    def detect_persons(self, feats):
        raise NotImplementedError

    def on_load_checkpoint(self, checkpoint):
        # Checkpoints from before detector-box evaluation lack parts of the frozen detector
        # (e.g. DEIM's decoder). They are frozen pretrained weights, so take them from the model.
        sd, own = checkpoint["state_dict"], self.state_dict()
        for k in own:
            if k.startswith("backbone.") and k not in sd:
                sd[k] = own[k]

    # --- forward / steps -------------------------------------------------------------------
    @staticmethod
    def _to_float(images):
        return images.float().div_(255) if images.dtype == torch.uint8 else images

    def _head(self, feats, boxes):
        if sum(len(b) for b in boxes) == 0:
            return feats[0].new_zeros(0)
        return self.head([f.float() for f in feats], [b.float() for b in boxes])

    def forward(self, images, boxes):
        """images: uint8 or float (B, 3, S, S); boxes: list of (K_i, 4).
        Returns one "looking" logit per box, shape (sum K_i,)."""
        with torch.no_grad():
            feats = self.extract_features(self._to_float(images))
        return self._head(feats, boxes)

    def _features_and_detections(self, images):
        """Frozen features and the detector's person boxes above det_score_threshold."""
        with torch.no_grad():
            feats = self.extract_features(self._to_float(images))
            # Box regression in full precision: bf16 would round 640-px coordinates to ~2-4 px.
            with torch.autocast(device_type=images.device.type, enabled=False):
                dets = self.detect_persons([f.float() for f in feats])
        return feats, [d[d[:, 4] >= self.det_score_threshold].float() for d in dets]

    @torch.no_grad()
    def predict_detected(self, images):
        """The full pipeline on new images: detect persons, then predict looking for each.
        Returns per image a dict with boxes (N, 4) in input pixels, det_scores (N,), look_probs (N,)."""
        feats, dets = self._features_and_detections(images)
        probs = self._head(feats, [d[:, :4] for d in dets]).sigmoid().split([len(d) for d in dets])
        return [{"boxes": d[:, :4], "det_scores": d[:, 4], "look_probs": p}
                for d, p in zip(dets, probs)]

    def setup(self, stage):
        dm = getattr(self.trainer, "datamodule", None) if self._trainer else None
        if stage == "fit" and self.use_pos_weight and getattr(dm, "pos_weight", None) is not None:
            self.pos_weight.copy_(dm.pos_weight)
            print(f"pos_weight (look) = {dm.pos_weight.item():.2f}")

    def _loss(self, logits, labels):
        return F.binary_cross_entropy_with_logits(logits, labels, pos_weight=self.pos_weight)

    def training_step(self, batch, batch_idx):
        images, boxes, labels, _ = batch
        logits = self(images, boxes)
        loss = self._loss(logits, labels)
        self.log("train/loss", loss, prog_bar=True, batch_size=len(labels))
        return loss

    def _eval_step(self, batch, stage):
        images, boxes, labels, meta = batch
        if self.eval_boxes == "annotated":
            logits = self(images, boxes)
            self.log(f"{stage}/loss", self._loss(logits, labels), prog_bar=True,
                     batch_size=len(labels))
            self.metrics[stage].update(logits.sigmoid(), labels.int())
            return

        feats, dets = self._features_and_detections(images)
        logits = self._head(feats, [d[:, :4] for d in dets]).split([len(d) for d in dets])
        gt_labels = labels.split([len(b) for b in boxes])
        m_logits, m_labels, e2e_scores = [], [], []
        for d, lg, gt, lab, m in zip(dets, logits, boxes, gt_labels, meta):
            d2g = match_detections(d[:, :4], d[:, 4], gt, m["ignore_boxes"], self.match_iou)
            d2g = d2g.to(lab.device)
            hit = d2g >= 0
            m_logits.append(lg[hit])
            m_labels.append(lab[d2g[hit]])
            score = lab.new_zeros(len(lab))  # a missed pedestrian gets looking probability 0
            score[d2g[hit]] = lg[hit].float().sigmoid()
            e2e_scores.append(score)
        m_logits, m_labels = torch.cat(m_logits).float(), torch.cat(m_labels)

        self.det_counts[stage]["found"].update(float(len(m_labels)))
        self.det_counts[stage]["total"].update(float(len(labels)))
        self.e2e_metrics[stage].update(torch.cat(e2e_scores), labels.int())
        if len(m_labels):
            self.log(f"{stage}/loss", self._loss(m_logits, m_labels), prog_bar=True,
                     batch_size=len(m_labels))
            self.metrics[stage].update(m_logits.sigmoid(), m_labels.int())

    def _eval_epoch_end(self, stage):
        if self.eval_boxes == "detected":
            found = self.det_counts[stage]["found"].compute()
            total = self.det_counts[stage]["total"].compute()
            self.log(f"{stage}/det_recall", found / total.clamp(min=1), prog_bar=True)
            self.log_dict(self.e2e_metrics[stage].compute())
            for metric in (*self.det_counts[stage].values(), self.e2e_metrics[stage]):
                metric.reset()
            if found == 0:  # nothing matched: the matched-detection metrics are undefined
                self.metrics[stage].reset()
                return
        self.log_dict(self.metrics[stage].compute(), prog_bar=True)
        self.metrics[stage].reset()

    def validation_step(self, batch, batch_idx):
        self._eval_step(batch, "val")

    def on_validation_epoch_end(self):
        self._eval_epoch_end("val")

    def test_step(self, batch, batch_idx):
        self._eval_step(batch, "test")

    def on_test_epoch_end(self):
        self._eval_epoch_end("test")

    def predict_step(self, batch, batch_idx):
        images, _, _, meta = batch
        return {"detections": self.predict_detected(images), "meta": meta}

    # --- optimisation (head only) ----------------------------------------------------------
    def configure_optimizers(self):
        params = [p for p in self.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=self.lr, weight_decay=self.weight_decay)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, T_max=self.trainer.estimated_stepping_batches)
        return {"optimizer": opt, "lr_scheduler": {"scheduler": sched, "interval": "step"}}
