"""LightningDataModule for JAAD pedestrian looking classification (looking / not looking).

Everything about the data comes from JAAD's own tooling (data/JAAD/jaad_data.py):
- the annotation database from ``JAAD.generate_database()`` (cached in data_cache/),
- the train/val/test video lists from ``split_ids/<split>/`` (``JAAD._get_video_ids_split``),
- the frame paths ``images/<vid>/<frame:05d>.png`` (``JAAD._get_image_path``), produced by
  JAAD's ``split_clips_to_frames.sh``.

One sample is one video frame together with every look-annotated pedestrian in it, so the
frozen detector backbone runs once per frame no matter how many pedestrians it contains.

Batch format (see ``collate``):
    images  uint8 tensor (B, 3, S, S), RGB, resized to the detector input size S
    boxes   list of B float tensors (K_i, 4), x1 y1 x2 y2 in input-image pixels
    labels  float tensor (sum K_i,): 1 = looking, 0 = not looking
    meta    list of B dicts: vid, frame, pids, ignore_boxes
            ignore_boxes: float tensor (M_i, 4) of every other annotated person in the frame (no
            look label, too small, fully occluded). Only used when evaluating on detector boxes:
            a detection that matches one of them is ignored instead of being counted.
"""

import os
import sys
from pathlib import Path

import cv2
import lightning as L
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

JAAD_PATH = Path(os.environ.get("JAAD_PATH", "/workspace/data/JAAD"))
# JAAD's behavior['look'] label: 0 not-looking, 1 looking.
_LOOK = "look"
_FULL_OCCLUSION = 2

cv2.setNumThreads(0)  # one decoding thread per DataLoader worker


def _import_jaad():
    if str(JAAD_PATH) not in sys.path:
        sys.path.insert(0, str(JAAD_PATH))
    from jaad_data import JAAD

    return JAAD


def build_frame_index(db, vids, min_height=50.0, skip_full_occlusion=True):
    """Group JAAD's per-pedestrian tracks into per-frame samples.

    Only pedestrians with behaviour labels are used (JAAD marks them with a 'b' in the id).
    Every other annotated person box in the same frame is kept as an "ignore" box for matching
    detections at evaluation time. Frames without any usable labelled pedestrian are dropped.
    Boxes stay in original video pixels here; the Dataset rescales them.
    """
    frames = {}
    for vid in vids:
        for pid, ped in db[vid]["ped_annotations"].items():
            beh = ped.get("behavior") or {}
            labelled = "b" in pid and bool(beh.get(_LOOK))
            for i, fid in enumerate(ped["frames"]):
                x1, y1, x2, y2 = ped["bbox"][i]
                s = frames.setdefault((vid, fid), {"vid": vid, "frame": fid, "pids": [],
                                                    "boxes": [], "labels": [], "ignore_boxes": []})
                usable = (labelled and y2 - y1 >= min_height
                          and not (skip_full_occlusion and ped["occlusion"][i] == _FULL_OCCLUSION))
                if usable:
                    s["pids"].append(pid)
                    s["boxes"].append([x1, y1, x2, y2])
                    s["labels"].append(beh[_LOOK][i])
                else:
                    s["ignore_boxes"].append([x1, y1, x2, y2])
    samples = [frames[k] for k in sorted(frames) if frames[k]["pids"]]
    for s in samples:
        s["boxes"] = np.asarray(s["boxes"], dtype=np.float32)
        s["labels"] = np.asarray(s["labels"], dtype=np.float32)
        s["ignore_boxes"] = np.asarray(s["ignore_boxes"], dtype=np.float32).reshape(-1, 4)
    return samples


class JAADFrameDataset(Dataset):
    """Loads one JAAD frame, resizes it to a square detector input and maps the boxes along.

    resize="letterbox": keep the aspect ratio, pad with grey (114), as YOLO is trained.
    resize="stretch":   resize straight to S x S, as DEIM / D-FINE is trained.
    """

    def __init__(self, samples, image_path_fn, input_size=640, resize="letterbox", hflip=0.0):
        assert resize in ("letterbox", "stretch"), resize
        self.samples = samples
        self.image_path_fn = image_path_fn
        self.input_size = input_size
        self.resize = resize
        self.hflip = hflip

    def __len__(self):
        return len(self.samples)

    def _load(self, s):
        path = self.image_path_fn(s["vid"], s["frame"])
        img = cv2.imread(path, cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(f"{path} (run JAAD's split_clips_to_frames.sh first)")
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    def __getitem__(self, idx):
        s = self.samples[idx]
        img = self._load(s)
        h, w = img.shape[:2]
        S = self.input_size

        if self.resize == "stretch":
            img = cv2.resize(img, (S, S), interpolation=cv2.INTER_LINEAR)
            scale = np.array([S / w, S / h, S / w, S / h], dtype=np.float32)
            offset = np.zeros(4, dtype=np.float32)
        else:
            r = S / max(h, w)
            nw, nh = round(w * r), round(h * r)
            resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
            img = np.full((S, S, 3), 114, dtype=np.uint8)
            top, left = (S - nh) // 2, (S - nw) // 2
            img[top:top + nh, left:left + nw] = resized
            scale = np.full(4, r, dtype=np.float32)
            offset = np.array([left, top, left, top], dtype=np.float32)
        boxes = s["boxes"] * scale + offset
        ignore = s["ignore_boxes"] * scale + offset

        if self.hflip and np.random.rand() < self.hflip:  # looking is flip-invariant
            img = img[:, ::-1]
            boxes, ignore = (np.stack([S - b[:, 2], b[:, 1], S - b[:, 0], b[:, 3]], axis=1)
                             for b in (boxes, ignore))

        image = torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1)  # uint8 3,S,S
        meta = {"vid": s["vid"], "frame": s["frame"], "pids": s["pids"],
                "ignore_boxes": torch.from_numpy(ignore.astype(np.float32))}
        return image, torch.from_numpy(boxes.astype(np.float32)), torch.from_numpy(s["labels"]), meta


def collate(batch):
    images, boxes, labels, meta = zip(*batch)
    return torch.stack(images), list(boxes), torch.cat(labels), list(meta)


class JAADDataModule(L.LightningDataModule):
    """
    Args:
        split: JAAD split folder in split_ids/: "default", "all_videos" or "high_visibility".
        input_size: square detector input size (640 for both YOLO26 and DEIM).
        resize: "letterbox" (YOLO) or "stretch" (DEIM); see JAADFrameDataset.
        min_height: drop boxes shorter than this, in original video pixels.
        hflip: probability of a horizontal flip during training.
    """

    def __init__(self, jaad_path: str = str(JAAD_PATH), split: str = "default",
                 input_size: int = 640, resize: str = "letterbox", min_height: float = 50.0,
                 hflip: float = 0.5, batch_size: int = 32, num_workers: int = 16):
        super().__init__()
        self.save_hyperparameters()
        self.pos_weight = None  # negatives / positives on the train set, for the loss

    def _jaad(self):
        return _import_jaad()(data_path=self.hparams.jaad_path)

    def prepare_data(self):
        # Parses the XML annotations once and caches them in data_cache/jaad_database.pkl.
        self._jaad().generate_database()

    def setup(self, stage=None):
        jaad = self._jaad()
        db = jaad.generate_database()  # loads the cached pickle
        hp = self.hparams

        def make(subset, train=False):
            vids = jaad._get_video_ids_split(subset, subset=hp.split)
            samples = build_frame_index(db, vids, min_height=hp.min_height)
            return JAADFrameDataset(samples, jaad._get_image_path, hp.input_size, hp.resize,
                                    hflip=hp.hflip if train else 0.0)

        if stage in ("fit", None):
            self.train_ds = make("train", train=True)
            self.val_ds = make("val")
            labels = np.concatenate([s["labels"] for s in self.train_ds.samples])
            pos = labels.sum()
            self.pos_weight = torch.tensor((len(labels) - pos) / max(pos, 1),
                                           dtype=torch.float32)
        if stage in ("validate",) and not hasattr(self, "val_ds"):
            self.val_ds = make("val")
        if stage in ("test", None):
            self.test_ds = make("test")

    def _loader(self, ds, shuffle=False):
        nw = self.hparams.num_workers
        return DataLoader(ds, batch_size=self.hparams.batch_size, shuffle=shuffle,
                          num_workers=nw, pin_memory=True, persistent_workers=nw > 0,
                          collate_fn=collate, drop_last=shuffle)

    def train_dataloader(self):
        return self._loader(self.train_ds, shuffle=True)

    def val_dataloader(self):
        return self._loader(self.val_ds)

    def test_dataloader(self):
        return self._loader(self.test_ds)
