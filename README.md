# Person behavior prediction

First naive implementation of three pretrained backbones (Yolo and DEIM-D-FINE and DEIMv2) as lightning modules for detecting people on JAAD dataet. Training additional small head to further predict from backbone feature maps whether detected person is looking or not.

## Project layout

```
.devcontainer/   container definition (Dockerfile, VS Code settings)
data/            JAAD clips, frames, annotations
models/          PyTorch Lightning code; pretrained backbone checkpoints and cloned repositories
scripts/         setup and helper scripts
compose.yaml     how the container runs (GPU, volumes); used by VS Code and `docker compose`
pyproject.toml   Python dependencies
```

## Results: looking prediction after 1 epoch

Training a small head on top of frozen detector backbones.

The person looking label is taken from JAAD 'behavior['look']'. Training uses JAAD's annotated boxes. Evaluation uses detector backbones boxes.

Using default JAAD test split

Current results after 1 epoch of training:

| Backbone | Detection recall | AP | AUROC | F1 | AP (end-to-end) | AUROC (end-to-end) |
|---|---|---|---|---|---|---|
| YOLO26s | 0.837 | 0.322 | 0.687 | 0.414 | 0.305 | 0.651 |
| DEIM-D-FINE-S | **0.880** | **0.362** | **0.726** | **0.444** | **0.344** | **0.685** |
| DEIMv2-S (DINOv3) | 0.844 | 0.328 | 0.711 | 0.430 | 0.307 | 0.650 |

- **Detection recall:** share of labelled pedestrians the detector finds.
- **AP, AUROC, F1:** looking prediction on the detected pedestrians. F1 uses a 0.5 threshold.
- **End-to-end:** over all labelled pedestrians, where a missed pedestrian counts as "not looking".

Settings: lr 1e-4, weight decay 0.05,
dropout 0.5, batch size 32 frames, validation 4× per epoch, best checkpoint by validation AP.

Current model iterations show signs of overfitting after single epoch:
TODO:
- add data augmentation to combat overfitting
- test different head setups
- balance training data regarding looking and  not-looking samples.

Current assumption is that the limited dataset allows the head to quickly overfit and associate the persons identity with its looking label.