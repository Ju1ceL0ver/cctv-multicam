"""Fine-tune a small YOLO detector on the hand-annotated dataset.

Ultralytics already does the heavy lifting here -- the dataloader,
augmentation, validation, checkpointing -- so this module is a thin,
CCTV-tuned wrapper rather than a reimplementation. What is CCTV-specific:

* the base checkpoint is a **nano/small** variant, not the ``x`` model the
  live pipeline uses for training data collection -- the whole point of this
  fine-tune is a detector fast enough to run on full frames, without the
  door-ROI crop the big model needed;
* the class list is exactly ``["person"]``, matching COCO's own class 0, so a
  COCO-pretrained checkpoint fine-tunes cleanly -- Ultralytics reinitialises
  the detection head for the new (smaller) class count automatically;
* augmentation defaults lean into what a fixed CCTV camera actually produces
  (low light, motion blur, partial occlusion at frame edges) rather than the
  generic-photography defaults.
"""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass
from pathlib import Path

LOGGER = logging.getLogger(__name__)


@dataclass
class DetectorTrainConfig:
    dataset_yaml: str = "data/detector_dataset/data.yaml"
    base_model: str = "yolo26n.pt"       # nano: the point is speed, not headroom
    output_dir: str = "runs/detector_train"
    run_name: str = "cctv_nano"
    epochs: int = 100
    imgsz: int = 960
    batch: int = 8
    patience: int = 20                   # early stop if val mAP stalls
    device: str = ""                     # "" = let Ultralytics pick (cuda:0 if available)
    workers: int = 2
    lr0: float = 0.01
    seed: int = 42
    # Augmentation, biased toward what a fixed doorway camera actually sees.
    hsv_v: float = 0.5                   # brightness jitter: day vs. artificial light
    degrees: float = 3.0                 # a mounted camera is never perfectly level
    translate: float = 0.1
    scale: float = 0.5                   # people at very different distances from the lens
    fliplr: float = 0.5
    mosaic: float = 1.0
    close_mosaic: int = 10               # switch it off for the last N epochs to sharpen
    single_cls: bool = True              # the dataset only ever has one class: person


def build_train_kwargs(config: DetectorTrainConfig, repo_root: Path) -> dict:
    """Ultralytics' train() kwargs, computed without touching torch -- testable
    on its own."""
    dataset_yaml = Path(config.dataset_yaml)
    if not dataset_yaml.is_absolute():
        dataset_yaml = repo_root / dataset_yaml
    output_dir = Path(config.output_dir)
    if not output_dir.is_absolute():
        output_dir = repo_root / output_dir

    return {
        "data": str(dataset_yaml), "epochs": config.epochs, "imgsz": config.imgsz,
        "batch": config.batch, "patience": config.patience, "workers": config.workers,
        "lr0": config.lr0, "seed": config.seed, "project": str(output_dir),
        "name": config.run_name, "exist_ok": True, "single_cls": config.single_cls,
        "hsv_v": config.hsv_v, "degrees": config.degrees, "translate": config.translate,
        "scale": config.scale, "fliplr": config.fliplr, "mosaic": config.mosaic,
        "close_mosaic": config.close_mosaic,
        **({"device": config.device} if config.device else {}),
    }


def train(config: DetectorTrainConfig, repo_root: Path) -> dict:
    from ultralytics import YOLO

    dataset_yaml = Path(config.dataset_yaml)
    if not dataset_yaml.is_absolute():
        dataset_yaml = repo_root / dataset_yaml
    if not dataset_yaml.exists():
        raise FileNotFoundError(
            f"{dataset_yaml} not found -- run scripts/export_annotations.py first")

    LOGGER.info("fine-tuning %s on %s", config.base_model, dataset_yaml)
    model = YOLO(config.base_model)
    kwargs = build_train_kwargs(config, repo_root)
    results = model.train(**kwargs)

    best = Path(kwargs["project"]) / kwargs["name"] / "weights" / "best.pt"
    metrics = {}
    try:
        metrics = {"map50": float(results.box.map50), "map50_95": float(results.box.map)}
    except Exception as error:      # metrics extraction is a bonus, never fatal
        LOGGER.warning("could not read final metrics: %s", error)

    LOGGER.info("best checkpoint -> %s  metrics=%s", best, metrics)
    return {"best_checkpoint": str(best), "metrics": metrics, "config": asdict(config)}
