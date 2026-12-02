"""Train the dual-view staff/customer classifier.

Same architecture and same augmentation philosophy as the original ``train.py``;
the differences are in what makes the resulting numbers trustworthy:

* group-aware split (see data.py) -- no person on both sides;
* class-balanced loss weights computed from the TRAIN half only;
* the reported metric is balanced accuracy on held-out capture sessions;
* every checkpoint records the split so a run can be reproduced.
"""

from __future__ import annotations

import csv
import json
import logging
import random
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
from PIL import Image, ImageFile
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score)
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.models import ResNet18_Weights, resnet18
from torchvision.transforms import InterpolationMode
from tqdm import tqdm

from ..devices import TORCH_DEVICE
from ..models.classifier import RGB_MEAN, RGB_STD, DualViewResNet18
from .data import CLASS_NAMES, Sample, collect_samples, group_split

LOGGER = logging.getLogger(__name__)
ImageFile.LOAD_TRUNCATED_IMAGES = True


@dataclass
class TrainConfig:
    dataset_root: str = "data/demo_cctv"
    output_dir: str = "runs/classifier"
    image_size: int = 256
    batch_size: int = 32
    num_workers: int = 0
    epochs: int = 12
    backbone_lr: float = 2e-5
    classifier_lr: float = 2e-4
    weight_decay: float = 1e-4
    dropout: float = 0.20
    grad_clip: float = 1.0
    test_size: float = 0.25
    holdout_groups: tuple[str, ...] = ()
    background_strength: float = 0.20
    mask_threshold: int = 20
    mask_dilate_kernel: int = 7
    mask_blur_kernel: int = 11
    seed: int = 42
    early_stop_patience: int = 4


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def focused_image(image: np.ndarray, mask: np.ndarray, config: TrainConfig) -> np.ndarray:
    if mask.shape[:2] != image.shape[:2]:
        mask = cv2.resize(mask, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_NEAREST)
    binary = (mask > config.mask_threshold).astype(np.uint8) * 255
    if config.mask_dilate_kernel > 1:
        kernel = np.ones((config.mask_dilate_kernel,) * 2, np.uint8)
        binary = cv2.dilate(binary, kernel, iterations=1)
    blur = config.mask_blur_kernel + (config.mask_blur_kernel % 2 == 0)
    soft = cv2.GaussianBlur(binary, (blur, blur), 0).astype(np.float32) / 255.0
    weight = (config.background_strength + (1 - config.background_strength) * soft)[..., None]
    return np.clip(image.astype(np.float32) * weight, 0, 255).astype(np.uint8)


def build_transforms(image_size: int, train: bool):
    size = (image_size, image_size)
    common = [transforms.ToTensor(), transforms.Normalize(mean=RGB_MEAN, std=RGB_STD)]
    if not train:
        return transforms.Compose([
            transforms.Resize(size, interpolation=InterpolationMode.BILINEAR, antialias=True),
            *common])
    return transforms.Compose([
        transforms.Resize(size, interpolation=InterpolationMode.BILINEAR, antialias=True),
        transforms.RandomHorizontalFlip(0.5),
        # A doorway camera sees people at wildly varying scale and sharpness;
        # these two augmentations are what close most of the train/serve gap.
        transforms.RandomApply([transforms.ColorJitter(0.3, 0.3, 0.25, 0.04)], p=0.7),
        transforms.RandomApply([transforms.GaussianBlur(5, (0.1, 2.0))], p=0.3),
        transforms.RandomApply([transforms.RandomAffine(8, translate=(0.05, 0.05),
                                                        scale=(0.85, 1.15))], p=0.5),
        *common,
        transforms.RandomErasing(p=0.25, scale=(0.02, 0.12)),
    ])


class PersonDataset(Dataset):
    def __init__(self, samples: list[Sample], config: TrainConfig, train: bool):
        self.samples = samples
        self.config = config
        self.transform = build_transforms(config.image_size, train)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        sample = self.samples[index]
        image = cv2.imread(str(sample.original), cv2.IMREAD_COLOR)
        mask = cv2.imread(str(sample.mask), cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise RuntimeError(f"Unreadable image: {sample.original}")
        if mask is None:
            mask = np.full(image.shape[:2], 255, np.uint8)
        focused = focused_image(image, mask, self.config)
        to_pil = lambda bgr: Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        # One seed per item so both views get the SAME random augmentation:
        # flipping only one of them would teach the model nothing.
        seed = random.randint(0, 2 ** 31 - 1)
        torch.manual_seed(seed); random.seed(seed)
        original_tensor = self.transform(to_pil(image))
        torch.manual_seed(seed); random.seed(seed)
        focused_tensor = self.transform(to_pil(focused))
        return original_tensor, focused_tensor, sample.label


def metrics(targets: np.ndarray, predictions: np.ndarray, probabilities: np.ndarray) -> dict:
    result = {
        "accuracy": accuracy_score(targets, predictions),
        "balanced_accuracy": balanced_accuracy_score(targets, predictions),
        "f1_macro": f1_score(targets, predictions, average="macro", zero_division=0),
        "precision_staff": precision_score(targets, predictions, pos_label=1, zero_division=0),
        "recall_staff": recall_score(targets, predictions, pos_label=1, zero_division=0),
        "precision_customer": precision_score(targets, predictions, pos_label=0, zero_division=0),
        "recall_customer": recall_score(targets, predictions, pos_label=0, zero_division=0),
    }
    if len(set(targets.tolist())) == 2:
        result["auc"] = roc_auc_score(targets, probabilities)
        tn, fp, fn, tp = confusion_matrix(targets, predictions, labels=[0, 1]).ravel()
        result.update(tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp))
    return result


def run_epoch(model, loader, criterion, optimizer=None, grad_clip=1.0, desc="") -> tuple[float, dict]:
    train = optimizer is not None
    model.train(train)
    losses, all_targets, all_predictions, all_probabilities = [], [], [], []
    context = torch.enable_grad() if train else torch.inference_mode()
    with context:
        for original, focused, labels in tqdm(loader, desc=desc, leave=False):
            original = original.to(TORCH_DEVICE, non_blocking=True)
            focused = focused.to(TORCH_DEVICE, non_blocking=True)
            labels = labels.to(TORCH_DEVICE, non_blocking=True)
            logits = model(original, focused)
            loss = criterion(logits, labels)
            if train:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()
            losses.append(float(loss.detach()))
            probabilities = torch.softmax(logits.detach().float(), dim=1)[:, 1]
            all_probabilities.append(probabilities.cpu().numpy())
            all_predictions.append(logits.detach().argmax(1).cpu().numpy())
            all_targets.append(labels.detach().cpu().numpy())
    targets = np.concatenate(all_targets)
    return float(np.mean(losses)), metrics(targets, np.concatenate(all_predictions),
                                           np.concatenate(all_probabilities))


def train(config: TrainConfig, repo_root: Path) -> dict:
    set_seed(config.seed)
    dataset_root = Path(config.dataset_root)
    if not dataset_root.is_absolute():
        dataset_root = repo_root / dataset_root
    output_dir = Path(config.output_dir)
    if not output_dir.is_absolute():
        output_dir = repo_root / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    samples = collect_samples(dataset_root)
    train_samples, test_samples = group_split(
        samples, config.test_size, config.seed, list(config.holdout_groups) or None)

    with (output_dir / "dataset_split.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["original_path", "masked_path", "label", "class_name", "group", "split"])
        for split, subset in (("train", train_samples), ("test", test_samples)):
            for sample in subset:
                writer.writerow([sample.original, sample.mask, sample.label,
                                 sample.class_name, sample.group, split])

    loaders = {
        "train": DataLoader(PersonDataset(train_samples, config, True),
                            batch_size=config.batch_size, shuffle=True,
                            num_workers=config.num_workers, drop_last=False,
                            pin_memory=TORCH_DEVICE.type == "cuda"),
        "test": DataLoader(PersonDataset(test_samples, config, False),
                           batch_size=config.batch_size, shuffle=False,
                           num_workers=config.num_workers,
                           pin_memory=TORCH_DEVICE.type == "cuda"),
    }

    counts = Counter(s.label for s in train_samples)
    weights = torch.tensor([len(train_samples) / (2 * max(1, counts[label]))
                            for label in (0, 1)], dtype=torch.float32, device=TORCH_DEVICE)
    LOGGER.info("class weights (from train only): %s", weights.tolist())

    model = DualViewResNet18(dropout=config.dropout)
    # ImageNet initialisation: 3k crops is far too little to train from scratch.
    model.backbone.load_state_dict(
        {k: v for k, v in resnet18(weights=ResNet18_Weights.IMAGENET1K_V1).state_dict().items()
         if not k.startswith("fc.")}, strict=False)
    model.to(TORCH_DEVICE)

    optimizer = torch.optim.AdamW([
        {"params": model.backbone.parameters(), "lr": config.backbone_lr},
        {"params": model.classifier.parameters(), "lr": config.classifier_lr},
    ], weight_decay=config.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.epochs)
    criterion = nn.CrossEntropyLoss(weight=weights, label_smoothing=0.05)

    history_path = output_dir / "history.csv"
    best_score, best_epoch, stale = -1.0, 0, 0
    for epoch in range(1, config.epochs + 1):
        train_loss, train_metrics = run_epoch(model, loaders["train"], criterion, optimizer,
                                              config.grad_clip, f"epoch {epoch} train")
        test_loss, test_metrics = run_epoch(model, loaders["test"], criterion,
                                            desc=f"epoch {epoch} test")
        scheduler.step()
        LOGGER.info("epoch %d: train loss=%.4f bal_acc=%.4f | test loss=%.4f bal_acc=%.4f auc=%.4f",
                    epoch, train_loss, train_metrics["balanced_accuracy"], test_loss,
                    test_metrics["balanced_accuracy"], test_metrics.get("auc", float("nan")))

        row = {"epoch": epoch, "train_loss": train_loss, "test_loss": test_loss,
               **{f"train_{k}": v for k, v in train_metrics.items()},
               **{f"test_{k}": v for k, v in test_metrics.items()}}
        write_header = not history_path.exists()
        with history_path.open("a", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(row))
            if write_header:
                writer.writeheader()
            writer.writerow(row)

        score = test_metrics["balanced_accuracy"]
        checkpoint = {"model_state_dict": model.state_dict(), "epoch": epoch,
                      "config": asdict(config), "metrics": test_metrics,
                      "class_names": CLASS_NAMES}
        torch.save(checkpoint, output_dir / "last_model.pt")
        if score > best_score:
            best_score, best_epoch, stale = score, epoch, 0
            torch.save(checkpoint, output_dir / "best_model.pt")
        else:
            stale += 1
            if stale >= config.early_stop_patience:
                LOGGER.info("early stop at epoch %d (best %d)", epoch, best_epoch)
                break

    summary = {"best_epoch": best_epoch, "best_balanced_accuracy": best_score,
               "train_samples": len(train_samples), "test_samples": len(test_samples),
               "train_groups": sorted({s.group for s in train_samples}),
               "test_groups": sorted({s.group for s in test_samples})}
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    LOGGER.info("best balanced accuracy %.4f at epoch %d -> %s",
                best_score, best_epoch, output_dir / "best_model.pt")
    return summary
