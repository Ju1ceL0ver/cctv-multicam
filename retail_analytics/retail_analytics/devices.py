"""One place that decides what runs where."""

from __future__ import annotations

import logging

import torch

LOGGER = logging.getLogger(__name__)


def torch_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda:0")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


TORCH_DEVICE = torch_device()


def yolo_device():
    return 0 if TORCH_DEVICE.type == "cuda" else TORCH_DEVICE.type


# BoxMOT's ReID is reliable on CUDA and on CPU; MPS is not worth the crashes.
BOXMOT_DEVICE = "cuda:0" if TORCH_DEVICE.type == "cuda" else "cpu"
BOXMOT_HALF = TORCH_DEVICE.type == "cuda"


def describe() -> str:
    name = torch.cuda.get_device_name(0) if TORCH_DEVICE.type == "cuda" else TORCH_DEVICE.type
    return f"torch={TORCH_DEVICE} ({name}) yolo={yolo_device()} boxmot={BOXMOT_DEVICE} half={BOXMOT_HALF}"
