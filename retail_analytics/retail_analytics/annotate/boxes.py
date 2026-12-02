"""Box representation and the YOLO label format.

One box is (x1, y1, x2, y2) in pixel coordinates -- the same convention as
everywhere else in this repo (``geometry.clip_box``, ``Detections.boxes``).
YOLO's `.txt` format is a different, normalised convention
(class cx cy w h, each 0..1 relative to image size), so conversion happens at
the boundary rather than letting normalised coordinates leak into the editor.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Box:
    x1: float
    y1: float
    x2: float
    y2: float
    label: int = 0            # single class: person
    confidence: float = 1.0   # 1.0 for a human-drawn box; <1.0 for a suggestion
    source: str = "manual"    # "manual" | "model" | "accepted"

    def clamp(self, width: int, height: int) -> "Box":
        return Box(
            x1=max(0.0, min(self.x1, width)), y1=max(0.0, min(self.y1, height)),
            x2=max(0.0, min(self.x2, width)), y2=max(0.0, min(self.y2, height)),
            label=self.label, confidence=self.confidence, source=self.source,
        )

    @property
    def width(self) -> float:
        return max(0.0, self.x2 - self.x1)

    @property
    def height(self) -> float:
        return max(0.0, self.y2 - self.y1)

    @property
    def area(self) -> float:
        return self.width * self.height

    def is_degenerate(self, min_size: float = 3.0) -> bool:
        """Too small to be a real box -- an accidental click, not a person."""
        return self.width < min_size or self.height < min_size

    def to_yolo(self, image_width: int, image_height: int) -> str:
        cx = (self.x1 + self.x2) / 2 / image_width
        cy = (self.y1 + self.y2) / 2 / image_height
        w = self.width / image_width
        h = self.height / image_height
        return f"{self.label} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}"

    @staticmethod
    def from_yolo(line: str, image_width: int, image_height: int) -> "Box":
        parts = line.split()
        label = int(parts[0])
        cx, cy, w, h = (float(v) for v in parts[1:5])
        return Box(
            x1=(cx - w / 2) * image_width, y1=(cy - h / 2) * image_height,
            x2=(cx + w / 2) * image_width, y2=(cy + h / 2) * image_height,
            label=label, confidence=1.0, source="manual",
        )

    def iou(self, other: "Box") -> float:
        ix1, iy1 = max(self.x1, other.x1), max(self.y1, other.y1)
        ix2, iy2 = min(self.x2, other.x2), min(self.y2, other.y2)
        intersection = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
        union = self.area + other.area - intersection
        return intersection / union if union > 0 else 0.0


def write_yolo_labels(path, boxes: list[Box], image_width: int, image_height: int) -> None:
    """An empty file is a valid, meaningful label: "no people in this frame"."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [box.to_yolo(image_width, image_height) for box in boxes
             if not box.is_degenerate()]
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def read_yolo_labels(path, image_width: int, image_height: int) -> list[Box]:
    if not path.exists():
        return []
    boxes = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            boxes.append(Box.from_yolo(line, image_width, image_height))
    return boxes


def suppress_duplicates(boxes: list[Box], iou_threshold: float = 0.6) -> list[Box]:
    """Greedy NMS, highest confidence first -- for cleaning up model suggestions
    before they ever reach the editor, not for anything human-drawn."""
    ordered = sorted(boxes, key=lambda b: b.confidence, reverse=True)
    kept: list[Box] = []
    for box in ordered:
        if all(box.iou(existing) < iou_threshold for existing in kept):
            kept.append(box)
    return kept
