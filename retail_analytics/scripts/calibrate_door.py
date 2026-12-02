#!/usr/bin/env python3
"""Set the door line by clicking on a frame.

    python scripts/calibrate_door.py --source clip.avi
    python scripts/calibrate_door.py                    # grabs a frame from the camera

Click A, then B (the door line), then a point INSIDE the shop.  The resulting
coordinates are printed in configs/default.yaml form, already converted to the
1920x1080 reference frame the config uses.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from retail_analytics.config import load_config
from retail_analytics.logging_setup import setup

LABELS = ["point_a (door line start)", "point_b (door line end)", "inside_point (shop side)"]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--source", default="", help="Video file; omit to use the camera")
    parser.add_argument("--frame", type=int, default=0, help="Frame number for a file source")
    parser.add_argument("--save", type=Path, default=None, help="Also write the frame to this path")
    args = parser.parse_args()

    setup("INFO")
    config = load_config(args.config)

    if args.source:
        capture = cv2.VideoCapture(args.source)
        if args.frame:
            capture.set(cv2.CAP_PROP_POS_FRAMES, args.frame)
    else:
        import os
        os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp")
        capture = cv2.VideoCapture(config.camera.rtsp_url(), cv2.CAP_FFMPEG)
    ok, frame = capture.read()
    capture.release()
    if not ok or frame is None:
        print("Could not read a frame", file=sys.stderr)
        return 1
    if args.save:
        cv2.imwrite(str(args.save), frame)
        print(f"frame saved to {args.save}")

    height, width = frame.shape[:2]
    reference_width, reference_height = config.door.reference_size
    points: list[tuple[int, int]] = []
    canvas = frame.copy()

    def on_mouse(event, x, y, _flags, _param):
        if event != cv2.EVENT_LBUTTONDOWN or len(points) >= 3:
            return
        points.append((x, y))
        cv2.circle(canvas, (x, y), 8, (0, 230, 255), -1)
        if len(points) == 2:
            cv2.line(canvas, points[0], points[1], (0, 230, 255), 3, cv2.LINE_AA)
        cv2.imshow("calibrate", canvas)

    cv2.namedWindow("calibrate", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("calibrate", min(1600, width), int(min(1600, width) * height / width))
    cv2.setMouseCallback("calibrate", on_mouse)
    while len(points) < 3:
        cv2.imshow("calibrate", canvas)
        print(f"click: {LABELS[len(points)]}", end="\r")
        if cv2.waitKey(30) & 0xFF in (27, ord("q")):
            cv2.destroyAllWindows()
            return 1
    cv2.destroyAllWindows()

    scaled = [(round(x * reference_width / width), round(y * reference_height / height))
              for x, y in points]
    print(f"\n# captured at {width}x{height}, converted to the "
          f"{reference_width}x{reference_height} reference frame\ndoor:")
    for name, (x, y) in zip(("point_a", "point_b", "inside_point"), scaled):
        print(f"  {name}: [{x}, {y}]")
    print(f"  reference_size: [{reference_width}, {reference_height}]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
