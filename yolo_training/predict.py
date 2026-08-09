#!/usr/bin/env python3
"""Run a trained traffic-light YOLO model on an image, video, or webcam."""

from __future__ import annotations

import argparse
from pathlib import Path


def source_value(value: str) -> str | int:
    return int(value) if value.isdecimal() else str(Path(value).expanduser())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        "--weights",
        dest="model",
        type=Path,
        required=True,
        help="Path to exported best.onnx (--weights is kept as an alias)",
    )
    parser.add_argument("--source", required=True, help="Image/video path or webcam number such as 0")
    parser.add_argument("--conf", type=float, default=0.40)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default="0")
    parser.add_argument("--show", action="store_true", help="Open a live result window")
    parser.add_argument("--save", action="store_true", help="Save annotated results")
    args = parser.parse_args()

    from ultralytics import YOLO

    model = YOLO(str(args.model.expanduser().resolve()), task="detect")
    for results in model.predict(
        source=source_value(args.source),
        conf=args.conf,
        imgsz=args.imgsz,
        device=args.device,
        show=args.show,
        save=args.save,
        stream=True,
        verbose=False,
    ):
        detections = []
        for box in results.boxes:
            class_id = int(box.cls.item())
            detections.append(f"{model.names[class_id]}:{box.conf.item():.2f}")
        if detections:
            print(" ".join(detections))


if __name__ == "__main__":
    main()
