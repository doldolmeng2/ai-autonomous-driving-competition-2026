#!/usr/bin/env python3
"""Train YOLOv8 directly from a Roboflow YOLOv8 export (ZIP or directory)."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import zipfile

import yaml


ROOT = Path(__file__).resolve().parent


def safe_extract(archive: Path, destination: Path) -> None:
    """Extract a ZIP while rejecting paths that escape the destination."""
    destination = destination.resolve()
    with zipfile.ZipFile(archive) as zipped:
        for member in zipped.infolist():
            target = (destination / member.filename).resolve()
            if destination != target and destination not in target.parents:
                raise ValueError(f"Unsafe ZIP member: {member.filename}")
        zipped.extractall(destination)


def prepare_dataset(source: Path) -> Path:
    source = source.expanduser().resolve()
    if not source.exists():
        raise FileNotFoundError(f"Dataset not found: {source}")

    if source.is_file():
        if source.suffix.lower() != ".zip":
            raise ValueError("Dataset file must be a Roboflow .zip export")
        extract_dir = ROOT / "data" / source.stem
        marker = extract_dir / ".extracted"
        if not marker.exists():
            extract_dir.mkdir(parents=True, exist_ok=True)
            safe_extract(source, extract_dir)
            marker.touch()
        search_root = extract_dir
    else:
        search_root = source

    configs = sorted(search_root.rglob("data.yaml"))
    if not configs:
        configs = sorted(search_root.rglob("dataset.yaml"))
    if len(configs) != 1:
        raise RuntimeError(
            f"Expected exactly one data.yaml under {search_root}, found {len(configs)}"
        )
    return configs[0]


def dataset_summary(config_path: Path) -> None:
    with config_path.open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream) or {}
    names = config.get("names")
    if isinstance(names, dict):
        classes = [str(names[key]) for key in sorted(names, key=lambda value: int(value))]
    elif isinstance(names, list):
        classes = [str(name) for name in names]
    else:
        raise ValueError(f"Missing or invalid 'names' in {config_path}")

    print(f"Dataset config : {config_path}")
    print(f"Classes ({len(classes)}) : {', '.join(classes)}")
    for split in ("train", "val", "test"):
        value = config.get(split)
        print(f"{split:14}: {value if value else '(not configured)'}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train YOLOv8n from a Roboflow YOLOv8 ZIP or extracted directory."
    )
    parser.add_argument("dataset", type=Path, help="Roboflow ZIP, dataset directory, or data.yaml")
    parser.add_argument("--model", default="yolov8n.pt", help="Pretrained model (default: yolov8n.pt)")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", default="0", help="CUDA device, e.g. 0; use cpu for CPU")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--name", default="traffic_light_yolov8n")
    parser.add_argument("--project", type=Path, default=ROOT / "runs")
    parser.add_argument("--cache", action="store_true", help="Cache images in RAM for faster training")
    parser.add_argument("--opset", type=int, default=17, help="ONNX opset version (default: 17)")
    parser.add_argument(
        "--dynamic",
        action="store_true",
        help="Export ONNX with dynamic input batch and image dimensions",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        if args.dataset.is_file() and args.dataset.suffix.lower() in {".yaml", ".yml"}:
            config_path = args.dataset.expanduser().resolve()
        else:
            config_path = prepare_dataset(args.dataset)
        dataset_summary(config_path)

        from ultralytics import YOLO

        model = YOLO(args.model)
        result = model.train(
            data=str(config_path),
            epochs=args.epochs,
            imgsz=args.imgsz,
            batch=args.batch,
            device=args.device,
            workers=args.workers,
            patience=args.patience,
            project=str(args.project.expanduser().resolve()),
            name=args.name,
            pretrained=True,
            cache=args.cache,
            plots=True,
        )
        save_dir = Path(result.save_dir)
        best_pt = save_dir / "weights" / "best.pt"
        if not best_pt.is_file():
            raise FileNotFoundError(f"Training finished but best checkpoint was not found: {best_pt}")

        export_model = YOLO(str(best_pt))
        onnx_path = Path(
            export_model.export(
                format="onnx",
                imgsz=args.imgsz,
                opset=args.opset,
                dynamic=args.dynamic,
                simplify=True,
                device=args.device,
            )
        ).resolve()
        if not onnx_path.is_file():
            raise RuntimeError(f"ONNX export did not create the expected file: {onnx_path}")

        print(f"\nTraining complete: {save_dir}")
        print(f"ONNX model       : {onnx_path}")
        return 0
    except Exception as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
