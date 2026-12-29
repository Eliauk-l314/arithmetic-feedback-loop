"""Run fine-tuned YOLO in its own process and save OCR crops plus coordinates."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

ROOT = Path(__file__).parent
os.environ.setdefault("YOLO_CONFIG_DIR", str((ROOT / "ultralytics_config").resolve()))

from PIL import Image, ImageOps
from ultralytics import YOLO
import torch


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("image", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--weights", type=Path, default=ROOT / "runs" / "yolo" / "raw" / "weights" / "best.pt")
    parser.add_argument("--confidence", type=float, default=0.25)
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    crop_dir = args.output / "crops"
    crop_dir.mkdir(exist_ok=True)
    image = ImageOps.exif_transpose(Image.open(args.image)).convert("RGB")
    width, height = image.size
    model = YOLO(str(args.weights.resolve()))
    device = "cpu" if os.environ.get("LAB3_FORCE_CPU") == "1" or not torch.cuda.is_available() else "0"
    result = model.predict(image, imgsz=512, conf=args.confidence, device=device, verbose=False)[0]
    detections = []
    for box, score in zip(result.boxes.xyxy.cpu().tolist(), result.boxes.conf.cpu().tolist()):
        x1, y1, x2, y2 = box
        margin = max(3, round((y2 - y1) * 0.08))
        x1, y1 = max(0, int(x1) - margin), max(0, int(y1) - margin)
        x2, y2 = min(width, int(x2) + margin), min(height, int(y2) + margin)
        if x2 <= x1 or y2 <= y1:
            continue
        detections.append({"box": [x1, y1, x2, y2], "confidence": float(score)})
    detections.sort(key=lambda item: (item["box"][1] // 35, item["box"][0]))
    for index, item in enumerate(detections, start=1):
        name = f"crop_{index:04d}.jpg"
        image.crop(tuple(item["box"])).save(crop_dir / name, quality=95)
        item["crop"] = name
    image.save(args.output / "input.jpg", quality=95)
    (args.output / "detections.json").write_text(
        json.dumps({"image_size": [width, height], "detections": detections}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"Saved {len(detections)} crops to {crop_dir}")


if __name__ == "__main__":
    main()
