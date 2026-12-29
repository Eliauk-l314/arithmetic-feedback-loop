"""Build reproducible YOLO and text-recognition datasets without changing sources.

The split is by original page, so crops from the same page never cross splits.
All saved images are EXIF-transposed to match Label Studio's displayed geometry.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import unicodedata
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter, ImageOps


VALID_TEXT = re.compile(r"^[0-9+\-*/=().,]+$")


def normalized_text(value: str) -> str:
    text = unicodedata.normalize("NFKC", value)
    text = text.translate(str.maketrans({"×": "*", "∗": "*", "÷": "/", "−": "-"}))
    return "".join(text.split())


def bounds(box: dict) -> tuple[float, float, float, float]:
    """AABB of a Label Studio rectangle rotated around its upper-left corner."""
    x, y, w, h = (float(box[k]) for k in ("x", "y", "width", "height"))
    angle = math.radians(float(box.get("rotation", 0)))
    cs, sn = math.cos(angle), math.sin(angle)
    corners = [(x + dx * cs - dy * sn, y + dx * sn + dy * cs) for dx, dy in ((0, 0), (w, 0), (0, h), (w, h))]
    x1, y1 = max(0.0, min(p[0] for p in corners)), max(0.0, min(p[1] for p in corners))
    x2, y2 = min(100.0, max(p[0] for p in corners)), min(100.0, max(p[1] for p in corners))
    if x2 <= x1 or y2 <= y1:
        raise ValueError(f"invalid box after rotation: {box}")
    return x1, y1, x2, y2


def enhance(image: Image.Image) -> Image.Image:
    return ImageOps.autocontrast(image, cutoff=1).filter(ImageFilter.UnsharpMask(radius=1.2, percent=125, threshold=2))


def add_noise(image: Image.Image, rng: np.random.Generator) -> Image.Image:
    arr = np.asarray(image, dtype=np.float32)
    noisy = np.clip(arr + rng.normal(0, 8, arr.shape), 0, 255).astype(np.uint8)
    return Image.fromarray(noisy, "RGB")


def save_jpeg(image: Image.Image, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    image.convert("RGB").save(target, "JPEG", quality=92, subsampling=0)


def to_yolo(box: tuple[float, float, float, float], flipped: bool = False) -> str:
    x1, y1, x2, y2 = (v / 100 for v in box)
    cx, cy, w, h = (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1
    if flipped:
        cx = 1 - cx
    return f"0 {cx:.8f} {cy:.8f} {w:.8f} {h:.8f}"


def crop_box(image: Image.Image, box: tuple[float, float, float, float]) -> Image.Image:
    width, height = image.size
    x1, y1, x2, y2 = box
    pad_x, pad_y = max(2, round(width * 0.003)), max(2, round(height * 0.003))
    left = max(0, math.floor(x1 * width / 100) - pad_x)
    top = max(0, math.floor(y1 * height / 100) - pad_y)
    right = min(width, math.ceil(x2 * width / 100) + pad_x)
    bottom = min(height, math.ceil(y2 * height / 100) + pad_y)
    return image.crop((left, top, right, bottom))


def write_yaml(path: Path, root: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # Forward slashes and JSON quoting keep the YAML valid on Windows/Linux.
    path.write_text(
        f"path: {json.dumps(root.resolve().as_posix(), ensure_ascii=False)}\n"
        "train: images/train\nval: images/val\ntest: images/test\n"
        "names:\n  0: arithmetic\n",
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path, help="Source train/ folder with images and json")
    parser.add_argument("output", type=Path, help="New output folder")
    parser.add_argument("--seed", type=int, default=20261020)
    parser.add_argument("--limit", type=int, default=0, help="Prepare only N pages for a smoke test")
    args = parser.parse_args()
    if args.output.resolve() == args.source.resolve():
        raise SystemExit("output must differ from source")

    image_by_stem = {p.stem.lower(): p for p in (args.source / "images").iterdir() if p.is_file()}
    annotation_by_stem = {p.stem.lower(): p for p in (args.source / "json").glob("*.json")}
    if image_by_stem.keys() != annotation_by_stem.keys():
        raise SystemExit("image/annotation pairing is incomplete; run audit_dataset.py")
    names = sorted(image_by_stem, key=lambda name: (not name.isdigit(), int(name) if name.isdigit() else name))
    rng = random.Random(args.seed)
    rng.shuffle(names)
    n_test = round(len(names) * 0.1)
    n_val = round(len(names) * 0.1)
    split_by_name = {name: "test" for name in names[:n_test]}
    split_by_name.update({name: "val" for name in names[n_test : n_test + n_val]})
    split_by_name.update({name: "train" for name in names[n_test + n_val :]})
    if args.limit:
        names = names[: args.limit]
    report: dict = {
        "seed": args.seed,
        "source": str(args.source.resolve()),
        "output": str(args.output.resolve()),
        "split_by_page": split_by_name,
        "processed_pages": Counter(),
        "detection_boxes": Counter(),
        "ocr_samples": Counter(),
        "ocr_augmentations": 0,
        "empty_texts_excluded": 0,
        "unsupported_texts_excluded": [],
    }
    ocr_lines: dict[str, dict[str, list[str]]] = {
        variant: {split: [] for split in ("train", "val", "test")}
        for variant in ("raw", "processed")
    }
    noise_rng = np.random.default_rng(args.seed)

    for name in names:
        split = split_by_name[name]
        source_image = image_by_stem[name]
        ann = json.loads(annotation_by_stem[name].read_text(encoding="utf-8"))
        with Image.open(source_image) as im:
            raw = ImageOps.exif_transpose(im).convert("RGB")
        expected = (ann["original_width"], ann["original_height"])
        if raw.size != expected:
            raise ValueError(f"{source_image.name}: oriented image {raw.size} != annotation {expected}")
        processed = enhance(raw)
        image_name = f"{name}.jpg"
        yolo_boxes = [bounds(box) for box in ann["boxes"]]
        for variant, image in (("raw", raw), ("processed", processed)):
            yolo_root = args.output / f"yolo_{variant}"
            save_jpeg(image, yolo_root / "images" / split / image_name)
            label_path = yolo_root / "labels" / split / f"{name}.txt"
            label_path.parent.mkdir(parents=True, exist_ok=True)
            label_path.write_text("\n".join(to_yolo(box) for box in yolo_boxes) + "\n", encoding="ascii")
        # Detection-only flips and noisy images are generated from training pages.
        if split == "train" and rng.random() < 0.25:
            target_root = args.output / "yolo_processed"
            save_jpeg(ImageOps.mirror(processed), target_root / "images" / split / f"{name}_flip.jpg")
            (target_root / "labels" / split / f"{name}_flip.txt").write_text(
                "\n".join(to_yolo(box, flipped=True) for box in yolo_boxes) + "\n", encoding="ascii"
            )
        if split == "train" and rng.random() < 0.25:
            target_root = args.output / "yolo_processed"
            save_jpeg(add_noise(processed, noise_rng), target_root / "images" / split / f"{name}_noise.jpg")
            (target_root / "labels" / split / f"{name}_noise.txt").write_text(
                "\n".join(to_yolo(box) for box in yolo_boxes) + "\n", encoding="ascii"
            )

        for index, (region, box) in enumerate(zip(ann["boxes"], yolo_boxes), start=1):
            text = normalized_text(str(region.get("text", "")))
            if not text:
                report["empty_texts_excluded"] += 1
                continue
            if not VALID_TEXT.fullmatch(text):
                report["unsupported_texts_excluded"].append({"image": source_image.name, "box": index, "text": text})
                continue
            crop_name = f"{name}_{index:03d}.jpg"
            raw_crop = crop_box(raw, box)
            for variant, crop in (("raw", raw_crop), ("processed", enhance(raw_crop))):
                ocr_root = args.output / f"ocr_{variant}"
                relative = Path("images") / split / crop_name
                save_jpeg(crop, ocr_root / relative)
                ocr_lines[variant][split].append(f"{relative.as_posix()}\t{text}")
            if split == "train" and rng.random() < 0.15:
                noise_name = f"{name}_{index:03d}_noise.jpg"
                relative = Path("images") / split / noise_name
                crop = enhance(raw_crop)
                save_jpeg(add_noise(crop, noise_rng), args.output / "ocr_processed" / relative)
                ocr_lines["processed"][split].append(f"{relative.as_posix()}\t{text}")
                report["ocr_augmentations"] += 1

        report["processed_pages"][split] += 1
        report["detection_boxes"][split] += len(yolo_boxes)
        if sum(report["processed_pages"].values()) % 50 == 0:
            print(f"prepared {sum(report['processed_pages'].values())}/{len(names)} pages", flush=True)

    for variant in ("raw", "processed"):
        yolo_root = args.output / f"yolo_{variant}"
        write_yaml(yolo_root / "data.yaml", yolo_root)
        ocr_root = args.output / f"ocr_{variant}"
        for split in ("train", "val", "test"):
            lines = ocr_lines[variant][split]
            (ocr_root / f"{split}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
            report["ocr_samples"][f"{variant}_{split}"] = len(lines)

    for field in ("processed_pages", "detection_boxes", "ocr_samples"):
        report[field] = dict(report[field])
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "manifest.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "split_by_page"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
