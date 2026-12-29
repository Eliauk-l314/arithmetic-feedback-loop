"""Train/evaluate YOLO or score unlabelled candidate pages."""
import argparse
import json
import statistics
import time
import os
from pathlib import Path
from settings import ROOT, LAB3, CONFIG, write_json
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / "state/ultralytics"))
from ultralytics import YOLO
import torch

def train(version, initial):
    dataset = ROOT / "datasets" / version
    out = ROOT / "models" / version
    last = out / "detector/weights/last.pt"
    if last.exists():
        model = YOLO(last)
        model.train(resume=True)
    else:
        model = YOLO(initial)
        model.train(data=str(dataset / "data.yaml"), epochs=CONFIG["yolo_epochs"],
                imgsz=CONFIG["image_size"], batch=8, device=0, workers=0,
                project=str(out), name="detector", exist_ok=False, seed=CONFIG["seed"],
                deterministic=True, optimizer="AdamW", lr0=0.001, warmup_epochs=1,
                plots=False, cache=False, mosaic=0, mixup=0, copy_paste=0,
                fliplr=0, flipud=0, hsv_h=0, hsv_s=0, hsv_v=0,
                translate=0, scale=0, degrees=0, perspective=0)
    best = Path(model.trainer.best)
    result = {"weight": str(best)}
    for split in ["val", "test"]:
        metrics = YOLO(best).val(data=str(dataset / "data.yaml"), split=split, imgsz=512,
                                 batch=8, device=0, workers=0, plots=False, verbose=False,
                                 project=str(out), name="evaluation_" + split)
        result[split] = {"precision": float(metrics.box.mp), "recall": float(metrics.box.mr),
                         "map50": float(metrics.box.map50), "map50_95": float(metrics.box.map)}
    network = YOLO(best).model.float().eval().cuda()
    network.fuse()
    image = torch.zeros(1, 3, 512, 512, device="cuda")
    times = []
    with torch.inference_mode():
        for _ in range(25):
            network(image)
        for _ in range(5):
            start = torch.cuda.Event(enable_timing=True)
            stop = torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(30):
                network(image)
            stop.record()
            torch.cuda.synchronize()
            times.append(start.elapsed_time(stop) / 30)
    result["forward_ms"] = statistics.median(times)
    result["forward_blocks_ms"] = times
    result["timing_scope"] = "fused FP32 model forward, batch 1, 512x512, 25 warmups, 5x30 iterations"
    result["bytes"] = best.stat().st_size
    write_json(out / "detector_metrics.json", result)

def score(weight, pages_file, output):
    split = json.loads((ROOT / "state/splits.json").read_text("utf-8"))
    pages = json.loads(Path(pages_file).read_text("utf-8"))
    paths = [split["inventory"][page]["image"] for page in pages]
    model = YOLO(weight)
    scores = []
    # A Python list is eagerly loaded by Ultralytics; slice before passing it in.
    for offset in range(0, len(paths), 8):
        batch_paths = paths[offset:offset + 8]
        predictions = model.predict(batch_paths, imgsz=512, conf=0.10, batch=8, rect=False, device=0, verbose=False)
        for page, prediction in zip(pages[offset:offset + 8], predictions):
            values = prediction.boxes.conf.cpu().tolist()
            uncertainty = 1.0 - statistics.mean(values) if values else 1.0
            scores.append({"page": page, "uncertainty": uncertainty, "predicted_regions": len(values),
                           "selection_uses_ground_truth": False, "alert_source": "model_low_confidence"})
        print(f"scored {len(scores)}/{len(pages)} pages", flush=True)
    write_json(output, scores)

def analyze(version):
    model_path = ROOT / "models" / version
    model = json.loads((model_path / "model.json").read_text("utf-8"))
    dataset = ROOT / "datasets" / version / "yolo"
    summary = {"true_positive": 0, "false_positive": 0, "missed_region": 0, "pages": []}
    detector = YOLO(model["detector"])
    for path in sorted((dataset / "images/test").glob("*.jpg")):
        result = detector.predict(str(path), conf=.25, imgsz=512, device=0, verbose=False)[0]
        height, width = result.orig_shape
        truth = []
        for line in (dataset / "labels/test" / (path.stem + ".txt")).read_text("ascii").splitlines():
            _, x, y, w, h = map(float, line.split())
            truth.append(((x-w/2)*width, (y-h/2)*height, (x+w/2)*width, (y+h/2)*height))
        matched = set()
        predictions = sorted(zip(result.boxes.conf.cpu().tolist(), result.boxes.xyxy.cpu().tolist()), reverse=True)
        for confidence, box in predictions:
            best, best_index = 0, None
            for i, target in enumerate(truth):
                if i in matched:
                    continue
                intersection = max(0, min(box[2], target[2])-max(box[0], target[0])) * max(0, min(box[3], target[3])-max(box[1], target[1]))
                area = (box[2]-box[0])*(box[3]-box[1]) + (target[2]-target[0])*(target[3]-target[1])-intersection
                overlap = intersection / area if area else 0
                if overlap > best:
                    best, best_index = overlap, i
            if best >= .5:
                matched.add(best_index)
        counts = {"page": path.stem, "true_positive": len(matched),
                  "false_positive": len(predictions)-len(matched), "missed_region": len(truth)-len(matched)}
        summary["pages"].append(counts)
        for key in ["true_positive", "false_positive", "missed_region"]:
            summary[key] += counts[key]
    summary["method"] = "Confidence-ordered greedy one-to-one matching; conf0.25 and IoU0.50"
    write_json(model_path / "detection_error_analysis.json", summary)

def replay(version, destination):
    model = json.loads((ROOT / "models" / version / "model.json").read_text("utf-8"))
    output = Path(destination)
    metrics = YOLO(model["detector"]).val(data=str(ROOT / "datasets" / version / "data.yaml"),
                                          split="test", imgsz=512, batch=8, device=0, workers=0,
                                          plots=False, verbose=False, project=str(output), name="detector")
    write_json(output / "detection.json", {"map50": float(metrics.box.map50),
               "map50_95": float(metrics.box.map), "precision": float(metrics.box.mp), "recall": float(metrics.box.mr)})

def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="mode", required=True)
    command = sub.add_parser("train")
    command.add_argument("version")
    command.add_argument("initial")
    command = sub.add_parser("score")
    command.add_argument("weight")
    command.add_argument("pages")
    command.add_argument("output")
    command = sub.add_parser("analyze")
    command.add_argument("version")
    command = sub.add_parser("replay")
    command.add_argument("version")
    command.add_argument("output")
    args = parser.parse_args()
    if args.mode == "train":
        train(args.version, args.initial)
    elif args.mode == "score":
        score(args.weight, args.pages, args.output)
    elif args.mode == "analyze":
        analyze(args.version)
    else:
        replay(args.version, args.output)

if __name__ == "__main__":
    main()
