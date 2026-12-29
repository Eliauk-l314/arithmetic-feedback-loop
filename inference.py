"""Page inference with separate Torch/Paddle processes and saved prediction snapshots."""
import json
import time
from pathlib import Path
import yaml
from PIL import Image, ImageDraw
from settings import ROOT, RUNTIME, write_json, gpu_lock
from train import run

def load_model(version):
    if not version or not all(c.isalnum() or c == "_" for c in version):
        raise ValueError("模型版本无效")
    path = ROOT / "models" / version / "model.json"
    if not path.exists():
        raise ValueError("模型尚未完成训练")
    return json.loads(path.read_text("utf-8"))

def predict(image, directory, version):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    model = load_model(version)
    start = time.perf_counter()
    with gpu_lock():
        compute_start = time.perf_counter()
        run([RUNTIME / "detect_for_demo.py", image, directory, "--weights", model["detector"]], directory / "detector.log")
        result = json.loads((directory / "detections.json").read_text("utf-8"))
        if result["detections"]:
            config = yaml.safe_load(Path(model["ocr_config"]).read_text("utf-8"))
            config["Global"].update({"checkpoints": model["recognizer"], "pretrained_model": None,
                                      "infer_img": str(directory / "crops"),
                                      "save_res_path": str(directory / "recognitions.txt")})
            config_path = directory / "recognizer.yml"
            config_path.write_text(yaml.safe_dump(config, allow_unicode=True, sort_keys=False), "utf-8")
            run([ROOT / "ocr_worker.py", "infer", config_path], directory / "recognizer.log")
            words = {}
            for line in (directory / "recognitions.txt").read_text("utf-8").splitlines():
                parts = line.rsplit("\t", 2)
                if len(parts) == 3:
                    words[Path(parts[0]).name] = (parts[1], float(parts[2]))
            for item in result["detections"]:
                item["text"], item["ocr_confidence"] = words.get(item["crop"], ("", 0.0))
        result["compute_seconds"] = time.perf_counter() - compute_start
    result.update({"model_version": version, "request_seconds": time.perf_counter() - start,
                   "timing_scope": "including subprocess/model loading and GPU-lock wait"})
    with Image.open(directory / "input.jpg") as source:
        display = source.convert("RGB")
    drawing = ImageDraw.Draw(display)
    for i, item in enumerate(result["detections"], 1):
        drawing.rectangle(item["box"], outline="#287A78", width=3)
        drawing.text((item["box"][0], max(0, item["box"][1] - 12)), str(i), fill="#174E50")
    display.save(directory / "annotated.jpg", quality=94)
    write_json(directory / "results.json", result)
    return result

def label_result(result):
    width, height = result["image_size"]
    regions = []
    for index, item in enumerate(result["detections"]):
        x1, y1, x2, y2 = item["box"]
        common = {"id": "region" + str(index), "to_name": "image", "original_width": width,
                  "original_height": height, "image_rotation": 0}
        regions.append({**common, "from_name": "boxes", "type": "rectanglelabels",
                        "value": {"x": x1 / width * 100, "y": y1 / height * 100,
                                  "width": (x2 - x1) / width * 100, "height": (y2 - y1) / height * 100,
                                  "rotation": 0, "rectanglelabels": ["算式"]}})
        regions.append({**common, "from_name": "transcription", "type": "textarea",
                        "value": {"text": [item.get("text", "")]}})
    return regions
