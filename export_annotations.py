"""Export reviewed Label Studio regions into YOLO and recognition training assets."""
from pathlib import Path
import json
import math
import shutil
import uuid
from PIL import Image
from settings import ROOT, STATE, write_json, now, sha256, RUNTIME
from database import connect
from label_studio import LabelStudio
import sys
sys.path.insert(0, str(RUNTIME))
from prepare_dataset import normalized_text, VALID_TEXT


def reviewed_bounds(value, width, height):
    """Rotate in image pixels before converting back to percentage coordinates."""
    x, y = float(value["x"]) * width / 100, float(value["y"]) * height / 100
    w, h = float(value["width"]) * width / 100, float(value["height"]) * height / 100
    angle = math.radians(float(value.get("rotation", 0)))
    if not all(math.isfinite(number) for number in [x, y, w, h, angle]) or w <= 0 or h <= 0:
        raise ValueError("人工标注包含无效的矩形坐标")
    cosine, sine = math.cos(angle), math.sin(angle)
    corners = [(x+dx*cosine-dy*sine, y+dx*sine+dy*cosine) for dx,dy in [(0,0),(w,0),(0,h),(w,h)]]
    x1, y1 = max(0, min(p[0] for p in corners)), max(0, min(p[1] for p in corners))
    x2, y2 = min(width, max(p[0] for p in corners)), min(height, max(p[1] for p in corners))
    if x2 <= x1 or y2 <= y1:
        raise ValueError("人工标注矩形超出图像范围")
    return x1/width*100, y1/height*100, x2/width*100, y2/height*100

def convert(task, image_path, destination):
    annotations = [item for item in task.get("annotations", []) if not item.get("was_cancelled")]
    if not annotations:
        return None
    annotation = max(annotations, key=lambda item: item.get("updated_at", item.get("created_at", "")))
    boxes = {}
    texts = {}
    for item in annotation.get("result", []):
        if item["type"] == "rectanglelabels":
            boxes[item["id"]] = item["value"]
        elif item["type"] == "textarea":
            texts[item["id"]] = "".join(item["value"].get("text", []))
    if not boxes:
        raise ValueError(f"Task {task['id']} has no reviewed boxes")
    key = "task_" + str(task["id"])
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "images").mkdir(exist_ok=True)
    (destination / "labels").mkdir(exist_ok=True)
    (destination / "crops").mkdir(exist_ok=True)
    target = destination / "images" / (key + ".jpg")
    shutil.copy2(image_path, target)
    yolo = []
    ocr = []
    excluded = 0
    with Image.open(image_path) as image:
        width, height = image.size
        for index, (region_id, value) in enumerate(boxes.items()):
            x1, y1, x2, y2 = reviewed_bounds(value, width, height)
            yolo.append(f"0 {(x1+x2)/200:.8f} {(y1+y2)/200:.8f} {(x2-x1)/100:.8f} {(y2-y1)/100:.8f}")
            text = normalized_text(texts.get(region_id, ""))
            if not text or not VALID_TEXT.fullmatch(text):
                excluded += 1
                continue
            relative = f"crops/{key}_{index:03d}.jpg"
            image.crop((max(0, math.floor(x1*width/100)-2), max(0, math.floor(y1*height/100)-2),
                        min(width, math.ceil(x2*width/100)+2), min(height, math.ceil(y2*height/100)+2))).save(destination / relative, quality=95)
            ocr.append(relative + "\t" + text)
    (destination / "labels" / (key + ".txt")).write_text("\n".join(yolo) + "\n", "ascii")
    return {"task_id": task["id"], "page": key, "image": str(target), "image_sha256": sha256(target),
            "boxes": len(boxes), "ocr_labels": ocr, "excluded_texts": excluded,
            "annotation_id": annotation["id"], "annotation_updated_at": annotation.get("updated_at", ""),
            "lead_time_seconds": annotation.get("lead_time"),
            "source": "reviewed_user_feedback", "meta": task.get("meta", {})}

def export_reviewed():
    tasks = LabelStudio().export()
    release = "reviewed_" + uuid.uuid4().hex[:12]
    directory = ROOT / "reviewed" / release
    directory.mkdir(parents=True)
    write_json(directory / "label_studio_export.json", tasks)
    accepted = []
    excluded = []
    for task in tasks:
        feedback_id = task.get("meta", {}).get("feedback_id")
        if feedback_id is None:
            continue
        if task.get("meta", {}).get("origin") == "integration_test":
            excluded.append({"task_id": task["id"], "reason": "integration_test"})
            continue
        with connect() as db:
            job = db.execute("SELECT jobs.* FROM jobs JOIN feedback ON feedback.job_id=jobs.id WHERE feedback.id=?", (feedback_id,)).fetchone()
        if job is None or job["evaluation_only"]:
            excluded.append({"task_id": task["id"], "reason": "unknown_or_locked_test"})
            continue
        result = convert(task, ROOT / "jobs" / job["id"] / "input.jpg", directory)
        if result:
            accepted.append(result)
    lines = [line for item in accepted for line in item["ocr_labels"]]
    (directory / "ocr_train.txt").write_text("\n".join(lines) + "\n", "utf-8")
    manifest = {"version": release, "created_at": now(), "pages": accepted,
                "excluded": excluded, "count": len(accepted), "ocr_samples": len(lines),
                "raw_export_sha256": sha256(directory / "label_studio_export.json")}
    write_json(directory / "manifest.json", manifest)
    # Mark reviewed only after the training assets and their manifest are durable.
    with connect() as db:
        for item in accepted:
            db.execute("UPDATE feedback SET status='reviewed' WHERE id=?", (item["meta"]["feedback_id"],))
    return manifest

if __name__ == "__main__":
    print(json.dumps(export_reviewed(), ensure_ascii=False, indent=2))
