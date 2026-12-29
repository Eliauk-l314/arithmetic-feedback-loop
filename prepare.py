"""Freeze source-page splits and build checksum-addressed training snapshots."""
from pathlib import Path
import json
import random
import shutil
import sys
from collections import Counter
from PIL import Image
import yaml
from settings import CONFIG, LAB3, RUNTIME, ROOT, STATE, sha256, write_json, now, code_hash

sys.path.insert(0, str(RUNTIME))
from prepare_dataset import bounds, normalized_text, crop_box, to_yolo, VALID_TEXT

def initialize():
    target = STATE / "splits.json"
    if target.exists():
        return json.loads(target.read_text("utf-8"))
    previous = json.loads((LAB3 / "prepared/manifest.json").read_text("utf-8"))
    split_map = previous["split_by_page"]
    test = sorted(page for page, split in split_map.items() if split == "test")
    pool = sorted(set(split_map) - set(test))
    random.Random(CONFIG["seed"]).shuffle(pool)
    cold = pool[:30]
    inventory = {}
    seen = {}
    for page, split in split_map.items():
        image = LAB3 / "prepared/yolo_raw/images" / split / f"{page}.jpg"
        annotation = Path(previous["source"]) / "json" / f"{page}.json"
        digest = sha256(image)
        if digest in seen:
            raise ValueError(f"Duplicate source pages {page} and {seen[digest]}; split must be reviewed")
        seen[digest] = page
        inventory[page] = {"image": str(image), "annotation": str(annotation),
                           "image_sha256": digest, "annotation_sha256": sha256(annotation),
                           "source": "existing_course_crowd_annotations"}
    result = {"seed": CONFIG["seed"], "created_at": now(), "cold_start": cold,
              "initial_train": cold[:24], "validation": cold[24:], "locked_test": test,
              "candidate_pool": pool[30:], "inventory": inventory,
              "annotation_protocol": "Retrospective replay of existing annotations; new human correction/timing recorded separately"}
    write_json(target, result)
    return result

def snapshot(version, train_pages, selected_pages, strategy):
    split = initialize()
    groups = {"train": train_pages, "val": split["validation"], "test": split["locked_test"]}
    sets = [set(group) for group in groups.values()]
    assert len(sets[0]) == len(train_pages)
    assert not any(sets[i] & sets[j] for i in range(3) for j in range(i + 1, 3))
    directory = ROOT / "datasets" / version
    marker = directory / "manifest.json"
    if marker.exists():
        existing = json.loads(marker.read_text("utf-8"))
        assert existing["pages"] == groups, "Frozen snapshot cannot be changed"
        return directory
    counts = Counter()
    entries = []
    for group, pages in groups.items():
        lines = []
        for page in pages:
            item = split["inventory"][page]
            image_path = Path(item["image"])
            annotation_path = Path(item["annotation"])
            assert sha256(image_path) == item["image_sha256"]
            assert sha256(annotation_path) == item["annotation_sha256"]
            annotation = json.loads(annotation_path.read_text("utf-8"))
            destination = directory / "yolo/images" / group / f"{page}.jpg"
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(image_path, destination)
            rectangles = [bounds(box) for box in annotation["boxes"]]
            label = directory / "yolo/labels" / group / f"{page}.txt"
            label.parent.mkdir(parents=True, exist_ok=True)
            label.write_text("\n".join(to_yolo(box) for box in rectangles) + "\n", "ascii")
            with Image.open(image_path) as image:
                for i, (region, rectangle) in enumerate(zip(annotation["boxes"], rectangles)):
                    text = normalized_text(str(region.get("text", "")))
                    if not text or not VALID_TEXT.fullmatch(text):
                        counts[group + "_excluded_texts"] += 1
                        continue
                    relative = Path("images") / group / f"{page}_{i:03d}.jpg"
                    crop = directory / "ocr" / relative
                    crop.parent.mkdir(parents=True, exist_ok=True)
                    crop_box(image, rectangle).convert("RGB").save(crop, quality=92, subsampling=0)
                    lines.append(relative.as_posix() + "\t" + text)
            counts[group + "_boxes"] += len(rectangles)
            entries.append({"page": page, "split": group, **item})
        counts[group + "_ocr"] = len(lines)
        (directory / "ocr" / f"{group}.txt").write_text("\n".join(lines) + "\n", "utf-8")
    data = {"path": str((directory / "yolo").resolve()), "train": "images/train", "val": "images/val",
            "test": "images/test", "names": {0: "arithmetic"}}
    (directory / "data.yaml").write_text(yaml.safe_dump(data, allow_unicode=True), "utf-8")
    manifest = {"version": version, "created_at": now(), "pages": groups,
                "selected_pages": selected_pages, "strategy": strategy, "counts": dict(counts),
                "provenance": "Existing course annotations replayed after query selection",
                "entries": entries, "code_sha256": code_hash()}
    write_json(marker, manifest)
    return directory

if __name__ == "__main__":
    data = initialize()
    path = snapshot("baseline_r0", data["initial_train"], [], "cold_start")
    print(json.dumps({"snapshot": str(path), "cold_pages": len(data["cold_start"]),
                      "train": len(data["initial_train"]), "val": len(data["validation"]),
                      "locked_test": len(data["locked_test"]), "pool": len(data["candidate_pool"])}, ensure_ascii=False))
