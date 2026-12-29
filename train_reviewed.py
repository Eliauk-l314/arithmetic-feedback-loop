"""Create a revised dataset and train a new model from completed feedback tasks."""
from pathlib import Path
import argparse
import json
import shutil
import uuid
from settings import ROOT, write_json, now, sha256, code_hash
from inference import load_model
from prepare import initialize
from train import train_version

def merge_release(parent, release_name):
    if not all(c.isalnum() or c == "_" for c in release_name):
        raise ValueError("数据版本名称无效")
    release_dir = ROOT / "reviewed" / release_name
    release = json.loads((release_dir / "manifest.json").read_text("utf-8"))
    if not release["pages"]:
        raise ValueError("该版本尚无完成复核的图片")
    version = "human_" + uuid.uuid4().hex[:12]
    parent_dir = ROOT / "datasets" / parent["dataset_version"]
    manifest = json.loads((parent_dir / "manifest.json").read_text("utf-8"))
    split = initialize()
    image_index = {item["image_sha256"]: page for page,item in split["inventory"].items()}
    image_index.update({item["image_sha256"]: item["page"] for item in manifest["entries"]})
    image_index.update({item["original_image_sha256"]: item["page"] for item in manifest["entries"] if item.get("original_image_sha256")})
    # Match both the prepared course images and their original source files at the holdout boundary.
    for page in split["locked_test"] + split["validation"]:
        source_directory = Path(split["inventory"][page]["annotation"]).parent.parent / "images"
        for source in source_directory.glob(page + ".*"):
            if source.is_file():
                image_index[sha256(source)] = page
    assignments = []
    for item in sorted(release["pages"], key=lambda page: page.get("annotation_updated_at", "")):
        digest = item["meta"].get("image_sha256", item["image_sha256"])
        page = image_index.get(digest, item["page"])
        if page in split["locked_test"] or page in split["validation"]:
            raise ValueError("验证或测试页不能经反馈进入训练集")
        assignments.append((page, item))
        image_index[digest] = page
    target = ROOT / "datasets" / version
    shutil.copytree(parent_dir, target)
    (target / "manifest.json").unlink()
    # A new version receives its own input seal after training and review.
    (target / "asset_checksums.json").unlink(missing_ok=True)
    lines = (target / "ocr/train.txt").read_text("utf-8").splitlines()
    pages = manifest["pages"]["train"].copy()
    entries = manifest["entries"].copy()
    for page, item in assignments:
        if page not in pages:
            pages.append(page)
        # Correcting an existing page replaces its previous labels and crop records.
        lines = [line for line in lines if not line.startswith("images/train/" + page + "_")]
        entries = [entry for entry in entries if not (entry["page"] == page and entry["split"] == "train")]
        shutil.copy2(item["image"], target / "yolo/images/train" / (page + ".jpg"))
        shutil.copy2(release_dir / "labels" / (item["page"] + ".txt"), target / "yolo/labels/train" / (page + ".txt"))
        for i, line in enumerate(item["ocr_labels"]):
            source, text = line.split("\t", 1)
            name = f"{page}_human_{i:03d}.jpg"
            shutil.copy2(release_dir / source, target / "ocr/images/train" / name)
            lines.append("images/train/" + name + "\t" + text)
        entries.append({"page": page, "split": "train", "image_sha256": item["image_sha256"],
                        "source": "reviewed_user_feedback", "task_id": item["task_id"],
                        "annotation_id": item["annotation_id"], "original_image_sha256": item["meta"].get("image_sha256")})
    (target / "ocr/train.txt").write_text("\n".join(lines) + "\n", "utf-8")
    import yaml
    config = yaml.safe_load((target / "data.yaml").read_text("utf-8"))
    config["path"] = str(target / "yolo")
    (target / "data.yaml").write_text(yaml.safe_dump(config), "utf-8")
    manifest.update({"version": version, "parent": parent["dataset_version"], "created_at": now(),
                     "selected_pages": list(dict.fromkeys(page for page, item in assignments)), "strategy": "reviewed_user_feedback",
                     "entries": entries, "code_sha256": code_hash(), "review_release": release_name,
                     "review_release_sha256": sha256(release_dir / "manifest.json")})
    manifest["pages"]["train"] = pages
    manifest["counts"]["train_ocr"] = len(lines)
    manifest["counts"]["train_boxes"] = sum(len(path.read_text("ascii").splitlines()) for path in (target / "yolo/labels/train").glob("*.txt"))
    write_json(target / "manifest.json", manifest)
    return version, pages, manifest["selected_pages"]

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("release", help="reviewed_ 开头的数据版本名称")
    parser.add_argument("--parent", required=True)
    args = parser.parse_args()
    parent = load_model(args.parent)
    version, pages, selected = merge_release(parent, args.release)
    result = train_version(version, pages, selected, "reviewed_user_feedback", parent)
    write_json(ROOT / "state/progress.json",{"stage":"feedback_training_complete","version":version,"updated_at":now()})
    print(json.dumps({"version": result["version"], "admitted": result["admitted"]}, ensure_ascii=False))

if __name__ == "__main__":
    main()
