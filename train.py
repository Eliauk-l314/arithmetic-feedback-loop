"""Sequential GPU orchestration and matched-budget query experiments."""
import argparse
import copy
import json
import math
import random
import re
import subprocess
import os
import uuid
from pathlib import Path
import shutil
import yaml
from settings import ROOT, LAB3, RUNTIME, PYTHON, CONFIG, STATE, write_json, sha256, now, gpu_lock, code_hash
from prepare import initialize, snapshot

def run(command, log):
    log.parent.mkdir(parents=True, exist_ok=True)
    environment = os.environ.copy()
    environment["PYTHONIOENCODING"] = "utf-8"
    with log.open("w", encoding="utf-8") as handle:
        result = subprocess.run([str(PYTHON), *map(str, command)], cwd=ROOT, env=environment,
                                stdout=handle, stderr=subprocess.STDOUT)
    if result.returncode:
        tail = log.read_text("utf-8", errors="replace")[-3500:]
        raise RuntimeError(f"Process exited {result.returncode}, log {log}\n{tail}")

def ocr_config(version, initial):
    base = RUNTIME / "ocr_base.yml" if (RUNTIME / "ocr_base.yml").exists() else LAB3 / "runs/ocr/raw_train.yml"
    config = yaml.safe_load(base.read_text("utf-8"))
    dataset = ROOT / "datasets" / version / "ocr"
    out = ROOT / "models" / version / "ocr"
    samples = len((dataset / "train.txt").read_text("utf-8").splitlines())
    config["Global"].update({"epoch_num": CONFIG["ocr_epochs"], "save_model_dir": str(out),
                              "pretrained_model": str(initial), "checkpoints": None,
                              "eval_batch_step": [0, max(1, math.ceil(samples / 32))],
                              "save_epoch_step": 1, "seed": CONFIG["seed"]})
    config["Global"]["character_dict_path"] = str(RUNTIME / "vendor/PaddleOCR-main/ppocr/utils/dict/ppocrv5_dict.txt")
    for name, split in [("Train", "train"), ("Eval", "val")]:
        config[name]["dataset"].update({"data_dir": str(dataset), "label_file_list": [str(dataset / (split + ".txt"))]})
        config[name]["loader"]["num_workers"] = 0
    path = ROOT / "models" / version / "ocr_train.yml"
    path.write_text(yaml.safe_dump(config, allow_unicode=True, sort_keys=False), "utf-8")
    return config, path

def evaluate_ocr(config, version, split):
    conf = copy.deepcopy(config)
    directory = ROOT / "models" / version
    conf["Global"].update({"checkpoints": str(directory / "ocr/best_accuracy"), "pretrained_model": None})
    conf["Eval"]["dataset"]["label_file_list"] = [str(ROOT / "datasets" / version / "ocr" / (split + ".txt"))]
    path = directory / ("ocr_" + split + ".yml")
    path.write_text(yaml.safe_dump(conf, allow_unicode=True, sort_keys=False), "utf-8")
    log = directory / ("ocr_" + split + ".log")
    run([ROOT / "ocr_worker.py", "eval", path], log)
    content = log.read_text("utf-8", errors="replace")
    final = content.rsplit("metric eval ***************", 1)[-1]
    matches = dict(re.findall(r"\b(acc|norm_edit_dis):\s*([0-9.]+)", final))
    if set(matches) != {"acc", "norm_edit_dis"}:
        raise RuntimeError("Missing OCR evaluation metrics in " + str(log))
    return {key: float(value) for key, value in matches.items()}

def train_version(version, pages, selected, strategy, parent):
    directory = ROOT / "models" / version
    marker = directory / "model.json"
    if marker.exists():
        model = json.loads(marker.read_text("utf-8"))
        assert model["train_pages"] == pages
        assert sha256(model["detector"]) == model["detector_sha256"]
        assert sha256(model["recognizer"]) == model["recognizer_sha256"]
        assert sha256(ROOT / "datasets" / version / "manifest.json") == model["dataset_sha256"]
        return model
    write_json(STATE / "progress.json", {"stage": "preparing", "version": version, "updated_at": now()})
    dataset = snapshot(version, pages, selected, strategy)
    directory.mkdir(parents=True, exist_ok=True)
    if (directory / "training_spec.json").exists():
        archive = directory / "interrupted_attempts" / uuid.uuid4().hex[:12]
        archive.mkdir(parents=True)
        shutil.copy2(directory / "training_spec.json", archive / "training_spec.json")
        if (directory / "code_snapshot").exists():
            shutil.copytree(directory / "code_snapshot", archive / "code_snapshot")
        if (directory / "detector_train.log").exists():
            shutil.copy2(directory / "detector_train.log", archive / "detector_train.log")
    initial_detector = Path(parent["detector"]) if parent else RUNTIME / "models/yolo11n.pt"
    initial_ocr = Path(parent["recognizer"]) if parent else RUNTIME / "models/PP-OCRv5_mobile_rec_pretrained.pdparams"
    spec = {"version": version, "parent": parent["version"] if parent else None,
            "public_pretrained_start": parent is None, "detector_initial_sha256": sha256(initial_detector),
            "ocr_initial_sha256": sha256(initial_ocr), "dataset_manifest_sha256": sha256(dataset / "manifest.json"),
            "config": CONFIG, "code_sha256": code_hash(), "started_at": now()}
    code_copy = directory / "code_snapshot"
    code_copy.mkdir(exist_ok=True)
    for path in ROOT.glob("*.py"):
        shutil.copy2(path, code_copy / path.name)
    write_json(directory / "training_spec.json", spec)
    with gpu_lock():
        detector_metrics = directory / "detector_metrics.json"
        if not detector_metrics.exists():
            write_json(STATE / "progress.json", {"stage": "training_yolo", "version": version, "updated_at": now()})
            run([ROOT / "detector_worker.py", "train", version, initial_detector], directory / "detector_train.log")
        config, path = ocr_config(version, initial_ocr)
        if not (directory / "ocr_training_complete.json").exists():
            write_json(STATE / "progress.json", {"stage": "training_ocr", "version": version, "updated_at": now()})
            run([ROOT / "ocr_worker.py", "train", path], directory / "ocr_train.log")
            write_json(directory / "ocr_training_complete.json", {"completed_at": now(), "epochs": CONFIG["ocr_epochs"]})
        write_json(STATE / "progress.json", {"stage": "evaluating", "version": version, "updated_at": now()})
        ocr_metrics = {split: evaluate_ocr(config, version, split) for split in ["val", "test"]}
    detector = json.loads(detector_metrics.read_text("utf-8"))
    model = {"version": version, "created_at": now(), "parent": spec["parent"], "strategy": strategy,
             "train_pages": pages, "added_pages": selected, "detector": detector["weight"],
             "recognizer": str(directory / "ocr/best_accuracy.pdparams"), "ocr_config": str(path),
             "dataset_version": version, "dataset_sha256": spec["dataset_manifest_sha256"],
             "code_sha256": spec["code_sha256"], "detector_metrics": detector, "ocr_metrics": ocr_metrics,
             "checkpoint_bytes": Path(detector["weight"]).stat().st_size + (directory / "ocr/best_accuracy.pdparams").stat().st_size}
    model["detector_sha256"] = sha256(model["detector"])
    model["recognizer_sha256"] = sha256(model["recognizer"])
    baseline_path = ROOT / "models/baseline_r0/model.json"
    baseline = json.loads(baseline_path.read_text("utf-8")) if baseline_path.exists() else model
    model["admission"] = {
        "detection_val": detector["val"]["map50"] >= baseline["detector_metrics"]["val"]["map50"] - .02,
        "recognition_val": ocr_metrics["val"]["acc"] >= baseline["ocr_metrics"]["val"]["acc"] - .02,
        "forward_latency": detector["forward_ms"] <= baseline["detector_metrics"]["forward_ms"] * 1.5}
    model["admitted"] = all(model["admission"].values())
    write_json(marker, model)
    print(json.dumps({"completed": version, "map50": detector["test"]["map50"],
                      "ocr_acc": ocr_metrics["test"]["acc"], "admitted": model["admitted"]}), flush=True)
    return model

def experiment():
    split = initialize()
    baseline = train_version("baseline_r0", split["initial_train"], [], "cold_start", None)
    for branch in ["feedback", "random"]:
        parent = baseline
        pages = split["initial_train"].copy()
        for round_number in [1, 2, 3]:
            version = f"{branch}_r{round_number}"
            selection_file = STATE / f"{version}_selection.json"
            candidates = sorted(set(split["candidate_pool"]) - set(pages))
            if selection_file.exists():
                selected = json.loads(selection_file.read_text("utf-8"))["selected"]
            elif branch == "feedback":
                candidate_file = STATE / f"{version}_candidates.json"
                scores_file = STATE / f"{version}_alerts.json"
                write_json(candidate_file, candidates)
                write_json(STATE / "progress.json", {"stage": "scoring_candidates", "version": version, "updated_at": now()})
                with gpu_lock():
                    run([ROOT / "detector_worker.py", "score", parent["detector"], candidate_file, scores_file],
                        ROOT / "logs" / (version + "_scoring.log"))
                alerts = json.loads(scores_file.read_text("utf-8"))
                # Query labels only after ranking model-generated warnings.
                alerts.sort(key=lambda item: (-item["uncertainty"], item["page"]))
                selected = [item["page"] for item in alerts[:CONFIG["round_pages"]]]
                write_json(selection_file, {"selected": selected, "parent": parent["version"],
                           "source": "offline_model_alert_replay", "ground_truth_used_for_selection": False})
            else:
                selected = random.Random(CONFIG["seed"] + round_number).sample(candidates, CONFIG["round_pages"])
                write_json(selection_file, {"selected": selected, "parent": parent["version"],
                           "source": "uniform_random", "ground_truth_used_for_selection": False})
            pages.extend(selected)
            parent = train_version(version, pages.copy(), selected, branch, parent)
    write_json(STATE / "progress.json", {"stage": "training_complete", "updated_at": now()})

if __name__ == "__main__":
    try:
        experiment()
    except Exception as error:
        write_json(STATE / "progress.json", {"stage": "failed", "message": str(error), "updated_at": now()})
        raise
