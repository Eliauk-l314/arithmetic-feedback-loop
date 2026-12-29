"""Generate charts and auditable round ledgers from completed model records."""
from pathlib import Path
import json
import csv
import copy
import re
import yaml
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from settings import ROOT, CONFIG, STATE, write_json, gpu_lock
from train import run

def figures(models, out):
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    initial = next(model for model in models if model["version"] == "baseline_r0")
    for strategy, label, color in [("feedback", "预警选样", "#287a78"), ("random", "随机选样", "#ba8755")]:
        selected = [initial] + [model for model in models if model["strategy"] == strategy]
        selected.sort(key=lambda model: len(model["train_pages"]))
        x = [len(model["train_pages"]) for model in selected]
        axes[0].plot(x, [model["detector_metrics"]["test"]["map50"] for model in selected], marker="o", label=label, color=color)
        axes[1].plot(x, [model["ocr_metrics"]["test"]["acc"] for model in selected], marker="o", label=label, color=color)
    for axis, title in zip(axes, ["检测 mAP@0.5", "文本整式完全匹配准确率"]):
        axis.set(xlabel="累计训练页数", ylabel=title, ylim=(0, 1.02))
        axis.grid(alpha=.2)
        axis.legend()
    fig.savefig(out / "evolution.png", dpi=200)
    plt.close(fig)
    fig, axis = plt.subplots(figsize=(8, 4.5), layout="constrained")
    for model in models:
        marker = "s" if model["strategy"] == "random" else "o"
        axis.scatter(model["detector_metrics"]["forward_ms"], model["detector_metrics"]["test"]["map50"], marker=marker, s=50)
        axis.annotate(model["version"], (model["detector_metrics"]["forward_ms"], model["detector_metrics"]["test"]["map50"]), fontsize=8, xytext=(5, 4), textcoords="offset points")
    axis.set(xlabel="融合FP32模型前向耗时 ms/张", ylabel="mAP@0.5", ylim=(0, 1.03))
    axis.grid(alpha=.2)
    fig.savefig(out / "accuracy_latency.png", dpi=200)
    plt.close(fig)

def detailed(model):
    directory = ROOT / "models" / model["version"]
    if not (directory / "detection_error_analysis.json").exists():
        with gpu_lock():
            run([ROOT / "detector_worker.py", "analyze", model["version"]], directory / "error_analysis.log")
    # Reuse official OCR inference for per-error inspection on labelled crops.
    target = directory / "test_recognitions.txt"
    if not target.exists() or not (directory / "recognition_error_analysis.json").exists():
        conf = yaml.safe_load(Path(model["ocr_config"]).read_text("utf-8"))
        conf["Global"].update({"checkpoints": model["recognizer"], "pretrained_model": None,
                                  "infer_img": str(ROOT / "datasets" / model["version"] / "ocr/images/test"),
                                  "save_res_path": str(target)})
        path = directory / "ocr_error_analysis.yml"
        path.write_text(yaml.safe_dump(conf, allow_unicode=True, sort_keys=False), "utf-8")
        with gpu_lock():
            run([ROOT / "ocr_worker.py", "infer", path], directory / "ocr_error_analysis.log")
    predictions = {}
    for line in target.read_text("utf-8").splitlines():
        parts = line.rsplit("\t", 2)
        if len(parts) == 3:
            predictions[Path(parts[0]).name] = parts[1]
    errors = {"correct": 0, "operator_or_punctuation": 0, "length_change": 0, "digit_substitution": 0, "missing_output": 0}
    examples = []
    truth = ROOT / "datasets" / model["version"] / "ocr/test.txt"
    for line in truth.read_text("utf-8").splitlines():
        name, expected = line.split("\t", 1)
        actual = predictions.get(Path(name).name)
        if actual is None:
            category = "missing_output"
        elif actual == expected:
            category = "correct"
        elif re.sub(r"[0-9]", "", actual) != re.sub(r"[0-9]", "", expected):
            category = "operator_or_punctuation"
        elif len(actual) != len(expected):
            category = "length_change"
        else:
            category = "digit_substitution"
        errors[category] += 1
        if category != "correct":
            examples.append({"image": name, "expected": expected, "prediction": actual, "category": category})
    write_json(directory / "recognition_error_analysis.json", {"counts": errors, "examples": examples,
                "scope": "official single-crop inference; may differ from batched evaluation due to resize path"})

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--detailed", action="store_true")
    args = parser.parse_args()
    models = [json.loads(path.read_text("utf-8")) for path in (ROOT / "models").glob("*/model.json")]
    models.sort(key=lambda model: model["created_at"])
    if not models:
        raise RuntimeError("No completed models")
    out = ROOT / "reports"
    out.mkdir(exist_ok=True)
    records = []
    for model in models:
        manifest = json.loads((ROOT / "datasets" / model["version"] / "manifest.json").read_text("utf-8"))
        records.append({"version": model["version"], "strategy": model["strategy"], "train_pages": len(model["train_pages"]),
                        "train_regions": manifest["counts"]["train_boxes"], "train_ocr": manifest["counts"]["train_ocr"],
                        "map50": model["detector_metrics"]["test"]["map50"], "map50_95": model["detector_metrics"]["test"]["map50_95"],
                        "ocr_acc": model["ocr_metrics"]["test"]["acc"], "forward_ms": model["detector_metrics"]["forward_ms"],
                        "checkpoint_bytes": model["checkpoint_bytes"], "admitted": model["admitted"],
                        "dataset_sha256": model["dataset_sha256"], "code_sha256": model["code_sha256"]})
    write_json(out / "round_ledger.json", records)
    with (out / "round_ledger.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    figures([model for model in models if model["strategy"] in {"cold_start","feedback","random"}], out)
    if args.detailed:
        selected = [model for model in models if model["version"] in {"baseline_r0", "feedback_r3", "random_r3"}]
        for model in models:
            directory = ROOT / "models" / model["version"]
            if model not in selected and not (directory / "detection_error_analysis.json").exists():
                with gpu_lock():
                    run([ROOT / "detector_worker.py", "analyze", model["version"]], directory / "error_analysis.log")
        for model in selected:
            detailed(model)
    print(json.dumps(records, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
