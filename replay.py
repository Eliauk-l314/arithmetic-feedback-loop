"""Re-evaluate a historical model after checking its dataset/configuration/code lineage."""
import argparse
import json
import re
import uuid
from pathlib import Path
import yaml
from settings import ROOT, write_json, sha256, gpu_lock, now
from train import run
from inference import load_model

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("version", nargs="?", default="baseline_r0")
    args = parser.parse_args()
    model = load_model(args.version)
    if not all(Path(model[key]).is_file() for key in ("detector", "recognizer")):
        parser.error("该版本的权重位于完整版")
    dataset = ROOT / "datasets" / model["dataset_version"]
    assert sha256(dataset / "manifest.json") == model["dataset_sha256"]
    assert sha256(model["detector"]) == model["detector_sha256"]
    assert sha256(model["recognizer"]) == model["recognizer_sha256"]
    output = ROOT / "replays" / (args.version + "_" + uuid.uuid4().hex[:10])
    output.mkdir(parents=True)
    config = yaml.safe_load(Path(model["ocr_config"]).read_text("utf-8"))
    config["Global"].update({"checkpoints": model["recognizer"], "pretrained_model": None})
    config["Eval"]["dataset"].update({"data_dir": str(dataset / "ocr"), "label_file_list": [str(dataset / "ocr/test.txt")]})
    config_path = output / "recognizer.yml"
    config_path.write_text(yaml.safe_dump(config, allow_unicode=True, sort_keys=False), "utf-8")
    with gpu_lock():
        run([ROOT / "detector_worker.py", "replay", args.version, output], output / "detector.log")
        run([ROOT / "ocr_worker.py", "eval", config_path], output / "recognizer.log")
    detection = json.loads((output / "detection.json").read_text("utf-8"))
    content = (output / "recognizer.log").read_text("utf-8", errors="replace").rsplit("metric eval ***************", 1)[-1]
    recognition = {key: float(value) for key,value in re.findall(r"\b(acc|norm_edit_dis):\s*([0-9.]+)", content)}
    assert set(recognition) == {"acc", "norm_edit_dis"}
    differences = {"map50": detection["map50"] - model["detector_metrics"]["test"]["map50"],
                    "ocr_acc": recognition["acc"] - model["ocr_metrics"]["test"]["acc"]}
    passed = all(abs(value) < 1e-4 for value in differences.values())
    report = {"version": args.version, "checked_at": now(), "detection": detection, "recognition": recognition,
              "differences": differences, "matched": passed, "dataset_sha256": model["dataset_sha256"],
              "code_sha256": model["code_sha256"]}
    write_json(output / "replay_result.json", report)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    assert passed, "Re-evaluation differs from the recorded metrics"

if __name__ == "__main__":
    main()
