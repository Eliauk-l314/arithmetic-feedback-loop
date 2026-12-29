"""Relocate extracted models/datasets while retaining original provenance records."""
from pathlib import Path
import json
import sys
import yaml

ROOT = Path(__file__).resolve().parent

def main():
    from restore_datasets import restore
    restore()
    configuration = ROOT / "config.json"
    config = json.loads(configuration.read_text("utf-8"))
    config["python"] = sys.executable
    configuration.write_text(json.dumps(config, ensure_ascii=False, indent=2), "utf-8")
    runtime = ROOT / "runtime"
    dictionary = runtime / "vendor/PaddleOCR-main/ppocr/utils/dict/ppocrv5_dict.txt"
    for path in sorted((ROOT / "datasets").glob("*/data.yaml")):
        data = yaml.safe_load(path.read_text("utf-8"))
        data["path"] = str(path.parent / "yolo")
        path.write_text(yaml.safe_dump(data, allow_unicode=True), "utf-8")
    for path in sorted((ROOT / "models").glob("*/model.json")):
        model = json.loads(path.read_text("utf-8"))
        version = model["version"]
        model["detector"] = str(path.parent / "detector/weights/best.pt")
        model["recognizer"] = str(path.parent / "ocr/best_accuracy.pdparams")
        model["ocr_config"] = str(path.parent / "ocr_train.yml")
        path.write_text(json.dumps(model, ensure_ascii=False, indent=2), "utf-8")
        data_root = ROOT / "datasets" / version / "ocr"
        training_config = Path(model["ocr_config"])
        conf = yaml.safe_load(training_config.read_text("utf-8"))
        conf["Global"].update({"character_dict_path": str(dictionary),
                               "save_model_dir": str(path.parent / "ocr"),
                               "checkpoints": None, "pretrained_model": None})
        for group, split in [("Train", "train"), ("Eval", "val")]:
            conf[group]["dataset"].update({"data_dir": str(data_root), "label_file_list": [str(data_root / (split + ".txt"))]})
        training_config.write_text(yaml.safe_dump(conf, allow_unicode=True, sort_keys=False), "utf-8")
    print("Paths configured for", ROOT)

if __name__ == "__main__":
    main()
