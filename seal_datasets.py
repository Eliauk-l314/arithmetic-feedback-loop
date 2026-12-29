"""Seal completed training inputs without changing their original provenance manifests."""
import json
from settings import ROOT, sha256, write_json, now


def main():
    for model_path in sorted((ROOT / "models").glob("*/model.json")):
        model = json.loads(model_path.read_text("utf-8"))
        directory = ROOT / "datasets" / model["dataset_version"]
        target = directory / "asset_checksums.json"
        files = sorted(path for group in ["yolo", "ocr"]
                       for path in (directory / group).rglob("*")
                       if path.is_file() and path.suffix != ".cache")
        hashes = {path.relative_to(directory).as_posix(): sha256(path) for path in files}
        if target.exists():
            assert json.loads(target.read_text("utf-8"))["files"] == hashes, str(target)
        else:
            write_json(target, {"sealed_at": now(), "version": model["version"],
                                "scope": "Post-training input seal; original manifest retained unchanged",
                                "manifest_sha256": sha256(directory / "manifest.json"), "files": hashes})
        print(model["version"], len(files), "files checked", flush=True)


if __name__ == "__main__":
    main()
