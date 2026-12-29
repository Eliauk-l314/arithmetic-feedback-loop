"""Independently check dataset separation, parent lineage and stored code/weight hashes."""
import hashlib
import json
from pathlib import Path
from settings import ROOT, STATE, sha256, write_json, now

def snapshot_hash(directory):
    digest = hashlib.sha256()
    for path in sorted(directory.glob("*.py")):
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()

def main():
    split = json.loads((STATE / "splits.json").read_text("utf-8"))
    groups = [set(split[key]) for key in ["initial_train", "validation", "locked_test", "candidate_pool"]]
    assert [len(group) for group in groups] == [24, 6, 58, 493]
    assert len(set.union(*groups)) == 581
    assert sum(map(len, groups)) == len(set.union(*groups))
    models = {}
    for path in sorted((ROOT / "models").glob("*/model.json")):
        model = json.loads(path.read_text("utf-8"))
        version = model["version"]
        directory = path.parent
        manifest = json.loads((ROOT / "datasets" / version / "manifest.json").read_text("utf-8"))
        specification = json.loads((directory / "training_spec.json").read_text("utf-8"))
        assert set(manifest["pages"]["train"]).isdisjoint(split["locked_test"])
        assert set(manifest["pages"]["train"]).isdisjoint(split["validation"])
        assert manifest["pages"]["test"] == split["locked_test"]
        assert manifest["pages"]["val"] == split["validation"]
        assert manifest["pages"]["train"] == model["train_pages"]
        assert sha256(ROOT / "datasets" / version / "manifest.json") == model["dataset_sha256"]
        for entry in manifest["entries"]:
            image = ROOT / "datasets" / version / "yolo/images" / entry["split"] / (entry["page"] + ".jpg")
            assert sha256(image) == entry["image_sha256"], str(image)
        seal_path = ROOT / "datasets" / version / "asset_checksums.json"
        if seal_path.exists():
            seal = json.loads(seal_path.read_text("utf-8"))
            assert seal["manifest_sha256"] == model["dataset_sha256"]
            for relative, expected in seal["files"].items():
                assert sha256(seal_path.parent / relative) == expected, relative
        weights = ("detector", "recognizer")
        packaged = any(Path(model[key]).is_file() for key in weights) or version in ('feedback_r3', 'human_81b544a39662')
        if packaged:
            for key in weights:
                assert sha256(model[key]) == model[key + "_sha256"]
        assert snapshot_hash(directory / "code_snapshot") == specification["code_sha256"]
        if model["parent"]:
            parent = json.loads((ROOT / "models" / model["parent"] / "model.json").read_text("utf-8"))
            assert specification["detector_initial_sha256"] == parent["detector_sha256"]
            assert specification["ocr_initial_sha256"] == parent["recognizer_sha256"]
        models[version] = {"pages": len(model["train_pages"]), "weight_hashes_passed": True if packaged else None,
                           "code_snapshot_hash_passed": True, "dataset_separation_passed": True,
                           "dataset_hash_passed": True, "parent_lineage_passed": True,
                           "source_image_hashes_passed": True, "asset_seal_passed": seal_path.exists()}
    expected_controlled = {"baseline_r0", *(f"{branch}_r{round_number}" for branch in ["feedback", "random"] for round_number in [1,2,3])}
    expected_final = expected_controlled | {"human_e3ea26fe2af5", "human_81b544a39662"}
    report = {"checked_at": now(), "source_page_split": [24,6,58,493], "models": models,
              "all_controlled_records_verified": expected_controlled.issubset(models),
              "all_nine_records_verified": expected_final.issubset(models),
              "weight_versions_verified": sorted(
                  version for version, details in models.items() if details["weight_hashes_passed"])}
    write_json(STATE / "data_model_audit.json", report)
    print(json.dumps(report, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
