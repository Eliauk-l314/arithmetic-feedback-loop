"""Restore paths for byte-identical dataset files stored once in the ZIP."""

import hashlib
import json
from pathlib import Path
import shutil
from tempfile import NamedTemporaryFile

ROOT = Path(__file__).resolve().parent


def sha256(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def dataset_path(relative):
    path = (ROOT / relative).resolve()
    if not path.is_relative_to(ROOT / "datasets"):
        raise ValueError(f"Invalid dataset asset path: {relative}")
    return path


def restore():
    map_path = ROOT / "dataset_duplicate_paths.json"
    if not map_path.is_file():
        return
    groups = json.loads(map_path.read_text("utf-8"))["groups"]
    restored = 0
    for group in groups:
        source = dataset_path(group["source"])
        expected = group["sha256"]
        if sha256(source) != expected:
            raise ValueError(f"Dataset source failed verification: {source}")
        for relative in group["copies"]:
            destination = dataset_path(relative)
            if destination.exists():
                if sha256(destination) != expected:
                    raise ValueError(f"Existing dataset file failed verification: {destination}")
                continue
            destination.parent.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile(dir=destination.parent, delete=False) as file:
                temporary = Path(file.name)
            try:
                shutil.copyfile(source, temporary)
                temporary.replace(destination)
            finally:
                temporary.unlink(missing_ok=True)
            restored += 1
    print(f"Dataset paths restored: {restored}")


if __name__ == "__main__":
    restore()
