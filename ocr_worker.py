"""Run PaddleOCR in its own process with the verified Windows CUDA paths."""
import argparse
import os
import runpy
import sys
from pathlib import Path
from settings import LAB3, RUNTIME

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["train", "eval", "infer"])
    parser.add_argument("config")
    args = parser.parse_args()
    handles = []
    if os.name == "nt":
        for directory in (Path(sys.prefix) / "Lib/site-packages/nvidia").glob("*/bin"):
            handles.append(os.add_dll_directory(str(directory)))
    os.environ["PADDLEOCR_RECOGNITION_ONLY"] = "1"
    os.environ["NO_ALBUMENTATIONS_UPDATE"] = "1"
    repository = RUNTIME / "vendor/PaddleOCR-main"
    script = repository / "tools" / ("infer_rec.py" if args.mode == "infer" else args.mode + ".py")
    sys.path.insert(0, str(repository))
    sys.argv = [str(script), "-c", args.config]
    os.chdir(repository)
    runpy.run_path(str(script), run_name="__main__")

if __name__ == "__main__":
    main()
