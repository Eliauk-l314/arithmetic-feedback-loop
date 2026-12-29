"""Regression check for the actual Windows locked-byte access failure."""
import argparse
import json
import subprocess
import time
from pathlib import Path
from tempfile import TemporaryDirectory
import settings

def child(directory, name):
    settings.STATE = Path(directory)
    started = time.monotonic()
    settings.write_json(settings.STATE / (name + "_started.json"), {"time": started})
    with settings.gpu_lock():
        entered = time.monotonic()
        settings.write_json(settings.STATE / (name + "_entered.json"), {"time": entered})
        if name == "first":
            deadline = time.monotonic() + 20
            while not (settings.STATE / "second_started.json").exists():
                if time.monotonic() > deadline:
                    raise TimeoutError("Second lock process did not start")
                time.sleep(.05)
        time.sleep(1.5)
        exited = time.monotonic()
    settings.write_json(settings.STATE / (name + ".json"), {"started": started, "entered": entered, "exited": exited})

def main():
    with TemporaryDirectory(prefix="lock_check_", dir=settings.STATE) as folder:
        command = [str(settings.PYTHON), str(Path(__file__).resolve()), "--child", folder]
        first = subprocess.Popen(command + ["first"])
        deadline = time.monotonic() + 20
        while not (Path(folder) / "first_entered.json").exists():
            if time.monotonic() > deadline:
                first.terminate()
                raise TimeoutError("First lock process did not start")
            time.sleep(.05)
        second = subprocess.Popen(command + ["second"])
        assert first.wait(timeout=20) == second.wait(timeout=20) == 0
        a = json.loads((Path(folder) / "first.json").read_text("utf-8"))
        b = json.loads((Path(folder) / "second.json").read_text("utf-8"))
        assert b["entered"] >= a["exited"]
        assert b["entered"] - b["started"] > 0.5
        settings.write_json(settings.STATE / "lock_acceptance.json", {"passed": True, "first": a, "second": b})
        print("Cross-process lock wait and release passed")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--child", nargs=2)
    args = parser.parse_args()
    if args.child:
        child(*args.child)
    else:
        main()
