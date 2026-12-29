"""Measure final-project fusion/pruning variants with the locked detection test set."""
import copy
import json
import statistics
from pathlib import Path
from settings import ROOT, write_json, gpu_lock, sha256

def benchmark(network, dtype):
    import torch
    network = network.cuda().eval()
    image = torch.zeros(1,3,512,512,device="cuda",dtype=dtype)
    blocks = []
    with torch.inference_mode():
        for _ in range(25):
            network(image)
        for _ in range(5):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(30):
                network(image)
            end.record()
            torch.cuda.synchronize()
            blocks.append(start.elapsed_time(end)/30)
    network.cpu()
    del image
    torch.cuda.empty_cache()
    return {"median_ms": statistics.median(blocks), "blocks_ms": blocks}

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("version", nargs="?", default="feedback_r3")
    args = parser.parse_args()
    metadata = json.loads((ROOT / "models" / args.version / "model.json").read_text("utf-8"))
    directory = ROOT / "optimizations" / args.version
    directory.mkdir(parents=True, exist_ok=True)
    source_hash = sha256(metadata["detector"])
    with gpu_lock():
        import torch
        from torch.nn.utils import prune
        import ultralytics
        from ultralytics import YOLO
        checkpoint = torch.load(metadata["detector"], map_location="cpu", weights_only=False)
        base = copy.deepcopy(checkpoint["model"]).float().eval()
        fused = copy.deepcopy(base).fuse().eval()
        sparse = copy.deepcopy(base)
        convolution_layers = [layer for layer in sparse.modules() if isinstance(layer, torch.nn.Conv2d)]
        prune.global_unstructured([(layer, "weight") for layer in convolution_layers], pruning_method=prune.L1Unstructured, amount=.15)
        for layer in convolution_layers:
            prune.remove(layer, "weight")
        sparse.fuse()
        variants = [("baseline_fp32", base, torch.float32), ("fused_fp32", fused, torch.float32),
                    ("pruned15_fused_fp16", sparse.half().eval(), torch.float16)]
        rows = []
        for name, network, dtype in variants:
            destination = directory / (name + ".pt")
            torch.save({"model": copy.deepcopy(network).cpu(), "train_args": checkpoint.get("train_args", {}),
                        "version": ultralytics.__version__, "epoch": -1}, destination)
            parameters = sum(parameter.numel() for parameter in network.parameters())
            parameter_bytes = sum(parameter.numel()*parameter.element_size() for parameter in network.parameters())
            layers = [layer for layer in network.modules() if isinstance(layer, torch.nn.Conv2d)]
            zero_fraction = sum(int((layer.weight == 0).sum()) for layer in layers)/sum(layer.weight.numel() for layer in layers)
            timing = benchmark(network, dtype)
            accuracy = YOLO(destination).val(data=str(ROOT / "datasets" / args.version / "data.yaml"), split="test",
                                             imgsz=512,batch=8,device=0,workers=0,half=dtype==torch.float16,
                                             plots=False,verbose=False,project=str(directory),name=name+"_test")
            rows.append({"variant": name, "checkpoint_bytes": destination.stat().st_size, "parameters": parameters,
                         "parameter_bytes": parameter_bytes, "zero_fraction": zero_fraction, "timing": timing,
                         "map50": float(accuracy.box.map50), "map50_95": float(accuracy.box.map)})
        result = {"model_version": args.version, "source_bytes": Path(metadata["detector"]).stat().st_size,
                  "source_sha256": source_hash, "source_storage_dtype": "FP16 training checkpoint",
                  "scope": "model-forward-only batch1 512x512; 25 warmups and 5x30 timed iterations; test58 pages",
                  "variants": rows}
        write_json(directory / "metrics.json", result)
    assert sha256(metadata["detector"]) == source_hash
    print(json.dumps(result,ensure_ascii=False,indent=2))

if __name__ == "__main__":
    main()
