"""Small user-operated labeling-cost experiment, isolated from training and locked evaluation."""
import argparse
import copy
import json
import math
import os
from pathlib import Path
import random
import shutil
import statistics
import subprocess
import uuid
import yaml
from PIL import Image
from settings import ROOT, STATE, RUNTIME, CONFIG, PYTHON, write_json, now, sha256
from label_studio import LabelStudio, LABEL_CONFIG
from inference import label_result, load_model
from export_annotations import reviewed_bounds, normalized_text, VALID_TEXT

EXPERIMENT = ROOT / "cost_experiment"


def run(command, log, environment):
    with log.open("w", encoding="utf-8") as output:
        process = subprocess.run([str(PYTHON), *map(str,command)],cwd=ROOT,env=environment,stdout=output,stderr=subprocess.STDOUT)
    if process.returncode:
        raise RuntimeError("成本实验预测失败，请查看 " + str(log))


def prepare():
    manifest_path = EXPERIMENT / "manifest.json"
    if manifest_path.exists():
        print(manifest_path.read_text("utf-8"))
        return
    EXPERIMENT.mkdir(exist_ok=True)
    split = json.loads((STATE / "splits.json").read_text("utf-8"))
    used = {page for path in (ROOT / "models").glob("*/model.json") for page in json.loads(path.read_text("utf-8"))["train_pages"]}
    # Include the in-flight reviewed page, which has not yet received a finished model marker.
    used.add("371")
    candidates = sorted(set(split["candidate_pool"]) - used)
    random.Random(20261125).shuffle(candidates)
    patches = []
    for page in candidates:
        entry = split["inventory"][page]
        original = json.loads(Path(entry["annotation"]).read_text("utf-8"))
        with Image.open(entry["image"]) as image:
            width,height = image.size
            truth = []
            for box in original["boxes"]:
                text = normalized_text(str(box.get("text","")))
                if not text or not VALID_TEXT.fullmatch(text):
                    continue
                x1,y1,x2,y2 = reviewed_bounds(box,width,height)
                if x2-x1 < 60 and y2-y1 < 12:
                    truth.append({"box":[x1/100*width,y1/100*height,x2/100*width,y2/100*height],"text":text})
            if len(truth) < 20:
                continue
            columns = []
            for item in sorted(truth,key=lambda item:item["box"][0]):
                group = next((group for group in columns if abs(item["box"][0]-statistics.mean(x["box"][0] for x in group)) < width*.07),None)
                if group is None:
                    columns.append([item])
                else:
                    group.append(item)
            columns = [group for group in columns if len(group)>=6]
            if not columns:
                continue
            chosen = sorted(max(columns,key=len),key=lambda item:item["box"][1])[:6]
            crop = [max(0,math.floor(min(item["box"][0] for item in chosen))-5),
                    max(0,math.floor(min(item["box"][1] for item in chosen))-5),
                    min(width,math.ceil(max(item["box"][2] for item in chosen))+5),
                    min(height,math.ceil(max(item["box"][3] for item in chosen))+5)]
            included = [item for item in truth if item["box"][0]>=crop[0] and item["box"][1]>=crop[1] and item["box"][2]<=crop[2] and item["box"][3]<=crop[3]]
            if not 6 <= len(included) <= 8:
                continue
            patch_id = chr(65+len(patches))
            image_id = uuid.uuid4().hex
            directory = ROOT / "jobs" / image_id
            directory.mkdir()
            image.crop(tuple(crop)).convert("RGB").save(directory / "input.jpg",quality=95)
            patches.append({"patch":patch_id,"source_page":page,"source_image_sha256":entry["image_sha256"],
                            "source_annotation_sha256":entry["annotation_sha256"],"crop_pixels":crop,
                            "image_id":image_id,"image":str(directory / "input.jpg"),
                            "reference":[{"box":[item["box"][0]-crop[0],item["box"][1]-crop[1],item["box"][2]-crop[0],item["box"][3]-crop[1]],"text":item["text"]} for item in included]})
        if len(patches)==3:
            break
    assert len(patches)==3
    model = load_model("feedback_r3")
    environment = {**os.environ,"PYTHONIOENCODING":"utf-8","LAB3_FORCE_CPU":"1","OMP_NUM_THREADS":"2","MKL_NUM_THREADS":"2"}
    all_crops = EXPERIMENT / "ocr_crops"
    all_crops.mkdir()
    for patch in patches:
        output = EXPERIMENT / patch["patch"]
        output.mkdir()
        run([RUNTIME / "detect_for_demo.py",patch["image"],output,"--weights",model["detector"]],output / "detector.log",environment)
        result = json.loads((output / "detections.json").read_text("utf-8"))
        for detection in result["detections"]:
            name = patch["patch"] + "_" + detection["crop"]
            shutil.copy2(output / "crops" / detection["crop"],all_crops / name)
            detection["crop"] = name
        patch["prediction"] = result
    configuration = yaml.safe_load(Path(model["ocr_config"]).read_text("utf-8"))
    configuration["Global"].update({"use_gpu":False,"checkpoints":model["recognizer"],"pretrained_model":None,
                                     "infer_img":str(all_crops),"save_res_path":str(EXPERIMENT / "recognitions.txt"),"cpu_threads":2,"enable_mkldnn":False})
    path = EXPERIMENT / "recognizer.yml"
    path.write_text(yaml.safe_dump(configuration,allow_unicode=True,sort_keys=False),"utf-8")
    run([ROOT / "ocr_worker.py","infer",path],EXPERIMENT / "recognizer.log",environment)
    words = {}
    for line in (EXPERIMENT / "recognitions.txt").read_text("utf-8").splitlines():
        name,text,score = line.rsplit("\t",2)
        words[Path(name).name] = text,float(score)
    for patch in patches:
        for detection in patch["prediction"]["detections"]:
            detection["text"],detection["ocr_confidence"] = words.get(detection["crop"],("",0))
    client = LabelStudio()
    label_config = LABEL_CONFIG.replace("<View>",'<View><Header value="框出每个完整可见的算式并填写图中文字。有预测时只需纠错，检查后提交。"/>')
    project = client.request("POST","/api/projects/",json={"title":"预标注成本对照 小规模试验 20261125","label_config":label_config})
    order = [(0,"manual"),(1,"assisted"),(2,"manual"),(0,"assisted"),(1,"manual"),(2,"assisted")]
    tasks = []
    for step,(index,condition) in enumerate(order,1):
        patch = patches[index]
        task = {"data":{"image":f"http://127.0.0.1:{CONFIG['port']}/assets/{patch['image_id']}/input.jpg","步骤":step,"方式":"从零标注" if condition=="manual" else "预标注纠错"},
                "meta":{"purpose":"annotation_cost_comparison","patch":patch["patch"],"condition":condition,"step":step,"source_page":patch["source_page"],"exclude_from_training":True}}
        if condition=="assisted":
            task["predictions"] = [{"model_version":"feedback_r3","result":label_result(patch["prediction"])}]
        tasks.append(task)
    imported = client.request("POST",f"/api/projects/{project['id']}/import",params={"return_task_ids":"true"},json=tasks)
    assert len(imported["task_ids"])==6
    manifest = {"created_at":now(),"project_id":project["id"],"model_version":"feedback_r3","prediction_device":"CPU",
                "purpose":"Small paired pilot, not a full-page or multi-user cost study","reference_source":"Existing course crowd annotations, not independently adjudicated gold labels",
                "source_pages_excluded_from_training_and_locked_test":True,"patches":patches,
                "tasks":[{"id":task_id,"patch":patches[index]["patch"],"condition":condition,"step":step} for step,(task_id,(index,condition)) in enumerate(zip(imported["task_ids"],order),1)]}
    write_json(manifest_path,manifest)
    print(json.dumps({"project":project["id"],"tasks":manifest["tasks"],"reference_regions":[len(p["reference"]) for p in patches]},ensure_ascii=False,indent=2))


def evaluate(offline=False, directory=None):
    experiment = Path(directory) if directory is not None else EXPERIMENT
    manifest = json.loads((experiment / "manifest.json").read_text("utf-8"))
    export_path = experiment / "submitted_export.json"
    if offline:
        exported = json.loads(export_path.read_text("utf-8"))
    else:
        exported = LabelStudio().request("GET",f"/api/projects/{manifest['project_id']}/export",
                                         params={"exportType":"JSON","download_all_tasks":"true"})
        write_json(export_path,exported)
    by_id = {task["id"]:task for task in exported}
    patches = {patch["patch"]:patch for patch in manifest["patches"]}
    rows = []
    pending = []
    for assignment in manifest["tasks"]:
        task = by_id[assignment["id"]]
        annotations = [item for item in task["annotations"] if not item.get("was_cancelled")]
        if not annotations:
            pending.append(assignment["id"])
            continue
        annotation = max(annotations,key=lambda item:item.get("updated_at",item.get("created_at","")))
        patch = patches[assignment["patch"]]
        width,height = patch["prediction"]["image_size"]
        predicted = []
        texts = {item["id"]:normalized_text("".join(item["value"].get("text",[]))) for item in annotation["result"] if item["type"]=="textarea"}
        for item in annotation["result"]:
            if item["type"]!="rectanglelabels":
                continue
            x1,y1,x2,y2 = reviewed_bounds(item["value"],width,height)
            predicted.append({"box":[x1/100*width,y1/100*height,x2/100*width,y2/100*height],"text":texts.get(item["id"],"")})
        pairs = []
        for i,prediction in enumerate(predicted):
            a = prediction["box"]
            for j,reference in enumerate(patch["reference"]):
                b = reference["box"]
                intersection = max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
                union = (a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-intersection
                if union and intersection/union>=.5:
                    pairs.append((intersection/union,i,j))
        used_predictions,used_references = set(),set()
        text_correct = 0
        for overlap,i,j in sorted(pairs,reverse=True):
            if i in used_predictions or j in used_references:
                continue
            used_predictions.add(i)
            used_references.add(j)
            text_correct += predicted[i]["text"]==patch["reference"][j]["text"]
        reference_count = len(patch["reference"])
        rows.append({**assignment,"annotation_id":annotation["id"],"lead_time_seconds":annotation["lead_time"],
                     "reference_regions":reference_count,"submitted_regions":len(predicted),
                     "matched_regions":len(used_references),"missed_regions":reference_count-len(used_references),
                     "unmatched_submitted_regions":len(predicted)-len(used_predictions),"correct_region_texts":text_correct})
    if pending:
        print(json.dumps({"completed":len(rows),"pending_task_ids":pending},ensure_ascii=False))
        return
    summary = {}
    for condition in ["manual","assisted"]:
        subset = [row for row in rows if row["condition"]==condition]
        total = sum(row["reference_regions"] for row in subset)
        summary[condition] = {"tasks":len(subset),"mean_seconds":statistics.mean(row["lead_time_seconds"] for row in subset),
                              "median_seconds":statistics.median(row["lead_time_seconds"] for row in subset),
                              "reference_regions":total,"missed_regions":sum(row["missed_regions"] for row in subset),
                              "miss_rate":sum(row["missed_regions"] for row in subset)/total,
                              "region_text_accuracy":sum(row["correct_region_texts"] for row in subset)/total}
    saving = 1-summary["assisted"]["mean_seconds"]/summary["manual"]["mean_seconds"]
    result = {"checked_at":now(),"project_id":manifest["project_id"],"rows":rows,"summary":summary,
              "mean_time_reduction_fraction":saving,"raw_export_sha256":sha256(export_path),
              "scope":"One user, three paired six-equation crops; mixed order; possible practice effects; reference crowd labels not independently adjudicated; not full-page or population evidence",
              "matching":"Greedy one-to-one IoU>=0.50, normalized exact region-text matching",
              "used_for_training":False,"locked_test_used":False}
    write_json(experiment / "results.json",result)
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode",choices=["prepare","evaluate"])
    parser.add_argument("--offline",action="store_true")
    parser.add_argument("--experiment-dir", type=Path, help="用于重算指定目录下的离线统计")
    arguments = parser.parse_args()
    if arguments.experiment_dir and (arguments.mode != "evaluate" or not arguments.offline):
        parser.error("--experiment-dir 仅与 evaluate --offline 同时使用")
    if arguments.mode=="prepare":
        prepare()
    else:
        evaluate(arguments.offline, arguments.experiment_dir)
