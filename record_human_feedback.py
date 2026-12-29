"""Record an actual user submission and its public-API export without inventing corrections."""
import json
from pathlib import Path
from label_studio import LabelStudio
from settings import ROOT, STATE, write_json, sha256, now


def main():
    releases = []
    for path in (ROOT / "reviewed").glob("*/manifest.json"):
        manifest = json.loads(path.read_text("utf-8"))
        if any(item.get("meta",{}).get("feedback_id") == 3 for item in manifest["pages"]):
            releases.append((manifest["created_at"],path,manifest))
    _, path, release = max(releases)
    task = LabelStudio().request("GET", "/api/tasks/3/")
    annotation = max(task["annotations"],key=lambda item:item.get("updated_at",item.get("created_at","")))
    original = task["predictions"][0]["result"]
    revised = annotation["result"]
    old_boxes = {item["id"] for item in original if item["type"] == "rectanglelabels"}
    new_boxes = {item["id"] for item in revised if item["type"] == "rectanglelabels"}
    old_texts = {item["id"]:item["value"].get("text",[]) for item in original if item["type"] == "textarea"}
    new_texts = {item["id"]:item["value"].get("text",[]) for item in revised if item["type"] == "textarea"}
    assert task["meta"]["origin"] == "web_user" and len(old_boxes) == 33 and len(new_boxes) == 32
    assert not any("钟45" in text for texts in new_texts.values() for text in texts)
    report = {"checked_at":now(), "feedback_id":3,"task_id":3,"annotation_id":annotation["id"],
              "origin":"web_user","submitted_via_platform_by_user":True,"predicted_regions":len(old_boxes),
              "reviewed_regions":len(new_boxes),"removed_region_ids":sorted(old_boxes-new_boxes),
              "added_region_ids":sorted(new_boxes-old_boxes),
              "changed_text_region_ids":sorted(key for key in old_boxes & new_boxes if old_texts.get(key)!=new_texts.get(key)),
              "platform_lead_time_seconds":annotation.get("lead_time"),"timing_scope":"Single task platform lead_time; not a manual-versus-preannotation cost experiment",
              "review_release":release["version"],"review_release_sha256":sha256(path),
              "exported_pages":release["count"],"exported_ocr_samples":release["ocr_samples"],
              "integration_tasks_excluded":[item["task_id"] for item in release["excluded"] if item["reason"]=="integration_test"]}
    write_json(STATE / "human_feedback_acceptance.json",report)
    print(json.dumps(report,ensure_ascii=False,indent=2))


if __name__ == "__main__":
    main()
