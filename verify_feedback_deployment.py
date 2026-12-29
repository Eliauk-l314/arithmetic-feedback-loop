"""Deploy the real reviewed-feedback model for an inference check, then restore the prior deployment."""
import json
import time
from pathlib import Path
import requests
from settings import ROOT, STATE, CONFIG, write_json, now


def main():
    candidates = [json.loads(path.read_text("utf-8")) for path in (ROOT / "models").glob("*/model.json")]
    model = max((item for item in candidates if item["strategy"] == "reviewed_user_feedback"),key=lambda item:item["created_at"])
    base = f"http://127.0.0.1:{CONFIG['port']}"
    session = requests.Session()
    previous = session.get(base + "/api/status",timeout=15).json()["active_model"]
    assert session.post(base + "/api/models/activate",json={"version":model["version"]},timeout=30).status_code==200
    completed = False
    try:
        split = json.loads((STATE / "splits.json").read_text("utf-8"))
        with Path(split["inventory"]["371"]["image"]).open("rb") as image:
            response = session.post(base + "/api/jobs",files={"image":("reviewed-page.jpg",image,"image/jpeg")},timeout=30)
        assert response.status_code==202,response.text
        job_id = response.json()["id"]
        print("Checking deployed reviewed model",model["version"],job_id,flush=True)
        deadline = time.monotonic()+900
        while time.monotonic()<deadline:
            job = session.get(base+"/api/jobs/"+job_id,timeout=15).json()
            if job["status"]=="complete":
                break
            if job["status"]=="failed":
                raise RuntimeError(job["error"])
            time.sleep(3)
        else:
            raise TimeoutError("Reviewed model inference exceeded acceptance deadline")
        result = job["result"]
        assert result["detections"] and all(item.get("text") for item in result["detections"])
        assert session.get(base+f"/assets/{job_id}/annotated.jpg",timeout=15).status_code==200
        rollback = session.post(base+"/api/models/rollback",timeout=30)
        assert rollback.status_code==200 and rollback.json()["active_model"]==previous
        completed = True
        report = {"checked_at":now(),"model_version":model["version"],"train_pages":len(model["train_pages"]),
                  "review_release":json.loads((ROOT / "datasets" / model["dataset_version"] / "manifest.json").read_text("utf-8"))["review_release"],
                  "admitted_by_validation_policy":model["admitted"],"deployment_inference_passed":True,
                  "rollback_passed":True,"restored_model":previous,"job_id":job_id,
                  "regions":len(result["detections"]),"nonempty_texts":sum(bool(item.get("text")) for item in result["detections"]),
                  "task_seconds":result["request_seconds"],"map50":model["detector_metrics"]["test"]["map50"],
                  "ocr_acc":model["ocr_metrics"]["test"]["acc"],
                  "scope":"One reviewed page, fixed additional training budget; locked test used only for reporting; prior deployment restored after acceptance"}
        write_json(STATE / "feedback_deployment_acceptance.json",report)
        write_json(STATE / "progress.json",{"stage":"feedback_training_complete","version":model["version"],"updated_at":now()})
        print(json.dumps(report,ensure_ascii=False,indent=2),flush=True)
    finally:
        if not completed:
            session.post(base+"/api/models/activate",json={"version":previous},timeout=30)


if __name__ == "__main__":
    main()
