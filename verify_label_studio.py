"""Verify the real external service without creating artificial human annotations."""
import json
from pathlib import Path
import requests
from PIL import Image
from io import BytesIO
from settings import ROOT, STATE, CONFIG, write_json, now
from label_studio import LabelStudio
from database import integration, connect


def main():
    base = f"http://127.0.0.1:{CONFIG['port']}"
    client = LabelStudio()
    refresh_recovered = None
    if client.kind == "personal":
        client.authorize()
        client.session.headers["Authorization"] = "Bearer deliberately-invalid-local-test-token"
        client.request("GET", "/api/projects/", params={"page_size":1})
        refresh_recovered = True
    project = int(integration("label_project"))
    details = client.request("GET", f"/api/projects/{project}/")
    assert details["title"] == "口算识别反馈闭环"
    with connect() as database:
        feedback = [dict(row) for row in database.execute("SELECT * FROM feedback WHERE label_task_id IS NOT NULL ORDER BY id")]
    proofs = []
    for item in feedback:
        task = client.request("GET", f"/api/tasks/{item['label_task_id']}/")
        assert task["meta"]["feedback_id"] == item["id"]
        assert task["meta"]["origin"] == item["origin"]
        assert len(task["predictions"]) == 1
        prediction = task["predictions"][0]
        regions = prediction["result"]
        rectangles = {region["id"] for region in regions if region["type"] == "rectanglelabels"}
        texts = {region["id"] for region in regions if region["type"] == "textarea"}
        assert rectangles == texts
        image = requests.get(task["data"]["image"], headers={"Origin":CONFIG["label_studio_url"]}, timeout=15)
        assert image.status_code == 200
        assert image.headers.get("Access-Control-Allow-Origin") == CONFIG["label_studio_url"]
        size = Image.open(BytesIO(image.content)).size
        assert all((region["original_width"],region["original_height"]) == size for region in regions)
        proofs.append({"feedback_id":item["id"],"task_id":task["id"],"origin":item["origin"],
                       "model_version":prediction["model_version"],"regions":len(rectangles),
                       "image_http_status":200,"cors_passed":True,"paired_regions_passed":True,
                       "completed_annotations":len(task["annotations"]),"drafts":len(task["drafts"])})
    before = client.request("GET", "/api/tasks/", params={"project":project,"page_size":1000})
    sync = requests.post(base+"/api/feedback/sync", timeout=120)
    assert sync.status_code == 200
    after = client.request("GET", "/api/tasks/", params={"project":project,"page_size":1000})
    def task_ids(response):
        tasks = response if isinstance(response,list) else response.get("tasks",response.get("results",[]))
        return sorted(task["id"] for task in tasks)
    assert task_ids(before) == task_ids(after)
    exported = client.request("GET", f"/api/projects/{project}/export", params={"exportType":"JSON","download_all_tasks":"true"})
    assert isinstance(exported,list)
    write_json(STATE / "label_studio_api_export_check.json", exported)
    ui_path = STATE / "label_studio_ui_2.json"
    ui = json.loads(ui_path.read_text("utf-8"))
    assert ui["canvas"] > 0 and not ui["errors"]
    report = {"checked_at":now(),"version":"1.23.2","project_id":project,
              "personal_token_refresh_after_401_passed":refresh_recovered,
              "public_api_authenticated":True,"task_import_passed":True,"repeat_sync_deduplicated":True,
              "api_export_passed":True,"exported_tasks":len(exported),"browser_render_passed":True,
              "browser_errors":ui["errors"],"tasks":proofs,
              "real_human_annotation_verified":any(task["origin"] != "integration_test" and task["completed_annotations"] > 0 for task in proofs)}
    write_json(STATE / "label_studio_live_acceptance.json", report)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
