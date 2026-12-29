"""Acceptance checks through the running HTTP API, with test feedback identified."""
from pathlib import Path
import json
import time
import requests
from settings import STATE, CONFIG, write_json, now

BASE = f"http://127.0.0.1:{CONFIG['port']}"

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--version")
    args = parser.parse_args()
    session = requests.Session()
    for attempt in range(30):
        try:
            if session.get(BASE + "/health", timeout=3).status_code == 200:
                break
        except requests.ConnectionError:
            time.sleep(1)
    else:
        raise RuntimeError("Local service failed to start")
    assert session.get(BASE + "/").status_code == 200
    assert session.get(BASE + "/health").json()["status"] == "UP"
    status = session.get(BASE + "/api/status").json()
    candidates = [model for model in status["models"] if model["admitted"]]
    chosen = args.version or candidates[-1]["version"]
    assert any(model["version"] == chosen for model in candidates)
    assert session.post(BASE + "/api/models/activate", json={"version": "../invalid"}).status_code == 400
    assert session.post(BASE + "/api/jobs", files={"image": ("invalid.jpg", b"not an image")}).status_code == 400
    if chosen != "baseline_r0":
        assert session.post(BASE + "/api/models/activate", json={"version": "baseline_r0"}).status_code == 200
        assert session.post(BASE + "/api/models/activate", json={"version": chosen}).status_code == 200
        assert session.post(BASE + "/api/models/rollback").json()["active_model"] == "baseline_r0"
    assert session.post(BASE + "/api/models/activate", json={"version": chosen}).status_code == 200
    split = json.loads((STATE / "splits.json").read_text("utf-8"))
    page = split["candidate_pool"][100]
    with Path(split["inventory"][page]["image"]).open("rb") as image:
        response = session.post(BASE + "/api/jobs", files={"image": (page + ".jpg", image, "image/jpeg")})
    assert response.status_code == 202, response.text
    job_id = response.json()["id"]
    print("Submitted actual inference", job_id, "model", chosen, flush=True)
    deadline = time.monotonic() + 1800
    while time.monotonic() < deadline:
        job = session.get(BASE + "/api/jobs/" + job_id).json()
        if job["status"] == "complete":
            break
        if job["status"] == "failed":
            raise RuntimeError(job["error"])
        time.sleep(5)
    else:
        raise TimeoutError("Inference did not finish within the acceptance window")
    assert session.get(BASE + f"/assets/{job_id}/annotated.jpg").status_code == 200
    assert session.get(BASE + f"/assets/{job_id}/config.json").status_code == 404
    feedback = {"job_id": job_id, "error_type": "other", "origin": "integration_test",
                "corrected_text": "系统验收回流任务，仅用于验证接口与去重"}
    first = session.post(BASE + "/api/feedback", json=feedback)
    second = session.post(BASE + "/api/feedback", json=feedback)
    assert first.status_code == second.status_code == 201
    assert first.json()["id"] == second.json()["id"]
    assert first.json()["origin"] == "integration_test"
    prediction = session.post(BASE + "/predict", json={"tasks": [{"data": {"image": BASE + f"/assets/{job_id}/input.jpg"}}]})
    assert prediction.status_code == 200
    assert len(prediction.json()["results"][0]["result"]) == len(job["result"]["detections"]) * 2
    result = {"checked_at": now(), "job_id": job_id, "page": page, "model": chosen,
              "regions": len(job["result"]["detections"]),
              "nonempty_texts": sum(bool(item.get("text")) for item in job["result"]["detections"]),
              "request_seconds": job["result"]["request_seconds"],
              "feedback_id": first.json()["id"], "feedback_origin": "integration_test",
              "http_inference_passed": True, "feedback_deduplication_passed": True,
              "deployment_rollback_passed": chosen != "baseline_r0",
              "label_studio_protocol_response_passed": True,
              "external_label_studio_verified": False}
    write_json(STATE / "acceptance.json", result)
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)

if __name__ == "__main__":
    main()
