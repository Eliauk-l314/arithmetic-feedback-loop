"""Label Studio REST integration. Credentials come from the environment."""
import json
import os
import time
import requests
from settings import CONFIG
from database import integration
from inference import label_result
from ls_credentials import load as load_credentials, normalize

LABEL_CONFIG = '''<View><Image name="image" value="$image"/>
<RectangleLabels name="boxes" toName="image"><Label value="算式" background="#287A78"/></RectangleLabels>
<TextArea name="transcription" toName="image" editable="true" perRegion="true"
required="true" maxSubmissions="1" rows="1" displayMode="region-list"/></View>'''

class LabelStudio:
    def __init__(self, token=None, kind="auto"):
        self.url = CONFIG["label_studio_url"].rstrip("/")
        credentials = normalize(token, kind) if token is not None else load_credentials()
        self.token = credentials["token"]
        self.kind = credentials["kind"]
        self.refresh_after = 0
        self.session = requests.Session()
        if self.kind == "legacy":
            self.session.headers["Authorization"] = "Token " + self.token

    def authorize(self, force=False):
        if self.kind != "personal" or (not force and time.monotonic() < self.refresh_after):
            return
        try:
            response = self.session.post(self.url + "/api/token/refresh", json={"refresh": self.token}, timeout=30)
            response.raise_for_status()
            access = response.json()["access"]
        except (requests.RequestException, ValueError, KeyError) as error:
            raise RuntimeError("Personal Access Token认证失败，请核对或重新生成令牌") from error
        self.session.headers["Authorization"] = "Bearer " + access
        self.refresh_after = time.monotonic() + 180

    def request(self, method, path, **kwargs):
        try:
            self.authorize()
            response = self.session.request(method, self.url + path, timeout=60, **kwargs)
            if response.status_code == 401 and self.kind == "personal":
                self.authorize(force=True)
                response = self.session.request(method, self.url + path, timeout=60, **kwargs)
            if method.upper() == "GET" and response.status_code in {500,502,503,504}:
                time.sleep(.35)
                response = self.session.request(method, self.url + path, timeout=60, **kwargs)
            response.raise_for_status()
        except requests.RequestException as error:
            status = error.response.status_code if error.response is not None else "连接失败"
            raise RuntimeError(f"标注平台请求失败（{status}），请核对服务地址与API凭据") from error
        return response.json()

    def project(self):
        saved = integration("label_project")
        if saved:
            return int(saved)
        result = self.request("GET", "/api/projects/", params={"page_size": 100})
        projects = result if isinstance(result, list) else result.get("results", [])
        title = "口算识别反馈闭环"
        match = next((project for project in projects if project["title"] == title), None)
        if match is None:
            match = self.request("POST", "/api/projects/", json={"title": title, "label_config": LABEL_CONFIG})
        integration("label_project", match["id"])
        return match["id"]

    def import_feedback(self, feedback, job, result):
        project = self.project()
        legacy_key = "feedback-" + str(feedback["id"])
        source_key = f"{legacy_key}-{job['id']}"
        image_url = f"http://127.0.0.1:{CONFIG['port']}/assets/{job['id']}/input.jpg"
        # Search before retrying an uncertain POST, so an API timeout cannot duplicate tasks.
        listing = self.request("GET", "/api/tasks/", params={"project": project, "page_size": 1000})
        tasks = listing if isinstance(listing, list) else listing.get("tasks", listing.get("results", []))
        for task in tasks:
            previous_key = task.get("meta", {}).get("source_key")
            same_original = task.get("data", {}).get("image") == image_url
            if previous_key == source_key or (previous_key == legacy_key and same_original):
                return task["id"]
        task = {"data": {"image": image_url},
                "meta": {"source_key": source_key, "feedback_id": feedback["id"],
                         "image_sha256": job["image_sha256"], "error_type": feedback["error_type"],
                         "model_version": job["model_version"], "corrected_text": feedback["corrected_text"],
                         "origin": feedback["origin"]},
                "predictions": [{"model_version": job["model_version"], "result": label_result(result)}]}
        response = self.request("POST", f"/api/projects/{project}/import", params={"return_task_ids": "true"}, json=[task])
        ids = response.get("task_ids", [])
        if not ids:
            raise RuntimeError("Label Studio 未返回任务 ID，重试前将按来源键核对")
        return ids[0]

    def export(self):
        return self.request("GET", f"/api/projects/{self.project()}/export",
                            params={"exportType": "JSON", "download_all_tasks": "true"})
