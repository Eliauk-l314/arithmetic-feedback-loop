"""Local inference, human feedback and model deployment API."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import os
import re
import threading
import uuid
from functools import lru_cache
from urllib.parse import urlsplit
from flask import Flask, jsonify, render_template, request, send_file, abort
from PIL import Image, ImageOps, UnidentifiedImageError
from settings import ROOT, STATE, CONFIG, now, sha256, write_json
import database as db
from inference import load_model, predict, label_result
from label_studio import LabelStudio
from ls_credentials import available as label_credentials_available

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 20 * 1024 * 1024
executor = ThreadPoolExecutor(max_workers=1)
queue_lock = threading.Lock()
JOBS = ROOT / "jobs"
JOBS.mkdir(exist_ok=True)


@app.after_request
def annotation_image_cors(response):
    """Allow the configured local annotation page to read prediction image pixels."""
    if request.path.startswith("/assets/"):
        endpoint = urlsplit(CONFIG["label_studio_url"])
        allowed = {endpoint.scheme + "://" + endpoint.netloc}
        if endpoint.hostname in {"127.0.0.1", "localhost"}:
            suffix = ":" + str(endpoint.port) if endpoint.port else ""
            allowed.update(endpoint.scheme + "://" + name + suffix for name in ["127.0.0.1", "localhost"])
        if request.headers.get("Origin") in allowed:
            response.headers["Access-Control-Allow-Origin"] = request.headers["Origin"]
            response.headers["Access-Control-Allow-Methods"] = "GET, HEAD, OPTIONS"
            response.vary.add("Origin")
    return response

@lru_cache(maxsize=1)
def locked_test_hashes():
    split = json.loads((STATE / "splits.json").read_text("utf-8"))
    hashes = set()
    for page in split["locked_test"]:
        entry = split["inventory"][page]
        hashes.add(entry["image_sha256"])
        originals = Path(entry["annotation"]).parent.parent / "images"
        for source in originals.glob(page + ".*"):
            if source.is_file():
                hashes.add(sha256(source))
    return frozenset(hashes)

def rows(query, parameters=()):
    with db.connect() as connection:
        return [dict(row) for row in connection.execute(query, parameters).fetchall()]

def job_record(job_id):
    result = rows("SELECT * FROM jobs WHERE id=?", (job_id,))
    if not result:
        abort(404)
    return result[0]

def available_models():
    models = [json.loads(path.read_text("utf-8")) for path in sorted((ROOT / "models").glob("*/model.json"))]
    packaged = [model for model in models
                if all(Path(model[key]).is_file() for key in ("detector", "recognizer"))]
    return sorted(packaged, key=lambda model: model["created_at"])

def active():
    version = db.active_version()
    if not version:
        models = available_models()
        target = CONFIG.get("initial_deployment", "baseline_r0")
        baseline = next((model for model in models if model["version"] == target and model["admitted"]), None)
        if baseline is None:
            baseline = next((model for model in models if model["version"] == "baseline_r0"), None)
        if baseline and baseline["admitted"]:
            db.deploy(baseline["version"], "initial")
            version = baseline["version"]
    return version

def execute_job(job_id):
    job = job_record(job_id)
    with db.connect() as connection:
        connection.execute("UPDATE jobs SET status='running' WHERE id=?", (job_id,))
    try:
        result = predict(JOBS / job_id / "upload.jpg", JOBS / job_id, job["model_version"])
        with db.connect() as connection:
            connection.execute("UPDATE jobs SET status='complete',result_json=? WHERE id=?", (json.dumps(result), job_id))
    except Exception as error:
        write_json(JOBS / job_id / "failure.json", {"error": str(error), "created_at": now()})
        with db.connect() as connection:
            connection.execute("UPDATE jobs SET status='failed',error=? WHERE id=?", (str(error)[-2000:], job_id))

def synchronize_feedback():
    if not queue_lock.acquire(blocking=False):
        return {"busy": True}
    synced = []
    try:
        client = LabelStudio()
        pending = rows("SELECT * FROM feedback WHERE status IN ('pending','retry') ORDER BY priority DESC,id")
        for feedback in pending:
            job = job_record(feedback["job_id"])
            if job["evaluation_only"]:
                continue
            try:
                task_id = client.import_feedback(feedback, job, json.loads(job["result_json"]))
                with db.connect() as connection:
                    connection.execute("UPDATE feedback SET status='in_label_studio',label_task_id=?,last_error=NULL WHERE id=?",
                                       (task_id, feedback["id"]))
                synced.append(feedback["id"])
            except Exception as error:
                with db.connect() as connection:
                    connection.execute("UPDATE feedback SET status='retry',last_error=? WHERE id=?", (str(error), feedback["id"]))
        return {"synced": synced}
    finally:
        queue_lock.release()

@app.get("/")
def index():
    return render_template("index.html")

@app.get("/api/status")
def status():
    progress = STATE / "progress.json"
    stages = json.loads(progress.read_text("utf-8")) if progress.exists() else {"stage": "not_started"}
    models = available_models()
    pending = rows("SELECT COUNT(*) AS count FROM feedback WHERE status IN ('pending','retry','in_label_studio')")[0]["count"]
    return jsonify({"active_model": active(), "progress": stages, "models": models,
                    "pending": pending, "jobs": rows("SELECT id,status,model_version,created_at,evaluation_only FROM jobs ORDER BY created_at DESC LIMIT 10"),
                    "feedback": rows("SELECT * FROM feedback ORDER BY id DESC LIMIT 20"),
                    "label_project": db.integration("label_project"),
                    "label_studio_url": CONFIG["label_studio_url"],
                    "label_studio_configured": label_credentials_available()})

@app.post("/api/jobs")
def create_job():
    version = active()
    if not version:
        return jsonify(error="首个模型仍在训练，请稍后再试"), 409
    image = request.files.get("image")
    if not image or not image.filename:
        return jsonify(error="请选择图片"), 400
    job_id = uuid.uuid4().hex
    directory = JOBS / job_id
    directory.mkdir()
    uploaded = directory / "original.upload"
    image.save(uploaded)
    original_hash = sha256(uploaded)
    try:
        with Image.open(uploaded) as source:
            if source.width * source.height > 40_000_000:
                return jsonify(error="图片像素过大，请缩小后上传"), 400
            ImageOps.exif_transpose(source).convert("RGB").save(directory / "upload.jpg", quality=95)
    except (UnidentifiedImageError, OSError, ValueError):
        return jsonify(error="文件不是可读取的图片"), 400
    evaluation_only = int(original_hash in locked_test_hashes())
    with db.connect() as connection:
        connection.execute("INSERT INTO jobs(id,image_sha256,model_version,status,created_at,evaluation_only) VALUES(?,?,?,'queued',?,?)",
                           (job_id, original_hash, version, now(), evaluation_only))
    executor.submit(execute_job, job_id)
    return jsonify(id=job_id, status="queued", model_version=version), 202

@app.get("/api/jobs/<job_id>")
def job_status(job_id):
    job = job_record(job_id)
    if job["result_json"]:
        job["result"] = json.loads(job.pop("result_json"))
    return jsonify(job)

@app.get("/assets/<job_id>/<filename>")
def asset(job_id, filename):
    if not re.fullmatch(r"[a-f0-9]{32}", job_id) or filename not in {"input.jpg", "annotated.jpg", "upload.jpg"}:
        abort(404)
    path = JOBS / job_id / filename
    if not path.exists():
        abort(404)
    return send_file(path, mimetype="image/jpeg")

@app.post("/api/feedback")
def feedback():
    body = request.get_json(silent=True) or {}
    job = job_record(body.get("job_id", ""))
    if job["status"] != "complete":
        return jsonify(error="请等待识别完成"), 409
    kind = body.get("error_type", "")
    if kind not in {"correct", "missing_region", "wrong_box", "wrong_text", "other"}:
        return jsonify(error="请选择有效的错误类型"), 400
    correction = str(body.get("corrected_text", ""))[:4000]
    origin = body.get("origin", "web_user")
    if origin not in {"web_user", "integration_test"}:
        return jsonify(error="反馈来源无效"), 400
    state = "confirmed" if kind == "correct" else ("evaluation_only" if job["evaluation_only"] else "pending")
    with db.connect() as connection:
        connection.execute("BEGIN IMMEDIATE")
        existing = connection.execute("""SELECT feedback.* FROM feedback JOIN jobs ON jobs.id=feedback.job_id
            WHERE jobs.image_sha256=? AND jobs.model_version=? AND feedback.error_type=?
            AND feedback.corrected_text=? AND feedback.origin=? ORDER BY feedback.id LIMIT 1""",
            (job["image_sha256"], job["model_version"], kind, correction, origin)).fetchone()
        if existing is None:
            connection.execute("INSERT OR IGNORE INTO feedback(job_id,error_type,corrected_text,created_at,priority,status,origin) VALUES(?,?,?,?,?,?,?)",
                               (job["id"], kind, correction, now(), 100 if kind != "correct" else 0, state, origin))
            existing = connection.execute("SELECT * FROM feedback WHERE job_id=? AND error_type=? AND corrected_text=?",
                                           (job["id"], kind, correction)).fetchone()
        item = dict(existing)
    if state == "pending":
        executor.submit(synchronize_feedback)
    return jsonify(item), 201

@app.post("/api/feedback/sync")
def sync():
    try:
        return jsonify(synchronize_feedback())
    except (RuntimeError, ValueError) as error:
        return jsonify(error=str(error)), 409

def check_model(version):
    model = load_model(version)
    if not all(Path(model[key]).is_file() for key in ("detector", "recognizer")):
        raise ValueError("该版本的权重位于完整版")
    if not model["admitted"]:
        raise ValueError("该模型未通过验证集准入检查")
    if sha256(model["detector"]) != model["detector_sha256"] or sha256(model["recognizer"]) != model["recognizer_sha256"]:
        raise ValueError("模型文件校验失败")
    return model

@app.post("/api/models/activate")
def activate_model():
    body = request.get_json(silent=True) or {}
    try:
        model = check_model(body.get("version", ""))
    except ValueError as error:
        return jsonify(error=str(error)), 400
    db.deploy(model["version"])
    return jsonify(active_model=model["version"])

@app.post("/api/annotations/export")
def export_annotations():
    from export_annotations import export_reviewed
    try:
        return jsonify(export_reviewed())
    except Exception as error:
        return jsonify(error=str(error)), 409

@app.post("/api/models/rollback")
def rollback():
    current = db.active_version()
    history = rows("SELECT previous_version FROM deployments WHERE model_version=? ORDER BY id DESC LIMIT 1", (current,))
    previous = history[0]["previous_version"] if history else None
    if not previous:
        return jsonify(error="暂无可回滚的历史版本"), 409
    try:
        check_model(previous)
    except ValueError as error:
        return jsonify(error=str(error)), 400
    db.deploy(previous, "rollback")
    return jsonify(active_model=previous)

@app.get("/health")
def health():
    return jsonify(status="UP")

@app.post("/setup")
def setup():
    return jsonify(model_version=active())

@app.post("/predict")
def ml_predict():
    body = request.get_json(silent=True) or {}
    predictions = []
    for task in body.get("tasks", []):
        image = task.get("data", {}).get("image", "")
        match = re.search(r"/assets/([a-f0-9]{32})/input.jpg$", image)
        if not match:
            return jsonify(error="任务图片需要来自当前系统的上传记录"), 400
        job = job_record(match.group(1))
        if job["status"] != "complete":
            return jsonify(error="识别尚未完成"), 409
        result = json.loads(job["result_json"])
        predictions.append({"result": label_result(result), "model_version": job["model_version"]})
    return jsonify(results=predictions)

@app.errorhandler(413)
def too_large(error):
    return jsonify(error="图片文件上限为20 MB"), 413

@app.errorhandler(404)
def not_found(error):
    if request.path.startswith("/api/"):
        return jsonify(error="未找到对应记录"), 404
    return error

if __name__ == "__main__":
    # Interrupted requests remain visible and can be uploaded again.
    with db.connect() as connection:
        connection.execute("UPDATE jobs SET status='failed',error='服务重启，请重新提交' WHERE status IN ('queued','running')")
    app.run(host="127.0.0.1", port=CONFIG["port"], threaded=True)
