"""
NeuroLinguist Edge bridge API.

Device flow (see the build plan's data contract):
    POST /v1/sessions                       create, returns session_id + n_chunks
    PUT  /v1/sessions/<id>/chunks/<n>       raw bytes + X-CRC32 (idempotent)
    GET  /v1/sessions/<id>                  which chunks the server has (resume)
    POST /v1/sessions/<id>/finalize         assemble s.wav, queue processing
    GET  /v1/sessions/<id>/result           processing | done | error
    DELETE /v1/sessions/<id>                remove every file of a session (privacy)

Dev / demo helpers:
    POST /v1/upload_wav                     multipart "audio" file, runs the same pipeline
    GET  /                                  dashboard of all sessions
    GET  /files/<id>/<name>                 download s.cha, s.mp3, s.wav, result.json
    GET  /health
"""

import functools
import json
import logging
import math
import os
import queue
import re
import threading
import time
import zlib

from flask import Flask, abort, jsonify, request, send_from_directory

DATA_DIR = os.environ.get("DATA_DIR", "/data/sessions")
DEVICE_KEY = os.environ.get("DEVICE_KEY", "")
MAX_CHUNK = 64 * 1024
MAX_TOTAL = 16000 * 2 * 180 + 44   # 3 min of 16-bit mono, the most we accept
DOWNLOADABLE = {"s.cha", "s.mp3", "s.wav", "s_f.wav", "result.json", "words.json"}
_SID = re.compile(r"^s_\d{8}_\d{6}_\d{3}$")

app = Flask(__name__)
log = logging.getLogger("bridge")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
jobs = queue.Queue()
_lock = threading.Lock()
_counter = [0]


# ---------------------------------------------------------------- helpers
def folder(sid):
    if not _SID.match(sid):
        abort(404)
    path = os.path.join(DATA_DIR, sid)
    if not os.path.isdir(path):
        abort(404)
    return path


def read_meta(path):
    with open(os.path.join(path, "meta.json")) as f:
        return json.load(f)


def write_meta(path, meta):
    tmp = os.path.join(path, "meta.json.tmp")
    with open(tmp, "w") as f:
        json.dump(meta, f, indent=1)
    os.replace(tmp, os.path.join(path, "meta.json"))


def have_chunks(path):
    d = os.path.join(path, "chunks")
    return sorted(int(n[:5]) for n in os.listdir(d) if n.endswith(".bin"))


def new_sid():
    with _lock:
        _counter[0] = (_counter[0] + 1) % 1000
        return "s_{}_{:03d}".format(time.strftime("%Y%m%d_%H%M%S"), _counter[0])


def device_auth(fn):
    @functools.wraps(fn)
    def wrapper(*a, **kw):
        if DEVICE_KEY and request.headers.get("X-Device-Key") != DEVICE_KEY:
            return jsonify(error="bad device key"), 401
        return fn(*a, **kw)
    return wrapper


def create_session(device_id, task, total_bytes, chunk_bytes, extra=None):
    sid = new_sid()
    path = os.path.join(DATA_DIR, sid)
    os.makedirs(os.path.join(path, "chunks"))
    meta = {
        "session_id": sid, "device_id": device_id, "task": task,
        "total_bytes": total_bytes, "chunk_bytes": chunk_bytes,
        "n_chunks": math.ceil(total_bytes / chunk_bytes),
        "status": "uploading", "created": time.time(),
    }
    meta.update(extra or {})
    write_meta(path, meta)
    return sid, path, meta


# ---------------------------------------------------------------- device API
@app.post("/v1/sessions")
@device_auth
def sessions_create():
    b = request.get_json(silent=True) or {}
    try:
        total = int(b["total_bytes"])
        chunk = int(b.get("chunk_bytes", 32768))
        device_id = str(b.get("device_id", "unknown"))[:32]
        task = str(b.get("task", "cookie"))
    except (KeyError, TypeError, ValueError):
        return jsonify(error="need total_bytes (int)"), 400
    if task not in {"cookie", "fluency", "recall", "sentence"}:
        return jsonify(error="unknown task"), 400
    if not 44 < total <= MAX_TOTAL or not 0 < chunk <= MAX_CHUNK:
        return jsonify(error="size out of range"), 400
    extra = {k: b[k] for k in ("sample_rate", "bits", "channels") if k in b}
    sid, _, meta = create_session(device_id, task, total, chunk, extra)
    return jsonify(session_id=sid, n_chunks=meta["n_chunks"]), 201


@app.put("/v1/sessions/<sid>/chunks/<int:n>")
@device_auth
def chunk_put(sid, n):
    path = folder(sid)
    meta = read_meta(path)
    if meta["status"] != "uploading":
        return jsonify(error="session already finalized"), 409
    if not 0 <= n < meta["n_chunks"]:
        return jsonify(error="chunk index out of range"), 400
    data = request.get_data()
    last = n == meta["n_chunks"] - 1
    expect = meta["total_bytes"] - n * meta["chunk_bytes"] if last else meta["chunk_bytes"]
    if len(data) != expect:
        return jsonify(error="chunk is {} bytes, expected {}".format(len(data), expect)), 400
    crc = request.headers.get("X-CRC32", "")
    if crc and int(crc, 16) != (zlib.crc32(data) & 0xFFFFFFFF):
        return jsonify(error="crc mismatch"), 400
    dst = os.path.join(path, "chunks", "{:05d}.bin".format(n))
    with open(dst + ".tmp", "wb") as f:
        f.write(data)
    os.replace(dst + ".tmp", dst)        # a retried chunk simply overwrites
    return jsonify(ok=True, chunk=n)


@app.get("/v1/sessions/<sid>")
@device_auth
def session_get(sid):
    path = folder(sid)
    meta = read_meta(path)
    return jsonify(have=have_chunks(path), n_chunks=meta["n_chunks"], status=meta["status"])


@app.post("/v1/sessions/<sid>/finalize")
@device_auth
def session_finalize(sid):
    path = folder(sid)
    meta = read_meta(path)
    if meta["status"] != "uploading":
        return jsonify(status=meta["status"]), 202
    have = set(have_chunks(path))
    missing = [i for i in range(meta["n_chunks"]) if i not in have]
    if missing:
        return jsonify(error="missing chunks", missing=missing), 409
    with open(os.path.join(path, "s.wav"), "wb") as out:
        for i in range(meta["n_chunks"]):
            with open(os.path.join(path, "chunks", "{:05d}.bin".format(i)), "rb") as f:
                out.write(f.read())
    if os.path.getsize(os.path.join(path, "s.wav")) != meta["total_bytes"]:
        return jsonify(error="assembled size mismatch"), 500
    meta["status"] = "queued"
    write_meta(path, meta)
    jobs.put(sid)
    return jsonify(status="queued"), 202


@app.get("/v1/sessions/<sid>/result")
@device_auth
def session_result(sid):
    path = folder(sid)
    meta = read_meta(path)
    if meta["status"] == "done":
        with open(os.path.join(path, "result.json")) as f:
            return jsonify(json.load(f))
    if meta["status"] == "error":
        return jsonify(status="error", stage=meta.get("error_stage"), detail=meta.get("error"))
    return jsonify(status="processing" if meta["status"] in ("queued", "running") else meta["status"])


@app.delete("/v1/sessions/<sid>")
@device_auth
def session_delete(sid):
    import shutil
    shutil.rmtree(folder(sid))
    log.info("%s deleted", sid)
    return jsonify(deleted=sid)


# ---------------------------------------------------------------- dev helpers
@app.post("/v1/upload_wav")
@device_auth
def upload_wav():
    f = request.files.get("audio")
    if not f:
        return jsonify(error="multipart field 'audio' required"), 400
    task = request.form.get("task", "cookie")
    sid, path, meta = create_session("upload", task, 1, 1)
    f.save(os.path.join(path, "s.wav"))
    meta.update(status="queued", n_chunks=0, total_bytes=os.path.getsize(os.path.join(path, "s.wav")))
    write_meta(path, meta)
    jobs.put(sid)
    return jsonify(session_id=sid, status="queued"), 202


@app.get("/files/<sid>/<name>")
def files(sid, name):
    if name not in DOWNLOADABLE:
        abort(404)
    return send_from_directory(folder(sid), name, as_attachment=True)


@app.get("/health")
def health():
    return jsonify(status="ok", queued=jobs.qsize())


@app.get("/")
def dashboard():
    rows = []
    for sid in sorted(os.listdir(DATA_DIR), reverse=True)[:200]:
        if not _SID.match(sid):
            continue
        path = os.path.join(DATA_DIR, sid)
        try:
            meta = read_meta(path)
        except (OSError, ValueError):
            continue
        res = {}
        if meta["status"] == "done":
            with open(os.path.join(path, "result.json")) as f:
                res = json.load(f)
        t = res.get("timings_s", {})
        links = " ".join(
            '<a href="/files/{0}/{1}">{1}</a>'.format(sid, n)
            for n in ("s.cha", "s.mp3", "s.wav") if os.path.exists(os.path.join(path, n)))
        rows.append(
            "<tr><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td>{}</td></tr>".format(
                sid, meta.get("device_id", ""), meta["status"] + (": " + meta.get("error", "") if meta["status"] == "error" else ""),
                res.get("prediction", ""), res.get("confidence", ""),
                ", ".join("{} {}s".format(k, v) for k, v in t.items()), links))
    html = (
        "<!doctype html><meta charset=utf-8><meta name=viewport content='width=device-width'>"
        "<title>NeuroLinguist Edge</title>"
        "<style>body{font:14px system-ui;margin:24px}td,th{padding:6px 10px;border-bottom:1px solid #ddd;text-align:left}</style>"
        "<h2>NeuroLinguist Edge sessions</h2><table><tr><th>Session</th><th>Device</th><th>Status</th>"
        "<th>Prediction</th><th>Confidence %</th><th>Stage times</th><th>Files</th></tr>"
        + "".join(rows) + "</table>")
    return html


# ---------------------------------------------------------------- worker
def process(sid):
    import pipeline  # imported here so the API starts even if ASR deps are slow to load
    path = os.path.join(DATA_DIR, sid)
    meta = read_meta(path)
    meta["status"] = "running"
    write_meta(path, meta)
    log.info("%s processing (%s bytes)", sid, meta.get("total_bytes"))
    try:
        res = pipeline.run_session(path, task_type=meta.get("task", "cookie"), media_name=sid)
        meta["status"] = "done"
        log.info("%s done: %s %s%% %s", sid, res.get("prediction"), res.get("confidence"),
                 res.get("timings_s"))
    except pipeline.StageError as e:
        meta.update(status="error", error_stage=e.stage, error=e.detail[:300])
        log.error("%s failed at %s: %s", sid, e.stage, e.detail)
    except Exception as e:  # noqa: BLE001
        meta.update(status="error", error_stage="unknown", error=str(e)[:300])
        log.exception("%s failed", sid)
    write_meta(path, meta)


def worker():
    try:
        import pipeline
        if os.environ.get("SKIP_WARMUP") != "1":
            pipeline.warm_up()
            log.info("ASR model loaded")
    except Exception:  # noqa: BLE001 - sessions will report the ASR error themselves
        log.exception("ASR warm-up failed")
    while True:
        sid = jobs.get()
        try:
            process(sid)
        finally:
            jobs.task_done()


def start_worker():
    os.makedirs(DATA_DIR, exist_ok=True)
    # Requeue sessions interrupted by a restart.
    for sid in sorted(os.listdir(DATA_DIR)):
        try:
            if _SID.match(sid) and read_meta(os.path.join(DATA_DIR, sid))["status"] in ("queued", "running"):
                jobs.put(sid)
        except (OSError, ValueError, KeyError):
            pass
    threading.Thread(target=worker, daemon=True).start()


if __name__ == "__main__":
    from waitress import serve
    start_worker()
    port = int(os.environ.get("PORT", "5000"))
    log.info("bridge listening on :%d, data in %s", port, DATA_DIR)
    serve(app, host="0.0.0.0", port=port, threads=8)
