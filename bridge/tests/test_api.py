import importlib
import io
import json
import os
import sys
import zlib

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    monkeypatch.setenv("DEVICE_KEY", "k")
    monkeypatch.setenv("SKIP_WARMUP", "1")
    import server
    importlib.reload(server)
    import pipeline

    def fake_run(path, task_type="cookie", media_name=None, words=None):
        res = {"status": "done", "prediction": "Control", "confidence": 90.0}
        with open(os.path.join(path, "result.json"), "w") as f:
            json.dump(res, f)
        return res

    monkeypatch.setattr(pipeline, "run_session", fake_run)
    c = server.app.test_client()
    c.server = server
    return c


H = {"X-Device-Key": "k"}


def crc(b):
    return "{:08x}".format(zlib.crc32(b) & 0xFFFFFFFF)


def make_session(c, total, chunk):
    r = c.post("/v1/sessions", json={"device_id": "edge-01", "total_bytes": total,
                                    "chunk_bytes": chunk}, headers=H)
    assert r.status_code == 201
    return r.get_json()


def test_rejects_without_key(client):
    r = client.post("/v1/sessions", json={"total_bytes": 100})
    assert r.status_code == 401


def test_full_upload_resume_and_result(client):
    data = bytes(range(256)) * 10          # 2560 bytes
    s = make_session(client, len(data), 1000)
    sid, n = s["session_id"], s["n_chunks"]
    assert n == 3
    parts = [data[i * 1000:(i + 1) * 1000] for i in range(n)]

    # chunk 0, then a corrupted chunk 1
    assert client.put("/v1/sessions/{}/chunks/0".format(sid), data=parts[0],
                      headers=dict(H, **{"X-CRC32": crc(parts[0])})).status_code == 200
    bad = client.put("/v1/sessions/{}/chunks/1".format(sid), data=parts[1],
                     headers=dict(H, **{"X-CRC32": "deadbeef"}))
    assert bad.status_code == 400

    # finalize too early -> server lists what is missing
    r = client.post("/v1/sessions/{}/finalize".format(sid), headers=H)
    assert r.status_code == 409 and r.get_json()["missing"] == [1, 2]

    # resume: ask what the server has, send the rest (resending chunk 0 is harmless)
    assert client.get("/v1/sessions/" + sid, headers=H).get_json()["have"] == [0]
    for i in (0, 1, 2):
        assert client.put("/v1/sessions/{}/chunks/{}".format(sid, i), data=parts[i],
                          headers=dict(H, **{"X-CRC32": crc(parts[i])})).status_code == 200

    assert client.post("/v1/sessions/{}/finalize".format(sid), headers=H).status_code == 202
    folder = os.path.join(client.server.DATA_DIR, sid)
    with open(os.path.join(folder, "s.wav"), "rb") as f:
        assert f.read() == data            # byte-exact reassembly

    assert client.get("/v1/sessions/{}/result".format(sid), headers=H).get_json() == {"status": "processing"}
    client.server.process(client.server.jobs.get())
    res = client.get("/v1/sessions/{}/result".format(sid), headers=H).get_json()
    assert res["status"] == "done" and res["prediction"] == "Control"


def test_wrong_chunk_size_rejected(client):
    s = make_session(client, 2500, 1000)
    r = client.put("/v1/sessions/{}/chunks/0".format(s["session_id"]), data=b"x" * 10, headers=H)
    assert r.status_code == 400


def test_path_traversal_blocked(client):
    assert client.get("/v1/sessions/..%2f..%2fetc", headers=H).status_code == 404
    assert client.get("/files/../meta.json").status_code == 404


def test_upload_wav_helper_and_dashboard(client):
    r = client.post("/v1/upload_wav", headers=H,
                    data={"audio": (io.BytesIO(b"RIFF....WAVE"), "a.wav")},
                    content_type="multipart/form-data")
    assert r.status_code == 202
    client.server.process(client.server.jobs.get())
    page = client.get("/").get_data(as_text=True)
    assert "Control" in page


def test_delete_removes_everything(client):
    s = make_session(client, 2000, 1000)
    sid = s["session_id"]
    assert client.delete("/v1/sessions/" + sid, headers=H).status_code == 200
    assert client.get("/v1/sessions/" + sid, headers=H).status_code == 404
