"""
Runs the real firmware modules (audio.py, net.py) on CPython against a real bridge
server on localhost. Covers: WAV header + 32-to-16-bit conversion, chunked upload,
byte-exact reassembly, resume after a WiFi drop, and the error path.
"""

import importlib
import json
import os
import sys
import threading
import types
import wave

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
FW = os.path.join(HERE, "..")
BRIDGE = os.path.join(HERE, "..", "..", "bridge")
KEY = "sim-key"


@pytest.fixture()
def stack(tmp_path, monkeypatch):
    # ---- real bridge server on an ephemeral port, processing faked
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "server"))
    monkeypatch.setenv("DEVICE_KEY", KEY)
    monkeypatch.setenv("SKIP_WARMUP", "1")
    sys.path.insert(0, BRIDGE)
    import server
    importlib.reload(server)
    import pipeline

    def fake_run(path, task_type="cookie", media_name=None, words=None):
        with open(os.path.join(path, "s.wav"), "rb") as f:
            size = len(f.read())
        res = {"status": "done", "prediction": "Control", "confidence": 91.0,
               "top_features": [{"name": "information_unit_coverage", "z_score": 1.2}],
               "bytes": size}
        with open(os.path.join(path, "result.json"), "w") as f:
            json.dump(res, f)
        return res

    monkeypatch.setattr(pipeline, "run_session", fake_run)
    from werkzeug.serving import make_server
    srv = make_server("127.0.0.1", 0, server.app, threaded=True)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    server.start_worker()
    url = "http://127.0.0.1:{}".format(srv.server_port)

    # ---- firmware modules with MicroPython shims
    sys.path.insert(0, HERE)
    sys.path.insert(0, FW)
    import mpy_shims
    mpy_shims.install(url, KEY)
    real_requests = sys.modules.get("requests")
    sys.modules["requests"] = mpy_shims.make_requests()
    for m in ("config", "audio", "net"):
        sys.modules.pop(m, None)
    import config  # noqa: F401
    import audio
    import net
    if real_requests is not None:
        sys.modules["requests"] = real_requests
    else:
        sys.modules.pop("requests", None)
    # Fast clocks for retries/polling, same logic.
    net.time = types.SimpleNamespace(time=__import__("time").time,
                                     sleep=lambda s: __import__("time").sleep(min(s, 0.02)))
    mpy_shims.Faults.put_failures, mpy_shims.Faults.puts = {}, []
    yield types.SimpleNamespace(audio=audio, net=net, server=server, faults=mpy_shims.Faults,
                                tmp=tmp_path, Pin=mpy_shims.Pin)
    srv.shutdown()
    for p in (HERE, FW, BRIDGE):
        sys.path.remove(p)


def record(stack, seconds=3):
    path = str(stack.tmp / "rec.wav")
    ticks = []
    n = stack.audio.record(path, seconds, stack.Pin(38, value=1),
                           on_tick=lambda s, p: ticks.append(p))
    return path, n, ticks


def test_recording_is_a_valid_16bit_wav_with_the_right_samples(stack):
    path, n, ticks = record(stack, seconds=3)
    assert n == 16000 * 2 * 3
    with wave.open(path) as w:
        assert (w.getnchannels(), w.getsampwidth(), w.getframerate()) == (1, 2, 16000)
        assert w.getnframes() == 16000 * 3
        frames = w.readframes(16)
    # The shim's tone starts after 4 discarded warm-up blocks (4 x 1024 samples).
    import math
    import struct
    got = struct.unpack("<16h", frames)
    want = [int(20000 * math.sin(2 * math.pi * 440 * (4096 + i) / 16000)) for i in range(16)]
    assert list(got) == want                     # top 16 bits kept exactly
    assert ticks and 19000 < max(ticks) <= 20000  # level meter sees the 20000 peak


def test_upload_and_result_end_to_end(stack):
    path, _, _ = record(stack, seconds=3)
    size = os.path.getsize(path)
    sid = stack.net.upload(path, size)
    res = stack.net.wait_result(sid)
    assert res["prediction"] == "Control" and res["bytes"] == size
    folder = os.path.join(stack.server.DATA_DIR, sid)
    with open(path, "rb") as a, open(os.path.join(folder, "s.wav"), "rb") as b:
        assert a.read() == b.read()             # byte-exact on the server


def test_resume_after_wifi_drop(stack):
    path, _, _ = record(stack, seconds=3)        # 96 044 bytes -> 3 chunks of 32 KB
    size = os.path.getsize(path)
    stack.faults.put_failures = {1: 3}           # chunk 1 fails every retry in round 1
    sid = stack.net.upload(path, size)
    assert stack.faults.puts.count(1) == 4       # 3 failed tries, then resent on resume
    assert stack.faults.puts.count(0) == 1       # chunks already stored are not resent
    assert stack.net.wait_result(sid)["status"] == "done"


def test_server_error_is_reported(stack, monkeypatch):
    import pipeline

    def boom(path, **k):
        raise pipeline.StageError("asr", "model not loaded")

    monkeypatch.setattr(pipeline, "run_session", boom)
    path, _, _ = record(stack, seconds=1)
    sid = stack.net.upload(path, os.path.getsize(path))
    with pytest.raises(stack.net.NetError, match="asr"):
        stack.net.wait_result(sid)


def test_streaming_and_ram_paths_write_identical_files(stack):
    a, b = str(stack.tmp / "ram.wav"), str(stack.tmp / "stream.wav")
    stack.audio.record(a, 2, stack.Pin(38, value=1), to_ram=True)
    stack.audio.record(b, 2, stack.Pin(38, value=1), to_ram=False)
    da, db = open(a, "rb").read(), open(b, "rb").read()
    assert len(da) == len(db) == 2 * 16000 * 2 + 44
    assert da == db                     # byte-identical audio from both paths


def test_second_session_reuses_the_ram_buffer(stack):
    a, b = str(stack.tmp / "one.wav"), str(stack.tmp / "two.wav")
    stack.audio.record(a, 2, stack.Pin(38, value=1), to_ram=True)
    buf = stack.audio._RAM
    stack.audio.record(b, 2, stack.Pin(38, value=1), to_ram=True)
    assert stack.audio._RAM is buf                    # no second 1.8 MB allocation
    assert open(a, "rb").read() == open(b, "rb").read()
