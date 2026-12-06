# WiFi + the bridge's REST API: chunked, CRC-checked, resumable upload, then polling.
# Lab rules kept: .format() only, close every response, gc between chunks.

import binascii
import gc
import time
import network
import ujson

try:
    import requests as urequests      # newer MicroPython builds
except ImportError:
    import urequests

import config


class NetError(Exception):
    pass


def connect(timeout=config.WIFI_TIMEOUT_S):
    wlan = network.WLAN(network.STA_IF)
    wlan.active(True)
    if wlan.isconnected():
        return wlan.ifconfig()[0]
    try:
        wlan.disconnect()             # clear a half-finished attempt ("Wifi Internal State Error")
    except (OSError, AttributeError):
        pass
    wlan.connect(config.WIFI_SSID, config.WIFI_PASSWORD)
    t0 = time.time()
    while not wlan.isconnected():
        if time.time() - t0 > timeout:
            raise NetError("WiFi: could not join {}".format(config.WIFI_SSID))
        time.sleep(0.25)
    return wlan.ifconfig()[0]


def _headers(extra=None):
    h = {"X-Device-Key": config.DEVICE_KEY}
    if extra:
        h.update(extra)
    return h


def _json(method, path, body=None):
    url = "{}{}".format(config.BRIDGE_URL, path)
    if body is None:
        r = urequests.request(method, url, headers=_headers())
    else:
        r = urequests.request(method, url, data=ujson.dumps(body),
                              headers=_headers({"Content-Type": "application/json"}))
    try:
        return r.status_code, ujson.loads(r.text)
    finally:
        r.close()


def create_session(total_bytes):
    code, body = _json("POST", "/v1/sessions", {
        "device_id": config.DEVICE_ID, "task": config.TASK,
        "sample_rate": config.SAMPLE_RATE, "bits": config.BITS, "channels": 1,
        "total_bytes": total_bytes, "chunk_bytes": config.CHUNK_BYTES})
    if code != 201:
        raise NetError("create session: {} {}".format(code, body.get("error")))
    return body["session_id"], body["n_chunks"]


def put_chunk(sid, idx, data):
    url = "{}/v1/sessions/{}/chunks/{}".format(config.BRIDGE_URL, sid, idx)
    hdr = _headers({"X-CRC32": "{:08x}".format(binascii.crc32(data) & 0xFFFFFFFF)})
    for attempt in range(config.CHUNK_RETRIES):
        try:
            r = urequests.put(url, data=data, headers=hdr)
            ok = r.status_code == 200
            r.close()
            if ok:
                return True
        except OSError:
            pass                       # WiFi blip: back off and retry
        time.sleep(1 << attempt)       # 1 s, 2 s, 4 s
    return False


def have_chunks(sid):
    code, body = _json("GET", "/v1/sessions/{}".format(sid))
    if code != 200:
        raise NetError("session status: {}".format(code))
    return set(body["have"])


def finalize(sid):
    code, body = _json("POST", "/v1/sessions/{}/finalize".format(sid))
    if code == 202:
        return []
    if code == 409:
        return body.get("missing", [])
    raise NetError("finalize: {} {}".format(code, body.get("error")))


def upload(path, total_bytes, on_progress=None, sid=None):
    """Send the whole file; resume from what the server has. Returns session_id."""
    if sid is None:
        sid, n = create_session(total_bytes)
    else:
        n = (total_bytes + config.CHUNK_BYTES - 1) // config.CHUNK_BYTES
    buf = bytearray(config.CHUNK_BYTES)
    mv = memoryview(buf)
    todo = list(range(n))
    for _round in range(config.RESUME_ROUNDS):
        with open(path, "rb") as f:
            for idx in todo:
                f.seek(idx * config.CHUNK_BYTES)
                got = f.readinto(buf)
                put_chunk(sid, idx, mv[:got])
                gc.collect()
                if on_progress:
                    on_progress((idx + 1) / n)
        missing = finalize(sid)
        if not missing:
            return sid
        # Reconnect if needed, then resend only what the server does not have.
        connect()
        have = have_chunks(sid)
        todo = [i for i in range(n) if i not in have]
    raise NetError("upload incomplete after {} rounds".format(config.RESUME_ROUNDS))


def wait_result(sid, on_wait=None):
    t0 = time.time()
    while time.time() - t0 < config.POLL_TIMEOUT_S:
        try:
            code, body = _json("GET", "/v1/sessions/{}/result".format(sid))
        except OSError:
            code, body = 0, {}
        status = body.get("status")
        if status == "done":
            return body
        if status == "error":
            raise NetError("server {}: {}".format(body.get("stage"), body.get("detail")))
        if on_wait:
            on_wait(int(time.time() - t0))
        time.sleep(config.POLL_EVERY_S)
    raise NetError("no result after {} s".format(config.POLL_TIMEOUT_S))
