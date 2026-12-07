"""
One session, end to end:  s.wav -> s_f.wav -> s.mp3 + s.cha -> text -> classifier.

Every stage is timed and its outputs are kept in the session folder, so any run
can be replayed by hand (drop s.cha and s.mp3 into the classifier's web page).
"""

import json
import os
import subprocess
import time

import requests

from chat_builder import build_cha
from cleaner import cha_file_to_text

CLASSIFIER_URL = os.environ.get("CLASSIFIER_URL", "http://127.0.0.1:5001")
ASR_MODEL = os.environ.get("ASR_MODEL", "small.en")
ASR_COMPUTE = os.environ.get("ASR_COMPUTE", "int8")
PAUSE_DOTS = os.environ.get("PAUSE_DOTS", "0") == "1"

# Whisper drops fillers unless the prompt shows them (OpenAI speech-to-text guide).
FILLER_PROMPT = "Umm, let me think like, hmm... Okay, here's what I'm, like, thinking."

FILTER_CHAIN = "highpass=f=60,afftdn=nf=-25,loudnorm=I=-20:TP=-2"

_model = None


class StageError(RuntimeError):
    def __init__(self, stage, detail):
        super().__init__("{}: {}".format(stage, detail))
        self.stage = stage
        self.detail = str(detail)


def _ffmpeg(args):
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y"] + args
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(r.stderr.strip() or "ffmpeg failed")


def filter_audio(src, dst, chain=FILTER_CHAIN):
    """DC/rumble high-pass, mild denoise, loudness normalise; 16 kHz mono WAV out."""
    _ffmpeg(["-i", src, "-af", chain, "-ar", "16000", "-ac", "1",
             "-sample_fmt", "s16", dst])


def to_mp3(src, dst):
    _ffmpeg(["-i", src, "-ac", "1", "-ar", "16000",
             "-codec:a", "libmp3lame", "-b:a", "64k", dst])


def warm_up():
    """Load Whisper once at startup so the first session is not slower than the rest."""
    get_model()


def get_model():
    global _model
    if _model is None:
        from faster_whisper import WhisperModel
        _model = WhisperModel(ASR_MODEL, device="cpu", compute_type=ASR_COMPUTE)
    return _model


def transcribe(wav_path, prompt=FILLER_PROMPT):
    """Return a list of {"word", "start", "end"} dicts in time order."""
    segments, _info = get_model().transcribe(
        wav_path,
        language="en",
        word_timestamps=True,
        initial_prompt=prompt,
        condition_on_previous_text=False,
        vad_filter=False,          # VAD would hide the pauses we need to measure
    )
    words = []
    for seg in segments:
        for w in seg.words or []:
            words.append({"word": w.word, "start": float(w.start), "end": float(w.end)})
    return words


def _r(v, nd):
    return None if v is None else round(float(v), nd)


def classify(text, mp3_path, task_type="cookie", timeout=120, tries=4):
    """POST to the classifier. Retries while its container is still starting up."""
    for attempt in range(tries):
        try:
            with open(mp3_path, "rb") as f:
                r = requests.post(
                    CLASSIFIER_URL.rstrip("/") + "/predict",
                    data={"transcript": text, "task_type": task_type},
                    files={"audio": ("s.mp3", f, "audio/mpeg")},
                    timeout=timeout,
                )
            break
        except requests.ConnectionError:
            if attempt == tries - 1:
                raise RuntimeError("classifier not reachable at " + CLASSIFIER_URL)
            time.sleep(5 * (attempt + 1))
    body = r.json()
    if r.status_code != 200 or "error" in body:
        raise RuntimeError(body.get("error", "HTTP {}".format(r.status_code)))
    return body


def run_session(folder, task_type="cookie", media_name=None, words=None):
    """Process <folder>/s.wav. Writes s_f.wav, s.mp3, s.cha, words.json, result.json.

    words: optional precomputed ASR words (used by tests and the parity tool).
    Returns the result dict. Raises StageError naming the failed stage.
    """
    media_name = media_name or os.path.basename(os.path.normpath(folder))
    p = lambda name: os.path.join(folder, name)
    timings = {}

    def stage(name, fn):
        t0 = time.time()
        try:
            out = fn()
        except Exception as e:  # noqa: BLE001 - reported to the device
            raise StageError(name, e)
        timings[name] = round(time.time() - t0, 2)
        return out

    stage("filter", lambda: filter_audio(p("s.wav"), p("s_f.wav")))
    stage("mp3", lambda: to_mp3(p("s_f.wav"), p("s.mp3")))
    if words is None:
        words = stage("asr", lambda: transcribe(p("s_f.wav")))
    with open(p("words.json"), "w") as f:
        json.dump(words, f)

    def make_cha():
        cha = build_cha(words, media_name)
        with open(p("s.cha"), "w", encoding="utf-8") as f:
            f.write(cha)

    stage("chat", make_cha)
    text, counts = stage("clean", lambda: cha_file_to_text(p("s.cha"), PAUSE_DOTS))
    pred = stage("predict", lambda: classify(text, p("s.mp3"), task_type))

    result = {
        "status": "done",
        "prediction": pred.get("prediction"),
        "confidence": pred.get("confidence"),
        "dementia_probability": pred.get("dementia_probability"),
        "acoustic_measured": pred.get("acoustic_measured"),
        "top_features": [
            {"name": t.get("name"), "z_score": t.get("z_score")}
            for t in pred.get("top_features", [])[:3]
        ],
        # Every measured marker, for the device's detail pages (additive field).
        "features": [
            {"name": t.get("name"), "z": _r(t.get("z_score"), 2),
             "pct": _r(t.get("percentile"), 1), "value": _r(t.get("value"), 4),
             "mean": _r(t.get("mean"), 4)}
            for t in (pred.get("all_features_norm") or pred.get("top_features") or [])
        ],
        "word_count": len(text.split()),
        "chat_counts": counts,
        "transcript": text,
        "timings_s": timings,
    }
    with open(p("result.json"), "w") as f:
        json.dump(result, f, indent=1)
    return result
