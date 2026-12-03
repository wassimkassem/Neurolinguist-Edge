"""
CHAT -> plain text, using the exact functions that built the classifier's
training data, so the bridge's text matches what the model was trained on.

Loads from classifier/scripts/preprocess_transcripts/ (file names start with a
digit, so they are loaded by path rather than imported normally).
"""

import importlib.util
import os

_HERE = os.path.dirname(os.path.abspath(__file__))
CLASSIFIER_DIR = os.environ.get(
    "CLASSIFIER_DIR", os.path.join(_HERE, "..", "classifier"))
_PRE = os.path.join(CLASSIFIER_DIR, "scripts", "preprocess_transcripts")


def _load(name, filename):
    path = os.path.join(_PRE, filename)
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_extract = _load("nl_extract", "01_extract_transcripts.py")
_clean = _load("nl_clean", "02_clean_transcripts.py")


def cha_file_to_text(cha_path, pause_dots=False):
    """Return (clean_text, biomarker_counts) for a .cha file.

    Mirrors the training pipeline: *PAR lines joined with ' ||| ', biomarkers
    counted on the raw CHAT, then clean_chat_text() (which keeps uh/um as words).

    pause_dots=True additionally writes ' ...' for every CHAT pause marker so the
    web app's plain-text pause counter sees them (see the risk table in the plan).
    """
    utterances = _extract.extract_par_lines(cha_path)
    raw = " ||| ".join(utterances)
    counts = _clean.count_biomarkers(raw)
    if pause_dots:
        import re
        raw = re.sub(r"\(\.+\)|\(\d+\.?\d*\)", " PAUSEDOTS ", raw)
    text = _clean.clean_chat_text(raw)
    if pause_dots:
        text = text.replace("PAUSEDOTS", "...")
    return text, counts
