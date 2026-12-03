"""
Parity check: bridge-made CHAT vs hand-made CHAT on Pitt Corpus recordings.

For each recording it compares disfluency counts (fillers, pauses, repetitions,
fragments, words) and the classifier's prediction for both transcripts, then
writes parity_table.md (for the report) and parity_results.csv.

Pitt audio also contains the examiner's voice. The hand .cha marks each
participant utterance with a time bullet, so by default the tool keeps only the
participant's spans of audio before transcribing (--keep-examiner to disable).

Usage (on the VM, with `docker compose up` running so the classifier is on :5001):
    pip install -r bridge/requirements.txt
    python tools/parity_check.py --pairs pitt/ --out parity/
      pitt/ holds matching files: 001-0.mp3 + 001-0.cha, 002-0.wav + 002-0.cha, ...
    python tools/parity_check.py --pairs pitt/ --out parity/ --sweep
      reuses the saved ASR words and tries pause thresholds; prints the best set.
"""

import argparse
import csv
import json
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "bridge"))
os.environ.setdefault("CLASSIFIER_URL", "http://127.0.0.1:5001")

import pipeline  # noqa: E402
from chat_builder import DEFAULT_PARAMS, build_cha  # noqa: E402
from cleaner import cha_file_to_text  # noqa: E402

AUDIO_EXT = (".wav", ".mp3", ".flac")
BULLET = re.compile(r"[\x15•](\d+)_(\d+)[\x15•]")


def par_spans(cha_path):
    """(start_s, end_s) for every *PAR utterance that carries a time bullet."""
    spans, current = [], None
    with open(cha_path, encoding="utf-8", errors="replace") as f:
        for line in f:
            if line.startswith("*"):
                current = line.startswith("*PAR:")
            if current:
                for a, b in BULLET.findall(line):
                    spans.append((int(a) / 1000.0, int(b) / 1000.0))
    return spans


def prepare_audio(src, dst, spans):
    if spans:
        expr = "+".join("between(t,{:.3f},{:.3f})".format(a, b) for a, b in spans)
        af = ["-af", "aselect='{}',asetpts=N/SR/TB".format(expr)]
    else:
        af = []
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", src] + af + \
          ["-ar", "16000", "-ac", "1", "-sample_fmt", "s16", dst]
    subprocess.run(cmd, check=True)


def find_pairs(folder):
    pairs = []
    for name in sorted(os.listdir(folder)):
        stem, ext = os.path.splitext(name)
        if ext.lower() in AUDIO_EXT:
            cha = os.path.join(folder, stem + ".cha")
            if os.path.exists(cha):
                pairs.append((stem, os.path.join(folder, name), cha))
    return pairs


def counts_row(counts, text):
    return {
        "words": len(text.split()),
        "fillers": counts["filler_count"],
        "pauses": counts["unfilled_pause_count"],
        "repetitions": counts["repetition_count"],
        "fragments": counts["fragment_count"],
    }


def run(args):
    os.makedirs(args.out, exist_ok=True)
    rows = []
    for stem, audio, hand_cha in find_pairs(args.pairs):
        d = os.path.join(args.out, stem)
        os.makedirs(d, exist_ok=True)
        spans = [] if args.keep_examiner else par_spans(hand_cha)
        prepare_audio(audio, os.path.join(d, "s.wav"), spans)
        pipeline.filter_audio(os.path.join(d, "s.wav"), os.path.join(d, "s_f.wav"))
        pipeline.to_mp3(os.path.join(d, "s_f.wav"), os.path.join(d, "s.mp3"))
        words_path = os.path.join(d, "words.json")
        if os.path.exists(words_path):
            words = json.load(open(words_path))
        else:
            words = pipeline.transcribe(os.path.join(d, "s_f.wav"))
            json.dump(words, open(words_path, "w"))
        with open(os.path.join(d, "s.cha"), "w") as f:
            f.write(build_cha(words, stem))

        hand_text, hand_counts = cha_file_to_text(hand_cha, args.pause_dots)
        edge_text, edge_counts = cha_file_to_text(os.path.join(d, "s.cha"), args.pause_dots)
        mp3 = os.path.join(d, "s.mp3")
        hand_pred = pipeline.classify(hand_text, mp3, args.task)
        edge_pred = pipeline.classify(edge_text, mp3, args.task)

        row = {"recording": stem, "participant_audio_spans": len(spans)}
        for k, v in counts_row(hand_counts, hand_text).items():
            row["hand_" + k] = v
        for k, v in counts_row(edge_counts, edge_text).items():
            row["edge_" + k] = v
        row["hand_prediction"] = hand_pred["prediction"]
        row["edge_prediction"] = edge_pred["prediction"]
        row["hand_p_dementia"] = hand_pred["dementia_probability"]
        row["edge_p_dementia"] = edge_pred["dementia_probability"]
        row["same_prediction"] = hand_pred["prediction"] == edge_pred["prediction"]
        rows.append(row)
        print("{}: hand {} ({}%), edge {} ({}%)".format(
            stem, row["hand_prediction"], row["hand_p_dementia"],
            row["edge_prediction"], row["edge_p_dementia"]))

    if not rows:
        sys.exit("no audio + .cha pairs found in " + args.pairs)
    with open(os.path.join(args.out, "parity_results.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    write_table(rows, os.path.join(args.out, "parity_table.md"))
    agree = sum(r["same_prediction"] for r in rows)
    print("\nSame prediction on {} of {}. Table: {}/parity_table.md".format(agree, len(rows), args.out))


def write_table(rows, path):
    cols = ["words", "fillers", "pauses", "repetitions", "fragments"]
    lines = ["| Recording | " + " | ".join("{} (hand / edge)".format(c) for c in cols)
             + " | Prediction (hand / edge) | P(dementia) % (hand / edge) |",
             "|" + " --- |" * (len(cols) + 3)]
    for r in rows:
        cells = ["{} / {}".format(r["hand_" + c], r["edge_" + c]) for c in cols]
        lines.append("| {} | {} | {} / {} | {} / {} |".format(
            r["recording"], " | ".join(cells), r["hand_prediction"], r["edge_prediction"],
            r["hand_p_dementia"], r["edge_p_dementia"]))
    agree = sum(r["same_prediction"] for r in rows)
    lines.append("\nSame prediction on {} of {} recordings.".format(agree, len(rows)))
    open(path, "w").write("\n".join(lines) + "\n")


def sweep(args):
    """Try pause-band scales on saved ASR words; report the one closest to hand pause counts."""
    pairs = find_pairs(args.pairs)
    best = None
    for scale in (0.6, 0.8, 1.0, 1.2, 1.5, 2.0):
        params = {k: v * scale for k, v in DEFAULT_PARAMS.items()}
        err = 0
        for stem, _audio, hand_cha in pairs:
            words_path = os.path.join(args.out, stem, "words.json")
            if not os.path.exists(words_path):
                sys.exit("run without --sweep first so the ASR words are saved")
            tmp = os.path.join(args.out, stem, "sweep.cha")
            with open(tmp, "w") as f:
                f.write(build_cha(json.load(open(words_path)), stem, params))
            _, hc = cha_file_to_text(hand_cha)
            _, ec = cha_file_to_text(tmp)
            err += abs(hc["unfilled_pause_count"] - ec["unfilled_pause_count"])
        print("scale {:.1f}  pause_short {:.2f} s  total |pause count error| {}".format(
            scale, params["pause_short"], err))
        if best is None or (err, abs(scale - 1)) < (best[0], abs(best[1] - 1)):  # ties keep the default
            best = (err, scale, params)
    print("\nbest: scale {} -> {}".format(best[1], {k: round(v, 3) for k, v in best[2].items()}))
    print("set these in bridge/chat_builder.py DEFAULT_PARAMS, then rerun without --sweep")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pairs", required=True, help="folder of matching audio + .cha files")
    ap.add_argument("--out", default="parity", help="output folder")
    ap.add_argument("--task", default="cookie")
    ap.add_argument("--keep-examiner", action="store_true", help="do not cut audio to *PAR spans")
    ap.add_argument("--pause-dots", action="store_true", help="send pauses as ' ...' in the text")
    ap.add_argument("--sweep", action="store_true", help="tune pause thresholds on saved ASR words")
    a = ap.parse_args()
    sweep(a) if a.sweep else run(a)
