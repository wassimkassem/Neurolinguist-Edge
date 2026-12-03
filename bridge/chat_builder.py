"""
Speech-to-CHAT builder.

Turns ASR words with timings into a CLAN/CHAT (.cha) transcript that marks the
disfluencies the NeuroLinguist classifier was trained on:

    filled pause       ASR word in the filler set      ->  &-uh, &-um, ...
    silent gap         gap between word timings         ->  (.)  (..)  (...)  (2.4)
    immediate repeat   same word twice in a row         ->  the [/] the
    broken-off word    ASR token ending in "-"          ->  &+th
    utterance end      sentence punctuation             ->  new *PAR: line, " ."

Input words are dicts: {"word": str, "start": float, "end": float} (seconds),
in time order, as returned by faster-whisper with word_timestamps=True.
"""

import re

# Spoken form (after normalising) -> CHAT filler code written after "&-".
# Matches the filler codes counted by the training cleaner
# (classifier/scripts/preprocess_transcripts/02_clean_transcripts.py).
FILLER_MAP = {
    "uh": "uh", "uhh": "uh", "uhhh": "uh",
    "um": "um", "umm": "um", "ummm": "um", "erm": "um",
    "er": "er", "err": "er",
    "ah": "ah", "ahh": "ah",
    "hm": "hm", "hmm": "hmm", "hmmm": "hmm",
    "mm": "mm", "mmm": "mm",
    "mhm": "mhm", "mmhmm": "mhm", "mm-hmm": "mhm", "mm-hm": "mhm",
    "uhhuh": "uhhuh", "uh-huh": "uhhuh",
    "eh": "eh", "huh": "huh",
}

DEFAULT_PARAMS = {
    # Silent-gap bands in seconds: [short, medium, long, timed)
    # gap < short           -> nothing
    # short <= gap < medium -> (.)
    # medium <= gap < long  -> (..)
    # long <= gap < timed   -> (...)
    # gap >= timed          -> (2.4)  (CHAT timed pause)
    # Starting values; tools/parity_check.py tunes them against Pitt hand transcripts.
    "pause_short": 0.25,
    "pause_medium": 0.5,
    "pause_long": 1.0,
    "pause_timed": 2.0,
}

_TERMINATORS = (".", "?", "!")
_EDGE_PUNCT = "\"'“”‘’,;:()[]{}…"


class NoSpeechError(ValueError):
    """Raised when the ASR output holds no words to transcribe."""


def normalise(raw):
    """Return (token, terminator, is_fragment) for one ASR word.

    token is lowercase with edge punctuation removed ('' if nothing is left);
    terminator is '.', '?', '!' or None; is_fragment is True for 'th-'.
    """
    w = raw.strip()
    terminator = None
    # Strip trailing ellipsis / terminators, remembering the last real one.
    while w and w[-1] in ".?!…":
        if w[-1] in _TERMINATORS and terminator is None:
            terminator = w[-1]
        w = w[:-1]
    w = w.strip(_EDGE_PUNCT + " ").lstrip(".…")
    is_fragment = w.endswith("-") or w.endswith("—") or w.endswith("–")
    w = w.rstrip("-—–")
    w = w.lower()
    # CHAT keeps the pronoun I capitalised (I, I'm, I'll, I've, I'd).
    w = re.sub(r"^i(?=$|')", "I", w)
    return w, terminator, is_fragment


def _pause_marker(gap, p):
    if gap < p["pause_short"]:
        return None
    if gap < p["pause_medium"]:
        return "(.)"
    if gap < p["pause_long"]:
        return "(..)"
    if gap < p["pause_timed"]:
        return "(...)"
    return "({:.1f})".format(gap)


def words_to_utterances(words, params=None):
    """Convert timed ASR words into a list of CHAT utterance strings."""
    p = dict(DEFAULT_PARAMS)
    if params:
        p.update(params)

    utterances = []
    tokens = []          # tokens of the current utterance
    last_lex_idx = None  # index in tokens of the last lexical (non-filler) word
    last_lex_word = None
    prev_end = None

    def close(term):
        nonlocal tokens, last_lex_idx, last_lex_word
        # Drop trailing pause markers: CHAT does not end an utterance on a pause.
        while tokens and tokens[-1].startswith("("):
            tokens.pop()
        if any(not t.startswith("(") and t != "[/]" for t in tokens):
            utterances.append(" ".join(tokens) + " " + (term or "."))
        tokens = []
        last_lex_idx = None
        last_lex_word = None

    for w in words:
        token, terminator, is_fragment = normalise(w.get("word", ""))
        start = float(w.get("start", 0.0))
        end = float(w.get("end", start))

        if not token:
            if terminator and tokens:
                close(terminator)
            prev_end = end
            continue

        # Silent gap before this word (only inside an utterance).
        if prev_end is not None and tokens:
            marker = _pause_marker(start - prev_end, p)
            if marker:
                tokens.append(marker)

        filler = FILLER_MAP.get(token.lower())
        if filler:
            tokens.append("&-" + filler)
        elif is_fragment:
            tokens.append("&+" + token)
        else:
            if last_lex_word is not None and token.lower() == last_lex_word.lower():
                # Immediate repetition: mark the earlier copy as retraced.
                tokens.insert(last_lex_idx + 1, "[/]")
            tokens.append(token)
            last_lex_idx = len(tokens) - 1
            last_lex_word = token

        prev_end = end
        if terminator:
            close(terminator)

    if tokens:
        close(".")

    if not utterances:
        raise NoSpeechError("no words in the ASR output")
    return utterances


def build_cha(words, media_name, params=None, corpus="Edge"):
    """Return a complete .cha file (str) for one recording."""
    utterances = words_to_utterances(words, params)
    lines = [
        "@UTF8",
        "@Begin",
        "@Languages:\teng",
        "@Participants:\tPAR Participant",
        "@ID:\teng|{}|PAR|||||Participant|||".format(corpus),
        "@Media:\t{}, audio".format(media_name),
    ]
    lines += ["*PAR:\t" + u for u in utterances]
    lines.append("@End")
    return "\n".join(lines) + "\n"
