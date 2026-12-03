import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from chat_builder import NoSpeechError, build_cha, words_to_utterances  # noqa: E402
from cleaner import cha_file_to_text  # noqa: E402


def W(*triples):
    return [{"word": w, "start": s, "end": e} for w, s, e in triples]


def test_filler_becomes_chat_code():
    u = words_to_utterances(W(("I", 0, .2), (" um,", .22, .4), (" see", .42, .6)))
    assert u == ["I &-um see ."]


def test_filler_spelling_variants():
    u = words_to_utterances(W(("Ummm", 0, .2), (" uhh", .22, .4), (" Mm-hmm.", .42, .6)))
    assert u == ["&-um &-uh &-mhm ."]


@pytest.mark.parametrize("gap,marker", [
    (0.10, None), (0.30, "(.)"), (0.70, "(..)"), (1.50, "(...)"), (2.43, "(2.4)")])
def test_pause_bands(gap, marker):
    u = words_to_utterances(W(("a", 0, .5), (" b", .5 + gap, 1.0 + gap)))
    expected = "a {} b .".format(marker) if marker else "a b ."
    assert u == [expected]


def test_immediate_repetition():
    u = words_to_utterances(W(("the", 0, .1), (" the", .12, .2), (" cookie", .22, .5)))
    assert u == ["the [/] the cookie ."]


def test_triple_repetition_and_pause_between():
    u = words_to_utterances(W(("the", 0, .1), (" the", .5, .6), (" the", .62, .7)))
    assert u == ["the [/] (.) the [/] the ."]


def test_fragment():
    u = words_to_utterances(W(("wa-", 0, .2), (" water", .22, .5)))
    assert u == ["&+wa water ."]


def test_punctuation_splits_utterances_and_keeps_question():
    u = words_to_utterances(W(("Done.", 0, .3), (" Is", 3.0, 3.2), (" it?", 3.22, 3.5)))
    assert u == ["done .", "is it ?"]


def test_no_trailing_pause_before_terminator():
    u = words_to_utterances(W(("a", 0, .2), (" ...", 1.0, 1.1)))
    assert u == ["a ."]


def test_empty_raises():
    with pytest.raises(NoSpeechError):
        words_to_utterances(W((" ", 0, .1)))


def test_full_file_round_trip_through_training_cleaner(tmp_path):
    cha = build_cha(W(("The", 0, .2), (" uh", .6, .8), (" boy", .82, 1.0),
                      (" the", 1.02, 1.1), (" the", 1.12, 1.2), (" jar.", 1.22, 1.5)),
                    "session_test")
    assert cha.startswith("@UTF8\n@Begin\n")
    assert "*PAR:\tthe (.) &-uh boy the [/] the jar .\n" in cha
    assert cha.endswith("@End\n")
    p = tmp_path / "s.cha"
    p.write_text(cha)
    text, counts = cha_file_to_text(str(p))
    assert "uh" in text.split()          # training cleaner keeps fillers as words
    assert counts["filler_count"] == 1
    assert counts["unfilled_pause_count"] == 1
    assert counts["repetition_count"] == 1
