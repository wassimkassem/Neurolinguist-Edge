"""run_session passes every marker (with percentile) through to the device."""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pipeline  # noqa: E402


def test_features_list_is_added_and_top3_unchanged(tmp_path, monkeypatch):
    open(tmp_path / "s.wav", "wb").write(b"RIFF")
    monkeypatch.setattr(pipeline, "filter_audio", lambda a, b: open(b, "wb").close())
    monkeypatch.setattr(pipeline, "to_mp3", lambda a, b: open(b, "wb").close())
    monkeypatch.setattr(pipeline, "cha_file_to_text", lambda path, dots: ("the boy uh takes", {}))
    feats = [{"name": "filler_rate", "value": 0.083, "z_score": 4.512, "percentile": 99.9,
              "mean": 0.021, "std": 0.014},
             {"name": "pitch_range", "value": 61.0, "z_score": -4.2, "percentile": 0.1,
              "mean": 150.0, "std": 21.0},
             {"name": "repetition_rate", "value": 0.05, "z_score": 4.5, "percentile": 99.9,
              "mean": 0.01, "std": 0.009},
             {"name": "word_count", "value": 40, "z_score": -0.5, "percentile": 30.9,
              "mean": 60, "std": 40}]
    pred = {"prediction": "Dementia", "confidence": 88.0, "dementia_probability": 88.0,
            "top_features": feats[:3], "all_features_norm": feats}
    monkeypatch.setattr(pipeline, "classify", lambda *a, **k: pred)
    words = [{"word": "the", "start": 0.0, "end": 0.2}, {"word": "boy", "start": 0.3, "end": 0.6}]
    res = pipeline.run_session(str(tmp_path), words=words)
    assert res["top_features"] == [{"name": f["name"], "z_score": f["z_score"]} for f in feats[:3]]
    assert len(res["features"]) == 4
    assert res["features"][0] == {"name": "filler_rate", "z": 4.51, "pct": 99.9,
                                  "value": 0.083, "mean": 0.021}
    on_disk = json.load(open(tmp_path / "result.json"))
    assert on_disk["features"] == res["features"]
