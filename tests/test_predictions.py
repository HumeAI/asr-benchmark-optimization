import json

import pytest

from benchmark_optimization import predictions


def _write_manifest(path, rows):
    with open(path, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


LEADERBOARD_ROWS = [
    {"audio_filepath": "clip1", "duration": 3.0, "time": 0.1, "text": "Mr. Smith spoke", "pred_text": "mister Smith spoke"},
    {"audio_filepath": "clip2", "duration": 4.0, "time": 0.1, "text": "the report is adopted", "pred_text": "the report is adopted"},
]


def test_loads_open_asr_leaderboard_manifest(tmp_path):
    p = tmp_path / "whisper-large-v3.jsonl"
    _write_manifest(p, LEADERBOARD_ROWS)
    ps = predictions.load_manifest(p)
    assert ps.models == ["whisper-large-v3"]
    assert len(ps) == 2
    assert ps.refs["clip1"] == "Mr. Smith spoke"
    assert ps.hyps["clip1"]["whisper-large-v3"] == "mister Smith spoke"


def test_joins_models_on_clip_key(tmp_path):
    for name in ("model_a", "model_b"):
        _write_manifest(tmp_path / f"{name}.jsonl", LEADERBOARD_ROWS)
    ps = predictions.load_dir(tmp_path)
    assert ps.models == ["model_a", "model_b"]
    assert set(ps.hyps["clip1"]) == {"model_a", "model_b"}
    assert ps.coverage() == {"model_a": 2, "model_b": 2}


def test_missing_clip_is_absent_not_empty(tmp_path):
    # A partial run must not read as "transcribed nothing" — the probes treat
    # those differently.
    _write_manifest(tmp_path / "full.jsonl", LEADERBOARD_ROWS)
    _write_manifest(tmp_path / "partial.jsonl", LEADERBOARD_ROWS[:1])
    ps = predictions.load_dir(tmp_path)
    assert set(ps.hyps["clip2"]) == {"full"}
    assert ps.coverage() == {"full": 2, "partial": 1}
    # require_all drops the clip rather than inventing a hypothesis.
    assert len(list(ps.clips(require_all=True))) == 1


def test_null_hypothesis_row_is_skipped(tmp_path):
    rows = LEADERBOARD_ROWS + [{"audio_filepath": "clip3", "text": "x y z", "pred_text": None}]
    _write_manifest(tmp_path / "m.jsonl", rows)
    ps = predictions.load_manifest(tmp_path / "m.jsonl")
    assert "clip3" not in ps.refs


@pytest.mark.parametrize("position", [0, 2])
def test_one_missing_key_does_not_break_other_clip_joins(tmp_path, position):
    _write_manifest(tmp_path / "full.jsonl", LEADERBOARD_ROWS)
    rows = LEADERBOARD_ROWS.copy()
    rows.insert(position, {"text": "unknown", "pred_text": "unknown"})
    _write_manifest(tmp_path / "partial.jsonl", rows)

    ps = predictions.load_dir(tmp_path)
    assert set(ps.refs) == {"clip1", "clip2", f"partial:{position}"}
    assert len(list(ps.clips(require_all=True))) == 2


@pytest.mark.parametrize("placeholder", [{}, {"pred_text": None}])
def test_leading_unscored_row_keeps_original_row_numbers_and_empty_predictions(tmp_path, placeholder):
    p = tmp_path / "m.jsonl"
    _write_manifest(p, [{"text": "skipped", **placeholder}, {"text": "silence", "pred_text": ""}])
    ps = predictions.load_manifest(p)
    assert ps.refs == {"m:1": "silence"}
    assert ps.hyps == {"m:1": {"m": ""}}


@pytest.mark.parametrize("hyp_field", [None, "decoded"])
def test_unscored_row_can_establish_the_clip_key(tmp_path, hyp_field):
    _write_manifest(tmp_path / "full.jsonl", LEADERBOARD_ROWS)
    field = hyp_field or "pred_text"
    rows = [
        {"audio_filepath": "clip1", "id": 1, "text": "Mr. Smith spoke", field: None},
        {"id": 7, "text": "unknown", field: "unknown"},
        {"audio_filepath": "clip2", "id": 2, "text": "the report is adopted", field: "report"},
    ]
    _write_manifest(tmp_path / "partial.jsonl", rows)
    ps = predictions.load_manifest(tmp_path / "full.jsonl")
    predictions.load_manifest(tmp_path / "partial.jsonl", into=ps, hyp_field=hyp_field)

    assert set(ps.refs) == {"clip1", "partial:1", "clip2"}
    assert set(ps.hyps["clip1"]) == {"full"}
    assert set(ps.hyps["clip2"]) == {"full", "partial"}


def test_unscored_row_can_establish_the_reference_column(tmp_path):
    path = tmp_path / "partial.jsonl"
    rows = [
        {"id": 0, "text": "skipped", "decoded": None},
        {"id": 1, "ref": "other", "decoded": "one"},
        {"id": 2, "text": "two", "ref": "other", "decoded": "two"},
    ]
    _write_manifest(path, rows)

    ps = predictions.load_manifest(path, hyp_field="decoded")
    assert ps.refs["2"] == "two"


def test_all_null_run_leaves_other_models_untouched(tmp_path):
    p = tmp_path / "empty.jsonl"
    _write_manifest(p, [dict(row, pred_text=None) for row in LEADERBOARD_ROWS])
    ps = predictions.PredictionSet()
    ps.add("clip1", "Mr. Smith spoke", "other", "Mr. Smith spoke")
    assert predictions.load_manifest(p, into=ps) is ps
    assert ps.coverage() == {"other": 1}


@pytest.mark.parametrize("keyless_first", [True, False])
def test_generated_key_cannot_absorb_a_real_clip(tmp_path, keyless_first):
    missing = {"text": "one", "pred_text": "one"}
    named = {"audio_filepath": f"m:{0 if keyless_first else 1}", "text": "two", "pred_text": "two"}
    path = tmp_path / "m.jsonl"
    _write_manifest(path, [missing, named] if keyless_first else [named, missing])
    with pytest.raises(ValueError, match="fallback"):
        predictions.load_manifest(path)


def test_fallback_cannot_join_a_different_manifest(tmp_path):
    _write_manifest(tmp_path / "a.jsonl", [{"text": "one", "pred_text": "one"}])
    _write_manifest(tmp_path / "b.jsonl", [{"id": "a:0", "text": "two", "pred_text": "two"}])
    with pytest.raises(ValueError, match="fallback"):
        predictions.load_dir(tmp_path)


def test_csv_blank_keys_are_separate_but_an_empty_prediction_is_scored(tmp_path):
    path = tmp_path / "m.csv"
    path.write_text("id,reference,hypothesis\n,one,one\n,two,two\n0,silence,\n", encoding="utf-8")
    ps = predictions.load_manifest(path)
    assert ps.hyps == {"m:0": {"m": "one"}, "m:1": {"m": "two"}, "0": {"m": ""}}


def test_alternate_column_names(tmp_path):
    rows = [{"id": "c1", "reference": "a b c", "hypothesis": "a b d"}]
    _write_manifest(tmp_path / "m.jsonl", rows)
    ps = predictions.load_manifest(tmp_path / "m.jsonl")
    assert ps.refs["c1"] == "a b c"
    assert ps.hyps["c1"]["m"] == "a b d"


def test_unrecognised_columns_raise_with_guidance(tmp_path):
    _write_manifest(tmp_path / "m.jsonl", [{"a": 1, "b": 2}])
    with pytest.raises(ValueError, match="ref_field"):
        predictions.load_manifest(tmp_path / "m.jsonl")


def test_reference_conflicts_are_recorded(tmp_path):
    _write_manifest(tmp_path / "a.jsonl", [{"audio_filepath": "c1", "text": "a b c", "pred_text": "a b c"}])
    _write_manifest(tmp_path / "b.jsonl", [{"audio_filepath": "c1", "text": "a b DIFFERENT", "pred_text": "a b c"}])
    ps = predictions.load_dir(tmp_path)
    assert ps.ref_conflicts == {"c1"}


def test_normalized_leaves_original_untouched(tmp_path):
    _write_manifest(tmp_path / "m.jsonl", LEADERBOARD_ROWS)
    ps = predictions.load_manifest(tmp_path / "m.jsonl")
    norm = ps.normalized()
    assert ps.refs["clip1"] == "Mr. Smith spoke"
    # Whichever normalizer is active, casing is folded and the objects differ.
    assert norm.refs["clip1"] != ps.refs["clip1"]
    assert norm.refs["clip1"] == norm.refs["clip1"].lower()


def test_empty_dir_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        predictions.load_dir(tmp_path)


def test_csv_source(tmp_path):
    p = tmp_path / "m.csv"
    p.write_text("audio_filepath,text,pred_text\nc1,a b c,a b d\n", encoding="utf-8")
    ps = predictions.load_manifest(p)
    assert ps.hyps["c1"]["m"] == "a b d"
