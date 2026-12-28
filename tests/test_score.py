import json

import polars as pl
import pytest

from bangla_ocr import predict, score
from bangla_ocr.download import sha256_file


def labels(*texts: str) -> pl.DataFrame:
    n = len(texts)
    return pl.DataFrame(
        {
            "id": [f"r{i}" for i in range(n)],
            "text_id": [f"t{i}" for i in range(n)],
            "page": [None] * n,
            "source": ["synth"] * n,
            "level": ["clean"] * n,
            "font": ["F"] * n,
            "region_type": [None] * n,
            "text": list(texts),
        },
        schema_overrides={"region_type": pl.String, "page": pl.String},
    )


def preds(*hyps: str | None, error: str | None = None) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "id": [f"r{i}" for i in range(len(hyps))],
            "pred": list(hyps),
            "seconds": [0.1] * len(hyps),
            "error": [error if h is None else None for h in hyps],
            "meta": [None] * len(hyps),
        },
        schema=predict.SCHEMA,
    )


def test_perfect_prediction_has_no_edits():
    r = score.score_rows(labels("আমি ভাত খাই"), preds("আমি ভাত খাই")).row(0, named=True)
    assert (r["char_edits"], r["chars"], r["word_edits"], r["words"]) == (0, 11, 0, 3)
    assert r["empty"] is False


@pytest.mark.parametrize("hyp", ["", None])  # empty output and an errored row score the same
def test_empty_or_error_costs_every_label_char(hyp):
    df = score.score_rows(labels("কর্ম"), preds(hyp, error="RuntimeError: x"))
    assert df["char_edits"][0] == df["chars"][0] == 4
    assert df["empty"][0]


def test_prediction_normalised_like_labels():
    # ZWJ + extra whitespace in the output are not OCR errors
    df = score.score_rows(labels("আমি ভাত"), preds("  আমি\u200d   ভাত\n"))
    assert df["char_edits"][0] == 0
    assert df["hyp"][0] == "আমি ভাত"


def test_precomposed_nukta_letters_are_not_errors():
    # EasyOCR emits U+09DF (precomposed); NFC labels store U+09AF + U+09BC (composition exclusion)
    label = "আমি " + chr(0x09AF) + chr(0x09BC)
    df = score.score_rows(labels(label), preds("আমি " + chr(0x09DF)))
    assert df["char_edits"][0] == 0


def test_insertions_can_exceed_label_length():
    df = score.score_rows(labels("কখ"), preds("কখগঘঙ"))
    assert df["char_edits"][0] == 3 > df["chars"][0]  # row CER 1.5: not clipped


def test_missing_prediction_refuses_to_score():
    with pytest.raises(ValueError, match="1 ids have no prediction"):
        score.score_rows(labels("ক", "খ"), preds("ক"))


def test_summary_is_micro_averaged():
    rows = score.score_rows(labels("কখগঘঙচছজঝঞ", "কখ"), preds("কখগঘঙচছজঝঞ", ""))
    s = score.summarise(rows, []).row(0, named=True)
    assert s["cer"] == pytest.approx(2 / 12)  # not mean(0, 1) = 0.5
    assert (s["n"], s["empty_rate"], s["errors"]) == (2, 0.5, 0)


def test_score_refuses_predictions_on_other_data(tmp_path):
    split = tmp_path / "test.parquet"
    labels("ক").write_parquet(split)
    run = tmp_path / "run"
    run.mkdir()
    preds("ক").write_parquet(run / "part-00000.parquet")
    (run / "config.json").write_text(json.dumps({"data_sha256": "0" * 64}), encoding="utf-8")
    with pytest.raises(ValueError, match="different data"):
        score.score(run, split)
    (run / "config.json").write_text(json.dumps({"data_sha256": sha256_file(split)}))
    assert score.score(run, split)["char_edits"].to_list() == [0]


def many() -> pl.DataFrame:
    """20 texts x 2 fonts; engine output drops the last char of every 3rd row."""
    texts = [("কখগঘঙ" * 3)[: 5 + i % 7] for i in range(20)] * 2
    hyps = [t[:-1] if i % 3 == 0 else t for i, t in enumerate(texts)]
    return score.score_rows(
        labels(*texts).with_columns(text_id=pl.Series([f"t{i % 20}" for i in range(40)])),
        preds(*hyps),
    )


def test_summary_ci_brackets_cer_and_counts_clusters():
    s = score.summarise(many(), [], "text_id").row(0, named=True)
    assert (s["n"], s["clusters"]) == (40, 20)
    assert s["cer_low"] < s["cer"] < s["cer_high"]


def test_summary_ci_per_group_with_null_key():
    s = score.summarise(many(), ["region_type"], "text_id")  # region_type all null
    assert s.height == 1 and s["clusters"][0] == 20 and s["cer_low"][0] < s["cer_high"][0]


def test_compare_same_engine_is_no_difference():
    rows = many()
    c = score.compare(rows, rows, ["level"], "text_id").row(0, named=True)
    assert (c["diff"], c["low"], c["high"], c["clear"]) == (0.0, 0.0, 0.0, False)


def test_compare_on_one_cluster_is_never_clear():
    worse = many().with_columns(text_id=pl.lit("t0"))  # e.g. a slice from a single page
    perfect = worse.with_columns(char_edits=pl.lit(0, dtype=pl.Int64))
    c = score.compare(perfect, worse, [], "text_id").row(0, named=True)
    assert c["clusters"] == 1 and c["low"] == c["high"] == c["diff"] < 0  # zero-width CI
    assert c["clear"] is False


def test_compare_sign_negative_when_a_is_better():
    worse = many()
    perfect = worse.with_columns(char_edits=pl.lit(0, dtype=pl.Int64))
    c = score.compare(perfect, worse, [], "text_id").row(0, named=True)
    assert c["diff"] == pytest.approx(-c["cer_b"]) and c["high"] < 0 and c["clear"]
    assert c["clusters"] == 20


def test_score_only_sample_ids(tmp_path):
    split = tmp_path / "test.parquet"
    labels("ক", "খ", "গ").write_parquet(split)
    run = tmp_path / "run"
    run.mkdir()
    preds("ক", "x").write_parquet(run / "part-00000.parquet")  # r2 never predicted
    (run / "config.json").write_text(json.dumps({"data_sha256": sha256_file(split)}))
    with pytest.raises(ValueError, match="1 ids have no prediction"):
        score.score(run, split)
    rows = score.score(run, split, ids=["r1", "r0"])
    assert rows.sort("id")["char_edits"].to_list() == [0, 1]
    with pytest.raises(ValueError, match="1 ids have no prediction"):
        score.score(run, split, ids=["r0", "r2"])  # sampled but not predicted
    with pytest.raises(ValueError, match="1 sample ids are not in"):
        score.score(run, split, ids=["r0", "nope"])
