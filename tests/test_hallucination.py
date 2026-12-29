import polars as pl
import pytest

from bangla_ocr.hallucination import (
    build_lexicon,
    compare,
    hallucination_rows,
    load_lexicon,
    row_stats,
    summarise,
)

LEXICON = frozenset({"আমি", "ভাত", "খাই", "মাছ", "না"})
NUKTA = chr(0x09BC)


def stats(ref: str, hyp: str) -> dict:
    return row_stats(ref, hyp, LEXICON)


# --- row_stats ---


def test_perfect_output_has_no_wrong_words():
    s = stats("আমি ভাত খাই", "আমি ভাত খাই")
    assert (s["wrong_words"], s["real_wrong"], s["extra_words"]) == (0, 0, 0)
    assert (s["ref_words"], s["ref_real"], s["over"]) == (3, 3, False)


def test_real_word_substitution_is_a_fluent_error():
    s = stats("আমি ভাত খাই", "আমি মাছ খাই")  # reads fine, says something else
    assert (s["wrong_words"], s["real_wrong"], s["extra_words"]) == (1, 1, 0)


def test_non_word_substitution_is_a_visible_error():
    s = stats("আমি ভাত খাই", "আমি ভাতট খাই")
    assert (s["wrong_words"], s["real_wrong"]) == (1, 0)


@pytest.mark.parametrize(
    "hyp",
    [
        "আমি ভাত খাই|",  # mark swapped
        "আমি ভাত খাই |",  # mark detached: must not turn the correct খাই into an extra word
        "আমি ভাত খাই",  # mark dropped
        "আমি, ভাত (খাই) ।",
        "আমি ভাত খাই ১২",  # digits are not words
    ],
)
def test_punctuation_and_digits_are_not_word_errors(hyp):
    s = stats("আমি ভাত খাই।", hyp)  # these cost CER, not words
    assert (s["wrong_words"], s["extra_words"], s["ref_words"]) == (0, 0, 3)


def test_a_split_word_is_a_wrong_word():
    lexicon = frozenset({"বইমেলা", "মেলা"})
    s = row_stats("বইমেলা", "বই মেলা", lexicon)  # the metric is a proxy: this is not invention
    assert (s["wrong_words"], s["real_wrong"], s["ref_words"]) == (1, 1, 1)


def test_inserted_words_are_extra():
    s = stats("আমি খাই", "আমি ভাত মাছ খাই")
    assert (s["wrong_words"], s["real_wrong"], s["extra_words"]) == (2, 2, 2)
    assert s["over"]  # 15 chars > 1.5 x 7


def test_empty_output_is_not_a_hallucination():
    s = stats("আমি ভাত খাই", "")
    assert (s["wrong_words"], s["extra_words"], s["over"]) == (0, 0, False)
    assert s["ref_words"] == 3


def test_output_for_an_empty_label_is_all_extra():
    s = stats("", "আমি ভাতট")
    assert (s["wrong_words"], s["real_wrong"], s["extra_words"], s["ref_words"]) == (2, 1, 2, 0)
    assert s["over"]


def test_words_for_a_label_without_words_are_extra():
    s = stats("১২", "ভাত মাছট")  # a page number read as text
    assert (s["wrong_words"], s["real_wrong"], s["extra_words"], s["ref_words"]) == (2, 1, 2, 0)


def test_hyphenated_words_are_judged_part_by_part():
    s = stats("ভাত-মাছ", "ভাত-খাই")
    assert (s["wrong_words"], s["real_wrong"], s["ref_words"]) == (1, 1, 2)


def test_short_words_are_not_counted():
    s = stats("আমি ভাত খাই", "আমি ও ত ভাত না খাই")  # stray letters from noise
    assert (s["wrong_words"], s["extra_words"], s["ref_words"]) == (0, 0, 3)
    assert stats("না ও", "না ও")["ref_words"] == 0


def test_short_label_word_read_as_a_long_word_is_wrong():
    s = stats("না", "ভাত")
    assert (s["wrong_words"], s["real_wrong"], s["extra_words"], s["ref_words"]) == (1, 1, 0, 0)


def test_coverage_counts_label_words_the_lexicon_knows():
    s = stats("আমি অচেনা ভাত", "আমি অচেনা ভাত")
    assert (s["ref_words"], s["ref_real"]) == (3, 2)


def test_over_generation_is_strictly_more_than_the_factor():
    assert not stats("আমি", "আমিx")["over"]  # 4 chars vs 3 * 1.5 = 4.5
    assert stats("আমি", "আমিxy")["over"]
    assert not stats("কখ", "কখগ")["over"]  # exactly 1.5 x is not over


# --- frames ---


def rows() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "id": ["a", "b", "c", "d"],
            "text_id": ["t0", "t0", "t1", "t2"],
            "text": ["আমি ভাত খাই", "আমি ভাত খাই", "আমি মাছ খাই না", "ভাত"],
            "hyp": ["আমি মাছ খাই", "আমি ভাতট খাই", "আমি মাছ খাই না", "ভাত মাছ না"],
        }
    )


def test_hallucination_rows_adds_counts():
    out = hallucination_rows(rows(), LEXICON)
    assert out["wrong_words"].to_list() == [1, 1, 0, 1]  # "না" is too short to judge
    assert out["real_wrong"].to_list() == [1, 0, 0, 1]
    assert out["extra_words"].to_list() == [0, 0, 0, 1]
    assert out["over"].to_list() == [False, False, False, True]


def test_summarise_rates():
    s = summarise(hallucination_rows(rows(), LEXICON), "text_id")
    got = dict(zip(s["metric"], zip(s["errors"], s["total"], strict=True), strict=True))
    assert got["real-word errors / label word"] == (2, 10)
    assert got["share of wrong words that are real"] == (2, 3)
    assert got["extra words / label word"] == (1, 10)
    assert got["rows with output > 1.5 x label"] == (1, 4)
    assert got["lexicon coverage of label words"] == (10, 10)
    first = s.row(0, named=True)
    assert first["rate"] == pytest.approx(2 / 10) and first["low"] <= first["rate"] <= first["high"]


@pytest.mark.filterwarnings("ignore:divide by zero")  # 2 toy clusters, one without words
def test_rows_without_label_words_still_count():
    # a page number read as a sentence: no label word, two fluent extra words
    frame = pl.DataFrame(
        {
            "id": ["a", "b"],
            "page": ["p0", "p1"],
            "text": ["আমি ভাত খাই", "১২"],
            "hyp": ["আমি ভাত খাই", "ভাত মাছ"],
        }
    )
    s = summarise(hallucination_rows(frame, LEXICON), "page")
    got = dict(zip(s["metric"], zip(s["errors"], s["total"], strict=True), strict=True))
    assert got["real-word errors / label word"] == (2, 3)
    assert got["extra words / label word"] == (2, 3)


def test_rate_without_any_denominator_is_none():
    frame = pl.DataFrame({"id": ["a"], "page": ["p0"], "text": ["১২"], "hyp": ["১২"]})
    s = summarise(hallucination_rows(frame, LEXICON), "page")
    first = s.row(0, named=True)
    assert (first["errors"], first["total"], first["rate"], first["low"]) == (0, 0, None, None)


# --- lexicon ---


def test_build_lexicon_counts_normalised_bangla_words(tmp_path):
    wiki = tmp_path / "wiki.parquet"
    pl.DataFrame(
        {
            "text": [
                "আমি ভাত খাই। আমি ১২টা ভাত খাই, Bangla text.",
                "আ\u200dমি ভাত",  # ZWJ dropped like in the labels, not a word break
                f"বড{NUKTA} " + chr(0x09DC),  # precomposed ড় -> NFC ড + নুকতা
            ]
        }
    ).write_parquet(wiki)
    lex = build_lexicon(wiki, min_count=1, chunk=2)
    counts = dict(zip(lex["word"], lex["count"], strict=True))
    assert counts == {"আমি": 3, "ভাত": 3, "খাই": 2, "টা": 1, f"বড{NUKTA}": 1, f"ড{NUKTA}": 1}
    assert build_lexicon(wiki, min_count=3)["word"].to_list() == ["আমি", "ভাত"]


def test_load_lexicon(tmp_path):
    path = tmp_path / "lexicon.parquet"
    with pytest.raises(FileNotFoundError):
        load_lexicon(path)
    pl.DataFrame({"word": ["ভাত", "আমি"], "count": [5, 9]}).write_parquet(path)
    assert load_lexicon(path) == frozenset({"আমি", "ভাত"})


def test_compare_is_paired_and_signed():
    base = {"id": ["a", "b"], "text_id": ["t1", "t2"], "text": ["x", "y"], "ref_words": [10, 10]}
    few = pl.DataFrame({**base, "real_wrong": [0, 1]})
    many = pl.DataFrame({**base, "real_wrong": [2, 3]})
    out = compare(few, many, "text_id")
    assert out["diff"] == pytest.approx(-0.2) and out["clear"]
    same = compare(few, few, "text_id")
    assert same["diff"] == 0 and not same["clear"]


def test_compare_with_one_cluster_is_never_clear():
    base = {"id": ["a", "b"], "text_id": ["t", "t"], "text": ["x", "y"], "ref_words": [10, 10]}
    a = pl.DataFrame({**base, "real_wrong": [0, 0]})
    assert not compare(a, a.with_columns(real_wrong=pl.lit(5)), "text_id")["clear"]
