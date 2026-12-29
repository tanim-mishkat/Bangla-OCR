import polars as pl

from bangla_ocr.sensitivity import compare, drop_leaders, fold_lookalikes, letters_only, rescore


def rows(*pairs: tuple[str, str]) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "id": [f"r{i}" for i in range(len(pairs))],
            "text_id": [f"t{i}" for i in range(len(pairs))],
            "text": [p[0] for p in pairs],
            "hyp": [p[1] for p in pairs],
        }
    )


def test_lookalikes_become_the_common_character():
    assert fold_lookalikes("\u09f0\u09f7") == "\u09b0\u0964"


def test_letters_only_keeps_letters_signs_and_digits():
    assert letters_only("কি, ৫ খাঁ। a1 | ॥ \u09f7") == "কি৫খাঁ"


def test_letters_only_folds_assamese_ra():
    assert letters_only("\u09f0") == "\u09b0"


def test_leader_dots_are_dropped_with_or_without_spaces():
    assert drop_leaders("কখ ........ ৪০") == drop_leaders("কখ .... .... ৪০") == "কখ ৪০"
    assert drop_leaders(".... ....") == ""


def test_one_or_two_dots_are_not_leaders():
    assert drop_leaders("মো. ক.খ. গ") == "মো. ক.খ. গ"


def test_policy_applies_to_label_and_output():
    df = rows(("ক\u09f7", "ক\u0964"), ("ক\u0964", "ক\u09f7"))
    assert rescore(df, "strict")["char_edits"].to_list() == [1, 1]
    assert rescore(df, "lookalikes")["char_edits"].to_list() == [0, 0]


def test_letters_policy_shortens_the_denominator_too():
    out = rescore(rows(("ক খ।", "ক গ|")), "letters")
    assert out["chars"].to_list() == [2] and out["char_edits"].to_list() == [1]


def test_text_invented_for_a_label_without_letters_still_counts():
    out = rescore(rows((".... ....", "কখ")), "letters")
    assert out["chars"].to_list() == [0] and out["char_edits"].to_list() == [2]


def test_compare_reports_every_policy():
    a = rows(("কখ।", "কখ।"), ("গঘ।", "গঘ।"))
    b = rows(("কখ।", "কখ|"), ("গঘ।", "গঘ|"))
    out = compare(a, b, "text_id")
    assert out["policy"].to_list() == ["strict", "lookalikes", "leaders", "letters"]
    assert out["diff"].round(3).to_list() == [-0.333, -0.333, -0.333, 0.0]
