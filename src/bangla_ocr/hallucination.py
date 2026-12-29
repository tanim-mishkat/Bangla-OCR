"""Hallucination check: when an engine is wrong, is it wrong with real words?

A classical OCR engine fails visibly: broken glyphs, non-words, empty output. A language model
can fail fluently: it reads a hard image as a plausible word that is not on the page, or writes
words with no counterpart in the image. Such errors pass a human skim, and CER cannot tell them
from garbage, so they are counted here at word level.

What is counted is real-word errors, a proxy: a word split in two or lines read in another
order can also yield real words. Compare engines on it; read the printed examples.
"""

import re
from pathlib import Path

import polars as pl

from bangla_ocr.bootstrap import cluster_bootstrap, paired_bootstrap
from bangla_ocr.breakdown import align
from bangla_ocr.corpus import WIKI_PATH
from bangla_ocr.normalise import INVISIBLE

# Runs of Bangla letters and signs. Stops before the digits ০-৯ (U+09E6); adds ৰ ৱ.
LETTERS = re.compile("[\u0980-\u09e3\u09f0\u09f1]+")
LEXICON_PATH = Path("data/interim/lexicon.parquet")
# The three thresholds were fixed on Tesseract/EasyOCR output, before any Gemini test call.
MIN_COUNT = 5  # a real word = seen this often in the Wikipedia shard (drops typos, one-offs)
MIN_LETTERS = 3  # shorter words are not counted: noise read as stray letters is often "a word"
OVER = 1.5  # output longer than OVER x the label = over-generation
COUNTS = ["wrong_words", "real_wrong", "extra_words", "ref_words", "ref_real"]


def build_lexicon(
    wiki_path: Path = WIKI_PATH, min_count: int = MIN_COUNT, chunk: int = 5000
) -> pl.DataFrame:
    """Bangla words of the Wikipedia shard with their counts, normalised like the labels."""
    words = (
        pl.col("text")
        .str.replace_all(f"[{''.join(INVISIBLE)}]", "")
        .str.normalize("NFC")
        .str.extract_all(LETTERS.pattern)
        .explode()
        .alias("word")
    )
    articles = pl.scan_parquet(wiki_path)
    counts = []
    for offset in range(0, articles.select(pl.len()).collect().item(), chunk):  # bounded RAM
        part = articles.slice(offset, chunk).select(words).collect()
        counts.append(part.drop_nulls().group_by("word").len("count"))
    total = pl.concat(counts).group_by("word").agg(pl.col("count").sum())
    return total.filter(pl.col("count") >= min_count).sort("word")


def load_lexicon(path: Path = LEXICON_PATH) -> frozenset[str]:
    if not path.exists():
        raise FileNotFoundError(f"{path}: build it with `python -m bangla_ocr.hallucination`")
    return frozenset(pl.read_parquet(path)["word"])


def row_stats(ref: str, hyp: str, lexicon: frozenset[str]) -> dict:
    """Word-level counts for one row; ref and hyp already normalised.

    A word = a run of Bangla letters of at least MIN_LETTERS code points. Digits and
    punctuation are not part of words, so "খাই |" for "খাই।" is no word error (it is in CER).
    A space inside a word is one: "বই মেলা" for "বইমেলা" is a wrong word.
    wrong_words: output words that differ from the label word they stand for, or stand for none
    real_wrong:  wrong words that are real words: the error reads as correct Bangla
    extra_words: wrong words with no label word at all (insertions)
    ref_words, ref_real: label words, and how many the lexicon knows (coverage)
    over: output longer than OVER x the label
    """
    out = dict.fromkeys(COUNTS, 0)
    for op, r, h in align(LETTERS.findall(ref), LETTERS.findall(hyp)):
        if r is not None and len(r) >= MIN_LETTERS:
            out["ref_words"] += 1
            out["ref_real"] += r in lexicon
        if op in ("sub", "ins") and len(h) >= MIN_LETTERS:
            out["wrong_words"] += 1
            out["real_wrong"] += h in lexicon
            out["extra_words"] += op == "ins"
    return out | {"over": len(hyp) > OVER * len(ref)}


def hallucination_rows(rows: pl.DataFrame, lexicon: frozenset[str]) -> pl.DataFrame:
    """Score rows (needs text, hyp) + row_stats columns."""
    extra = [row_stats(ref, hyp, lexicon) for ref, hyp in rows.select("text", "hyp").iter_rows()]
    return pl.concat([rows, pl.DataFrame(extra)], how="horizontal")


def _rate(rows: pl.DataFrame, cluster: str, num: str, den: str) -> dict:
    """sum(num) / sum(den) with a 95% cluster CI.

    Rows with den 0 stay in: words written where the label has none (a page number read as a
    sentence) are what this check is for. Only clusters with nothing in num and den are left
    out of the resampling.
    """
    groups = rows.group_by(cluster).agg(pl.col(num).sum(), pl.col(den).sum())
    groups = groups.filter((pl.col(num) > 0) | (pl.col(den) > 0))
    errors, total = groups[num].sum(), groups[den].sum()
    if not total:
        return {"errors": errors, "total": total, "rate": None, "low": None, "high": None}
    low, high = cluster_bootstrap(groups, cluster, num, den)
    return {"errors": errors, "total": total, "rate": errors / total, "low": low, "high": high}


def summarise(rows: pl.DataFrame, cluster: str) -> pl.DataFrame:
    """Rates with 95% cluster CIs. The first is the headline: fluent errors per label word."""
    rows = rows.with_columns(one=pl.lit(1), over=pl.col("over").cast(pl.Int64))
    metrics = [
        ("real-word errors / label word", "real_wrong", "ref_words"),
        ("share of wrong words that are real", "real_wrong", "wrong_words"),
        ("extra words / label word", "extra_words", "ref_words"),
        (f"rows with output > {OVER} x label", "over", "one"),
        ("lexicon coverage of label words", "ref_real", "ref_words"),
    ]
    return pl.DataFrame([{"metric": m, **_rate(rows, cluster, n, d)} for m, n, d in metrics])


def compare(a: pl.DataFrame, b: pl.DataFrame, cluster: str) -> dict:
    """Paired difference in real-word errors per label word: negative = a makes fewer."""
    diff, low, high = paired_bootstrap(a, b, cluster, "real_wrong", "ref_words")
    clear = a[cluster].n_unique() > 1 and (low > 0 or high < 0)
    return {"diff": diff, "low": low, "high": high, "clear": clear}


if __name__ == "__main__":
    lexicon = build_lexicon()
    LEXICON_PATH.parent.mkdir(parents=True, exist_ok=True)
    lexicon.write_parquet(LEXICON_PATH)
    print(f"Wrote {lexicon.height} words (count >= {MIN_COUNT}) to {LEXICON_PATH}")
