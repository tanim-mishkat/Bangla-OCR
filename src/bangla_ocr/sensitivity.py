"""Do the conclusions depend on scoring choices? Rescore the same outputs under other policies.

The headline CER stays the strict one. These are robustness checks, applied to label and
output alike:
- lookalikes: characters that print the same count as the same (৷ = ।, ৰ = র). The labels mix
  them, and no engine can tell them apart in an image.
- leaders: also ignore runs of 3+ dots (contents-page leaders). Printed on the page, but the
  REID labels include them on some pages and leave them out on others.
- letters: Bangla letters, signs and digits only. No spaces, punctuation or Latin: how well is
  the script itself read?
"""

import re
from collections.abc import Callable

import polars as pl

from bangla_ocr import score
from bangla_ocr.metrics import edit_distance

LOOKALIKES = str.maketrans({"\u09f7": "\u0964", "\u09f0": "\u09b0"})
LEADERS = re.compile(r"(?:\s*\.){3,}\s*")
NOT_BANGLA = re.compile("[^\u0980-\u09ef\u09f0\u09f1]")


def fold_lookalikes(text: str) -> str:
    return text.translate(LOOKALIKES)


def drop_leaders(text: str) -> str:
    return LEADERS.sub(" ", fold_lookalikes(text)).strip()


def letters_only(text: str) -> str:
    return NOT_BANGLA.sub("", fold_lookalikes(text))


POLICIES: dict[str, Callable[[str], str]] = {
    "strict": lambda text: text,
    "lookalikes": fold_lookalikes,
    "leaders": drop_leaders,
    "letters": letters_only,
}


def rescore(rows: pl.DataFrame, policy: str) -> pl.DataFrame:
    """Score rows (needs text, hyp) with char_edits / chars recomputed under a policy."""
    f = POLICIES[policy]
    pairs = [(f(ref), f(hyp)) for ref, hyp in rows.select("text", "hyp").iter_rows()]
    return rows.with_columns(
        char_edits=pl.Series([edit_distance(r, h) for r, h in pairs], dtype=pl.Int64),
        chars=pl.Series([len(r) for r, _ in pairs], dtype=pl.Int64),
    )


def compare(a: pl.DataFrame, b: pl.DataFrame, cluster: str) -> pl.DataFrame:
    """Paired CER(a) - CER(b) under every policy: does the sign, or `clear`, change?"""
    return pl.concat(
        score.compare(rescore(a, p), rescore(b, p), [], cluster).select(
            pl.lit(p).alias("policy"), pl.all()
        )
        for p in POLICIES
    )
