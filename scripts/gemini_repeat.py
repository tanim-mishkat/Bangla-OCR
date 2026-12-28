"""Nondeterminism check: read the val sample twice with identical settings and compare.

The API ignores `temperature` on this model, so two identical requests can differ. That
variation is measurement noise the bootstrap CIs do not show: they resample the data only.
The second run goes to its own folder so it cannot reuse the first run's cache.
Costs 2 x the val sample in API calls (rows already cached cost nothing).

Usage: uv run python scripts/gemini_repeat.py [--allow-errors]
"""

import argparse
import sys

import polars as pl

from bangla_ocr import checks, gemini_engine, predict, sample, score
from bangla_ocr.metrics import edit_distance

REPEAT_DIR = predict.PRED_DIR.with_name("predictions_repeat")

sys.stdout.reconfigure(encoding="utf-8")  # Windows consoles default to cp1252
ap = argparse.ArgumentParser()
ap.add_argument("--allow-errors", action="store_true", help="drop rows that errored in a run")
args = ap.parse_args()
split = checks.split_paths()["val"]
ids = sample.load_pinned("val")
engine = gemini_engine.engine()
try:
    first = predict.run(engine, split, ids=ids)
    second = predict.run(engine, split, out_dir=REPEAT_DIR, ids=ids)
except predict.StopRun as e:
    sys.exit(f"stopped (finished rows are cached; rerun to resume): {e}")

a, b = (score.score(path, split, ids).sort("id") for path in (first, second))
# An errored row (API down, timeout) is not model output: it would look like nondeterminism.
# Refused by default; --allow-errors drops rows that still fail after a rerun from both runs.
bad = sorted({i for df in (a, b) for i in df.filter(pl.col("error").is_not_null())["id"]})
if bad and not args.allow_errors:
    sys.exit(f"{len(bad)} rows errored: rerun this script to retry them, or pass --allow-errors")
if bad:
    print(f"dropped (errored in a run): {bad}")
    a, b = (df.filter(~pl.col("id").is_in(bad)) for df in (a, b))
between = sum(edit_distance(x, y) for x, y in zip(a["hyp"], b["hyp"], strict=True))
same = (a["hyp"] == b["hyp"]).sum()
print(f"\nidentical outputs: {same} / {a.height}")
print(f"edits between the two runs: {between} over {a['chars'].sum()} label chars")
with pl.Config(
    tbl_cols=-1,
    float_precision=4,
    fmt_str_lengths=80,
    tbl_width_chars=200,
    tbl_hide_dataframe_shape=True,
):
    print("CER(run 1) - CER(run 2), paired by text_id:")
    print(score.compare(a, b, [], "text_id"))
    for name, path in [("run 1", first), ("run 2", second)]:
        stats = gemini_engine.api_stats(predict.load(path).filter(pl.col("id").is_in(ids)))
        print(f"{name}: {stats.group_by('model_version', 'finish').len('calls').rows()}")
    differ = a.select("id", "text", "hyp").join(b.select("id", hyp_2="hyp"), on="id")
    print(differ.filter(pl.col("hyp") != pl.col("hyp_2")))
