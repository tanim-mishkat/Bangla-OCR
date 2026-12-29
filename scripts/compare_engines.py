"""Compare engines on the same fixed sample: CER/WER, paired differences, hallucination, API use.

Every engine is scored on exactly the sampled ids, so differences are paired row by row.

Usage: uv run python scripts/compare_engines.py [--engines tesseract easyocr gemini]
                                                [--split test] [--examples 8] [--allow-errors]
"""

import argparse
import sys
from itertools import combinations

import polars as pl

from bangla_ocr import checks, gemini_engine, hallucination, predict, sample, score, sensitivity

sys.stdout.reconfigure(encoding="utf-8")  # Windows consoles default to cp1252
ap = argparse.ArgumentParser()
ap.add_argument("--engines", nargs="+", default=["tesseract", "easyocr", "gemini"])
ap.add_argument("--split", default="test", choices=sorted(sample.QUOTAS))
ap.add_argument("--examples", type=int, default=8, help="worst over-generated rows to print")
ap.add_argument("--allow-errors", action="store_true", help="score errored rows as empty output")
args = ap.parse_args()

split = checks.split_paths()[args.split]
ids = sample.load_pinned(args.split)
lexicon = hallucination.load_lexicon()
dirs = {name: predict.run_dir(predict.engines()[name](), split) for name in args.engines}
missing = [name for name, path in dirs.items() if not (path / "config.json").exists()]
if missing:
    sys.exit(
        f"no {args.split} run for {missing}: run `python -m bangla_ocr.predict` for them first"
    )
rows = {
    name: hallucination.hallucination_rows(score.score(path, split, ids), lexicon)
    for name, path in dirs.items()
}
# An errored row (API down, timeout) is not model output: scoring it as "" blames the engine.
# Refused by default; --allow-errors is for rows that still fail after a rerun (they are listed).
for name, df in rows.items():
    errored = df.filter(pl.col("error").is_not_null())
    if errored.height and not args.allow_errors:
        sys.exit(f"{name}: {errored.height} rows errored: rerun predict, or pass --allow-errors")
    for pid, error in errored.select("id", "error").iter_rows():
        print(f"  {name} error scored as empty output: {pid}: {error}")
print(f"{args.split} sample: {len(ids)} rows, sha256 {sample.ids_sha256(ids)[:12]}")
for name, path in dirs.items():
    print(f"  {name}: {path}")


def tagged(frames: dict[str, pl.DataFrame], label: str = "engine") -> pl.DataFrame:
    return pl.concat(df.select(pl.lit(k).alias(label), pl.all()) for k, df in frames.items())


with pl.Config(
    tbl_rows=-1,
    tbl_cols=-1,
    tbl_width_chars=200,
    float_precision=3,
    fmt_str_lengths=120,
    tbl_hide_dataframe_shape=True,
):
    for source, (cluster, groupings) in score.REPORTS.items():
        src = {name: df.filter(pl.col("source") == source) for name, df in rows.items()}
        if next(iter(src.values())).is_empty():  # e.g. val has no REID
            continue
        for by in groupings:
            title = f"{source} by {', '.join(by) or 'all'} (CI clusters: {cluster})"
            print(f"\n=== {title}")
            print(tagged({n: score.summarise(df, by, cluster) for n, df in src.items()}))
            pairs = {
                f"{a} - {b}": score.compare(src[a], src[b], by, cluster)
                for a, b in combinations(reversed(args.engines), 2)
            }
            if pairs:
                print("paired CER difference (negative = first engine better)")
                print(tagged(pairs, "pair"))

        print(f"\n=== {source} | hallucination check (CI clusters: {cluster})")
        print(tagged({n: hallucination.summarise(df, cluster) for n, df in src.items()}))
        duels = list(combinations(reversed(args.engines), 2))
        if duels:
            print(
                "paired difference in real-word errors / label word (negative = first engine fewer)"
            )
            print(
                pl.DataFrame(
                    {"pair": f"{a} - {b}", **hallucination.compare(src[a], src[b], cluster)}
                    for a, b in duels
                )
            )
            print(f"\n=== {source} | other scoring policies (paired, negative = first better)")
            print(
                tagged(
                    {f"{a} - {b}": sensitivity.compare(src[a], src[b], cluster) for a, b in duels},
                    "pair",
                )
            )

    if "gemini" in rows:
        stats = gemini_engine.api_stats(
            predict.load(dirs["gemini"]).filter(pl.col("id").is_in(ids))
        )
        print(f"\n=== gemini | API use on the sample ({stats.height} answered calls)")
        print(stats.group_by("model_version", "finish").len("calls").sort("calls", descending=True))
        tokens = stats.select(pl.col("input_tokens", "output_tokens", "thinking_tokens").sum())
        print(tokens)
        print(
            stats.select(
                pl.col("latency_s").median().alias("latency_median_s"),
                pl.col("latency_s").quantile(0.95).alias("latency_p95_s"),
                pl.col("latency_s").max().alias("latency_max_s"),
                (pl.col("attempts") > 1).sum().alias("calls_retried"),
            )
        )

    for name, df in rows.items():
        worst = df.filter(pl.col("extra_words") > 0).sort("extra_words", descending=True)
        print(f"\n=== {name} | rows with the most extra words ({worst.height} rows have any)")
        print(worst.head(args.examples).select("id", "extra_words", "real_wrong", "text", "hyp"))
