"""Every number in the write-up, from cached predictions only (no OCR, no API calls).

Writes results/tables.md, results/cer_sample.png and results/cer_full.png.

Usage: uv run python scripts/final_report.py
"""

from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from pathlib import Path

import matplotlib
import polars as pl

from bangla_ocr import breakdown, checks, gemini_engine, hallucination, predict, sample, sensitivity
from bangla_ocr import score as scoring

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUT = Path("results")
WORKERS = 2  # ~200 MB each
LABELS = {
    "tesseract": "Tesseract",
    "easyocr": "EasyOCR",
    "easyocr_ft": "EasyOCR fine-tuned",
    "gemini": "Gemini",
}
FULL = ["tesseract", "easyocr", "easyocr_ft"]  # all 2246 test rows; Gemini: the sample only
SOURCES = {"synth": "Synthetic lines", "reid2019": "Historical print (REID2019)"}
HOME_ADVANTAGE = (
    "**Read the fine-tuned rows with care.** That model was trained on images from the same "
    "renderer, fonts and degradations as the synthetic test lines (the texts differ), so its "
    "synthetic scores show a home advantage no other engine has. REID2019 is its fair test. It "
    "is one training seed, and the CIs do not include seed-to-seed variation."
)
# USD per 1M tokens on the paid tier (2026-12-28); our calls used the free tier
GEMINI_PRICE = {"input_tokens": 0.30, "output_tokens": 2.50}


def table(df: pl.DataFrame) -> str:
    def show(v) -> str:
        if isinstance(v, bool):
            return "yes" if v else "no"
        if isinstance(v, float):
            return f"{v:.3f}"
        return "" if v is None else str(v).replace("|", "\\|")

    lines = [df.columns, ["---"] * df.width, *([show(v) for v in r] for r in df.iter_rows())]
    return "\n".join("| " + " | ".join(line) + " |" for line in lines)


def named(frames: dict[str, pl.DataFrame], column: str) -> pl.DataFrame:
    return pl.concat(df.select(pl.lit(k).alias(column), pl.all()) for k, df in frames.items())


def pair(a: str, b: str) -> str:
    return f"{LABELS[a]} - {LABELS[b]}"


def cer_plot(stats: dict[str, pl.DataFrame], title: str, path: Path) -> None:
    """Dot = CER, bar = 95% CI; one panel per source, because the scales differ."""
    ink, muted, grid, blue = "#191919", "#666666", "#e6e6e6", "#257de0"
    fig, axes = plt.subplots(1, len(stats), figsize=(10, 3.2), dpi=160, sharey=True)
    for ax, (source, df) in zip(axes, stats.items(), strict=True):
        for y, r in enumerate(reversed(df.rows(named=True))):
            ax.plot([r["cer_low"], r["cer_high"]], [y, y], color=blue, lw=2, alpha=0.45)
            ax.plot(r["cer"], y, "o", ms=9, color=blue, mec="white", mew=1.5)
            ax.annotate(f"{r['cer']:.3f}", (r["cer"], y), (0, 9), textcoords="offset points",
                        ha="center", color=ink, fontsize=9)  # fmt: skip
        ax.set_yticks(range(df.height), [LABELS[e] for e in reversed(df["engine"].to_list())])
        ax.set_ylim(-0.5, df.height - 0.3)
        ax.set_xlim(0, df["cer_high"].max() * 1.08)
        n, k = df["n"][0], df["clusters"][0]
        unit = "texts" if source == "synth" else "pages"
        ax.set_title(
            f"{SOURCES[source]}\n{n} images, {k} {unit}", fontsize=10, color=ink, loc="left"
        )
        ax.set_xlabel("Character error rate (lower is better)", color=muted, fontsize=9)
        ax.grid(axis="x", color=grid, lw=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(length=0, colors=muted, labelsize=9)
        for tick in ax.get_yticklabels():
            tick.set_color(ink)
        for side in ax.spines.values():
            side.set_visible(False)
    fig.suptitle(title, x=0.01, ha="left", fontsize=12, color=ink)
    note = (
        "Bars: 95% CI. The fine-tuned model was trained on the synthetic lines' fonts and effects."
    )
    fig.text(0.01, 0.01, note, color=muted, fontsize=8)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def load_rows(engine: str, split: Path, ids: list[str] | None) -> pl.DataFrame:
    """Every per-row count for one engine. Slow (pure-Python alignment), so done once."""
    lexicon = hallucination.load_lexicon()
    path = predict.run_dir(predict.engines()[engine](), split)
    rows = scoring.score(path, split, ids)
    if rows["error"].is_not_null().any():
        raise SystemExit(f"{engine}: some rows errored, rerun predict first")
    rows = hallucination.hallucination_rows(breakdown.breakdown_rows(rows), lexicon)
    for policy in sensitivity.POLICIES:
        counts = sensitivity.rescore(rows, policy).select("char_edits", "chars")
        rows = rows.with_columns(counts.rename(lambda c, p=policy: f"{p}:{c}"))
    seconds = predict.load(path).select("id", "seconds")
    return rows.join(seconds, on="id").with_columns(run=pl.lit(f"{engine}/{path.name}"))


def policy_table(src: dict[str, pl.DataFrame], duels: list, cluster: str) -> pl.DataFrame:
    """sensitivity.compare for every pair, from the counts load_rows already made."""
    out = []
    for a, b in duels:
        for policy in sensitivity.POLICIES:
            counts = {c: pl.col(f"{policy}:{c}") for c in ("char_edits", "chars")}
            views = [src[e].with_columns(**counts) for e in (a, b)]
            row = scoring.compare(*views, [], cluster)
            labels = [pl.lit(pair(a, b)).alias("pair"), pl.lit(policy).alias("policy")]
            out.append(row.select(*labels, pl.all()))
    return pl.concat(out)


def by_engine(src: dict[str, pl.DataFrame], summary, *args) -> str:
    return table(named({e: summary(df, *args) for e, df in src.items()}, "engine"))


def class_errors(rows: pl.DataFrame, cluster: str) -> pl.DataFrame:
    return breakdown.by_class(rows, cluster).select("class", "errors", "rate", "share")


def section(rows: dict[str, pl.DataFrame]) -> tuple[list[str], dict[str, pl.DataFrame]]:
    """Report blocks, and the overall scores per source for the plot."""
    out, stats = [], {}
    duels = [(b, a) for a, b in combinations(rows, 2)]
    for source, (cluster, groupings) in scoring.REPORTS.items():
        src = {e: df.filter(pl.col("source") == source) for e, df in rows.items()}
        overall = named({e: scoring.summarise(d, [], cluster) for e, d in src.items()}, "engine")
        ger = [d["grapheme_edits"].sum() / d["graphemes"].sum() for d in src.values()]
        stats[source] = overall
        out += [f"### {SOURCES[source]}", table(overall.with_columns(ger=pl.Series(ger)))]
        slices = [by for by in groupings if by]
        for by in slices:
            out += [
                f"By {by[0]}:",
                by_engine(src, scoring.summarise, by, cluster),
            ]
        out += [
            "Paired CER differences under each scoring policy (negative = first engine better; "
            "clear = 95% CI excludes 0):",
            table(policy_table(src, duels, cluster)),
        ]
        if {"easyocr", "easyocr_ft"} <= src.keys():
            for by in slices:
                change = scoring.compare(src["easyocr_ft"], src["easyocr"], by, cluster)
                out += [f"Fine-tuned - original, by {by[0]}:", table(change)]
        paired = [
            {"pair": pair(a, b), **hallucination.compare(src[a], src[b], cluster)} for a, b in duels
        ]
        out += [
            "Errors by character class:",
            by_engine(src, class_errors, cluster),
            "Real-word errors and invented text:",
            by_engine(src, hallucination.summarise, cluster),
            "Paired differences in real-word errors per label word (negative = fewer):",
            table(pl.DataFrame(paired)),
        ]
    timing = pl.concat(
        df.group_by("source")
        .agg(median_s=pl.col("seconds").median(), p95_s=pl.col("seconds").quantile(0.95))
        .sort("source")
        .select(pl.lit(e).alias("engine"), pl.all())
        for e, df in rows.items()
    )
    runs = ", ".join(f"`{df['run'][0]}`" for df in rows.values())
    note = (
        "Runs were timed on different days on one laptop under different load. The two EasyOCR "
        "models have the same architecture, so a gap between them is not a model speed difference."
    )
    return [*out, "### Seconds per image", note, table(timing), f"Runs: {runs}"], stats


def gemini_use(split: Path, ids: list[str]) -> str:
    path = predict.run_dir(predict.engines()["gemini"](), split)
    calls = gemini_engine.api_stats(predict.load(path).filter(pl.col("id").is_in(ids)))
    tokens = {k: calls[k].sum() for k in GEMINI_PRICE}
    usd = sum(tokens[k] * price / 1e6 for k, price in GEMINI_PRICE.items())
    return (
        f"{calls.height} calls, {tokens['input_tokens']:,} input and "
        f"{tokens['output_tokens']:,} output tokens. Paid-tier price: ${usd:.2f} "
        f"(${1000 * usd / calls.height:.2f} per 1,000 images); the free tier was used. "
        f"Median API latency {calls['latency_s'].median():.1f} s; the seconds above also include "
        "the wait that keeps the run under the rate limit."
    )


def main() -> None:
    OUT.mkdir(exist_ok=True)
    split = checks.split_paths()["test"]
    ids = sample.load_pinned("test")
    with ProcessPoolExecutor(WORKERS) as pool:
        jobs = {e: pool.submit(load_rows, e, split, None) for e in FULL}
        gemini = pool.submit(load_rows, "gemini", split, ids)
        full_rows = {e: job.result() for e, job in jobs.items()}
    sample_rows = {e: df.filter(pl.col("id").is_in(ids)) for e, df in full_rows.items()}
    sample_rows["gemini"] = gemini.result()
    sampled, sample_stats = section(sample_rows)
    full, full_stats = section(full_rows)
    text = "\n\n".join(
        [
            "# Result tables",
            "Generated by `scripts/final_report.py`; do not edit. CIs are 95% cluster bootstrap "
            "(synthetic: by text, REID: by page). The policies other than `strict` were added "
            "after the first scores were seen.",
            HOME_ADVANTAGE,
            f"## All four engines, fixed sample ({len(ids)} images)",
            *sampled,
            "### Gemini API use",
            gemini_use(split, ids),
            "## Local engines, full test split (2246 images)",
            *full,
        ]
    )
    (OUT / "tables.md").write_text(text + "\n", encoding="utf-8")
    cer_plot(sample_stats, "All engines on the same 582 images", OUT / "cer_sample.png")
    cer_plot(full_stats, "Local engines on the full test split", OUT / "cer_full.png")
    print(f"wrote {OUT}/tables.md, cer_sample.png, cer_full.png")


if __name__ == "__main__":
    main()
