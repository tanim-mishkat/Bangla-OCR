"""Run an OCR engine over a split and cache predictions: one row per (engine, id), resumable.

Layout: PRED_DIR/<engine>/<config_id>/{config.json, part-00000.parquet, ...}
config_id hashes the engine config + the input file's sha256, so a new setting or new data
never reuses old rows.
"""

import argparse
import hashlib
import json
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import polars as pl

from bangla_ocr import checks
from bangla_ocr.download import sha256_file

PRED_DIR = Path("data/predictions")
BATCH = 50
# meta: JSON an engine may attach to a prediction (e.g. an API's raw response); null otherwise
SCHEMA = pl.Schema(
    {
        "id": pl.String,
        "pred": pl.String,
        "seconds": pl.Float64,
        "error": pl.String,
        "meta": pl.String,
    }
)


class StopRun(Exception):
    """Raised by an engine when no further row can succeed (bad key, daily quota spent)."""


@dataclass(frozen=True)
class Engine:
    name: str
    config: dict  # engine version, model hash, settings: anything that changes the output
    # row {"id", "source", "image"} -> raw text, or (raw text, JSON-serialisable meta)
    read: Callable[[dict], str | tuple[str, dict]]


def config_id(config: dict) -> str:
    return hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:12]


def run_config(engine: Engine, split_path: Path) -> dict:
    return {"engine": engine.name, **engine.config, "data_sha256": sha256_file(split_path)}


def run_dir(engine: Engine, split_path: Path, out_dir: Path = PRED_DIR) -> Path:
    return out_dir / engine.name / config_id(run_config(engine, split_path))


def load(path: Path) -> pl.DataFrame:
    """Latest row per id across parts (a retried error is superseded by its retry)."""
    parts = [pl.read_parquet(p) for p in sorted(path.glob("part-*.parquet"))]
    # diagonal: parts written before `meta` existed lack the column -> null
    return pl.concat([SCHEMA.to_frame(), *parts], how="diagonal").unique(
        "id", keep="last", maintain_order=True
    )


def _predict(engine: Engine, row: dict) -> dict:
    start = time.perf_counter()
    pred = meta = error = None
    try:
        out = engine.read(row)
        pred, meta = out if isinstance(out, tuple) else (out, None)
    except StopRun:
        raise
    except Exception as e:  # one bad image must not stop the run; scored as CER 1
        error = f"{type(e).__name__}: {e}"
    return {
        "id": row["id"],
        "pred": pred,
        "seconds": time.perf_counter() - start,
        "error": error,
        "meta": None if meta is None else json.dumps(meta, ensure_ascii=False),
    }


def _write_part(path: Path, rows: list[dict]) -> None:
    n = len(list(path.glob("part-*.parquet")))
    tmp = path / f"part-{n:05d}.parquet.tmp"
    pl.DataFrame(rows, schema=SCHEMA).write_parquet(tmp)
    tmp.replace(path / f"part-{n:05d}.parquet")  # atomic: a crash never leaves half a part


def run(
    engine: Engine,
    split_path: Path,
    out_dir: Path = PRED_DIR,
    limit: int | None = None,
    batch: int = BATCH,
    ids: list[str] | None = None,
) -> Path:
    """Predict the rows of `split_path` not yet done without error.

    ids: only these rows (a fixed sample). Not part of the cache key: a row's prediction does
    not depend on which other rows were run, so sample and full runs share one cache.
    limit: only the first `limit` of the selected ids, sorted.
    """
    config = run_config(engine, split_path)
    path = out_dir / engine.name / config_id(config)
    path.mkdir(parents=True, exist_ok=True)
    (path / "config.json").write_text(
        json.dumps(config, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    selected = pl.scan_parquet(split_path).select("id").sort("id").collect()["id"]
    if ids is not None:
        unknown = set(ids) - set(selected)
        if unknown:
            raise ValueError(f"{len(unknown)} ids are not in {split_path}, e.g. {min(unknown)}")
        selected = selected.filter(selected.is_in(ids))
    if limit is not None:
        selected = selected.head(limit)
    cached = load(path)
    done = cached.filter(pl.col("error").is_null())["id"]
    todo = selected.filter(~selected.is_in(done.implode()))
    # Never-tried rows first, rows that errored before last: a few rows that fail every time
    # must not sit at the front of each resume and stop the engine before it reaches new rows.
    failed = todo.is_in(cached.filter(pl.col("error").is_not_null())["id"].implode())
    todo = pl.concat([todo.filter(~failed), todo.filter(failed)])
    print(f"{engine.name} [{path.name}]: {len(selected) - len(todo)} cached, {len(todo)} to run")

    for start in range(0, len(todo), batch):
        chunk = todo.slice(start, batch)
        rows = (
            pl.scan_parquet(split_path)
            .filter(pl.col("id").is_in(chunk.implode()))
            .select("id", "source", "image")
            .collect()
        )
        rows = chunk.to_frame().join(rows, on="id", maintain_order="left")  # run in todo order
        results = []
        try:
            for r in rows.iter_rows(named=True):
                results.append(_predict(engine, r))
        finally:  # StopRun or Ctrl-C mid-batch: keep the rows already paid for
            if results:
                _write_part(path, results)
        errors = sum(r["error"] is not None for r in results)
        print(f"  {start + len(chunk)}/{len(todo)}  errors in batch: {errors}")
    return path


def engines() -> dict[str, Callable[[], Engine]]:
    # lazily: each engine has heavy deps
    from bangla_ocr import easyocr_engine, gemini_engine, tesseract

    return {
        "tesseract": tesseract.engine,
        "easyocr": easyocr_engine.engine,
        "easyocr_ft": easyocr_engine.finetuned_engine,
        "gemini": gemini_engine.engine,
    }


def main() -> None:
    from bangla_ocr import sample  # here, not at the top: sample -> score -> predict

    ap = argparse.ArgumentParser()
    ap.add_argument("engine", choices=sorted(engines()))
    ap.add_argument("--split", default="test", choices=sorted(checks.split_paths()))
    ap.add_argument("--sample", type=Path, help="only the ids in this file (bangla_ocr.sample)")
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()
    try:
        out = run(
            engines()[args.engine](),
            checks.split_paths()[args.split],
            limit=args.limit,
            ids=sample.load(args.sample) if args.sample else None,
        )
    except StopRun as e:
        sys.exit(f"stopped (finished rows are cached; rerun to resume): {e}")
    print(out)


if __name__ == "__main__":
    # `python -m` runs this file as __main__: a second copy of the module, whose StopRun is
    # not the class engines import and raise. So run the importable copy's main().
    from bangla_ocr.predict import main as importable_main

    importable_main()
