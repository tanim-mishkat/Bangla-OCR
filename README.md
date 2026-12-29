# Bangla OCR Benchmark

A reproducible benchmark for Bangla (Bengali) OCR: a data pipeline that builds a clean
text-image dataset, and an eval harness that scores OCR systems with CER/WER, bootstrap
confidence intervals, and per-category error breakdowns.

## Results

| Character error rate, same 582 images | Synthetic lines | Historical print |
|---|---|---|
| Tesseract | 0.056 | 0.303 |
| EasyOCR | 0.029 | 0.220 |
| EasyOCR fine-tuned (this repo) | 0.007 * | 0.218 |
| Gemini (`gemini-3.5-flash-lite`) | 0.016 | 0.160 |

\* Trained on the same fonts and image effects as these test lines, so it has a home advantage.

Fine-tuning on synthetic text cut errors on synthetic lines by 87% on the full test set, but gave no
clear improvement on historical print. Gemini has the lowest error rate on historical print, but it
sometimes invents text. Confidence intervals, error analysis and limitations: **[REPORT.md](REPORT.md)**.

> Status: all experiments done. Design decisions: [PROJECT_CONTEXT.md](PROJECT_CONTEXT.md). Build log:
> [PROGRESS.md](PROGRESS.md).

## Roadmap

1. **Setup** - repo, uv env, tests
2. **Ingest** - public Bangla OCR data + synthetic renders (fonts, noise, blur, rotation) to Parquet
3. **Clean & validate** - Unicode normalisation, dedupe, schema checks, leak-free split
4. **Orchestrate & publish** - Dagster pipeline, dataset on Hugging Face
5. **Eval harness** - Tesseract, EasyOCR, vision LLMs; CER/WER with bootstrap CIs
6. **Fine-tune** - EasyOCR's recogniser on the synthetic train split (laptop CPU), before/after results
7. **Write-up** - results, error analysis, limitations

## Setup

Requires [uv](https://docs.astral.sh/uv/).

```powershell
uv sync              # create .venv and install exact locked versions
uv run pytest        # run tests
uv run ruff check .  # lint
uv run ruff format . # format
```

Copy `.env.example` to `.env` and fill in API keys (never commit `.env`).

**Tesseract (Phase 5):** install the engine (`winget install UB-Mannheim.TesseractOCR`, tested
with 5.4.0). The Bengali model is not taken from the install: `tessdata_best/ben.traineddata` is
downloaded at a pinned commit + sha256 into `data/raw/tessdata/` on first use. If `tesseract` is
not on PATH or in the default install folder, set `TESSERACT_CMD`.

**Gemini (Phase 5):** needs a free [Google AI Studio](https://aistudio.google.com/) API key in
`.env` as `GEMINI_API_KEY`. Free-tier limits for the default model (`gemini-3.5-flash-lite`):
15 requests/minute, 500/day. On the free tier Google may use submitted content to improve its
products; the benchmark data is public (CC BY-SA / public domain).

## Build the data

The whole pipeline is a Dagster asset graph (`src/bangla_ocr/defs.py`). From the repo root:

```powershell
uv run dagster dev -m bangla_ocr.defs   # UI at http://localhost:3000 -> Materialize all
```

Or run the steps by hand. Each step reads the previous step's output and skips work already done.

```powershell
.\scripts\get_fribidi.ps1                 # Windows only: FriBiDi DLL for Bangla text shaping
uv run python -m bangla_ocr.download      # sources -> data/raw/ (sha256-checked)
uv run python -m bangla_ocr.reid          # REID2019 pages -> region crops (1264)
uv run python -m bangla_ocr.corpus        # Wikipedia -> 3000 text lines
uv run python -m bangla_ocr.synth         # lines x 5 fonts -> degraded images (~15k, ~220 MB)
uv run python -m bangla_ocr.ingest        # combine + validate -> data/interim/ingested.parquet
uv run python -m bangla_ocr.clean         # normalise labels, drop empties/duplicates (+ drop report)
uv run python -m bangla_ocr.split         # data/processed/{train,val,test}.parquet (REID = test only)
uv run pytest tests/test_data.py          # data contract on the real output
uv run python scripts/data_summary.py     # summary tables
```

## Run the evals

Predictions are cached per engine config + data hash: reruns only do missing rows.

```powershell
uv run python -m bangla_ocr.predict tesseract          # all 2246 test rows (~5 min)
uv run python -m bangla_ocr.predict easyocr            # CPU (~26 min)
uv run python -m bangla_ocr.score data/predictions/easyocr/<id> --vs data/predictions/tesseract/<id>
uv run python -m bangla_ocr.breakdown data/predictions/tesseract/<id>   # errors by character class

# Rate-limited engine: same fixed-seed cluster sample for every engine
uv run python -m bangla_ocr.sample                     # data/samples/{test,val}.json (pinned ids)
uv run python -m bangla_ocr.hallucination              # word lexicon from the Wikipedia shard
uv run python -m bangla_ocr.predict gemini --split val --sample data/samples/val.json --limit 5
uv run python scripts/gemini_repeat.py                 # same val rows twice: nondeterminism
uv run python -m bangla_ocr.predict gemini --sample data/samples/test.json   # 582 calls, resumable
uv run python scripts/compare_engines.py               # all engines on the sample, paired
```

```powershell
# Fine-tune EasyOCR (CPU, resumable; learning rate and epoch are chosen on val only)
uv run python -m bangla_ocr.finetune features          # frozen image features (~1 h)
uv run python -m bangla_ocr.finetune train --lr 3e-4   # ~30 min; repeat with 1e-3 and 1e-4
uv run python -m bangla_ocr.finetune export            # best run on val
uv run python -m bangla_ocr.predict easyocr_ft         # all 2246 test rows

uv run python scripts/final_report.py                  # results/: every table and chart (~2 min)
```

A run that hits the daily quota stops and keeps its finished rows: rerun it the next day.
The comparison scripts refuse a partial run, a run with errored rows (`--allow-errors` scores
those as empty output and lists them) and a sample file that is not the pinned one.

## Layout

```
src/bangla_ocr/   package code
tests/            pytest tests
scripts/          one-off summaries and comparisons
data/             raw / interim / processed / models (gitignored); predictions/ is in Git
results/          generated tables and charts
```

## Data & licences

Every download is pinned to a fixed revision and sha256 (see `src/bangla_ocr/sources.py`).
Each row in the dataset carries its own `licence` column.

| Source | Used for | Licence |
|---|---|---|
| [REID2019](https://doi.org/10.23636/1168), British Library | real historical print (test only) | Public Domain Mark 1.0 |
| [Bangla Wikipedia](https://huggingface.co/datasets/wikimedia/wikipedia) (2023-11-01 dump) | text for synthetic images | CC BY-SA 3.0 |
| Noto Sans/Serif Bengali, Hind Siliguri, Tiro Bangla, Galada ([Google Fonts](https://github.com/google/fonts)) | rendering synthetic images | OFL-1.1 |
| [FriBiDi](https://github.com/fribidi/fribidi) | text shaping on Windows (downloaded, not redistributed) | LGPL-2.1 |

**ShareAlike:** synthetic images reproduce Wikipedia text, so the synthetic subset, and
any published dataset that includes it, is released under **CC BY-SA 3.0** with
attribution to Wikipedia contributors. The REID2019 subset stays public domain.
Fonts are only used to render; they are not redistributed.

Citation for REID2019:
> Ground truth transcriptions for training OCR of historical Bengali printed texts.
> British Library; 2020. Version 2. https://doi.org/10.23636/1168
