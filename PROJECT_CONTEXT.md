# Project context

Last updated: 2026-12-29. Read this first. Details: [REPORT.md](REPORT.md) (results),
[PROGRESS.md](PROGRESS.md) (step-by-step log), [README.md](README.md) (setup and commands).

## Goal

A portfolio project for a data and evals engineering job: build a clean Bangla OCR dataset, compare
OCR systems honestly, fine-tune one, and be able to explain every choice.

## State

All seven phases are built and all experiments are finished. What is left is learning: the user has
had an overview lesson, but has not reviewed the code from step 10B onwards or taken the quiz.

| CER | Tesseract | EasyOCR | EasyOCR fine-tuned | Gemini |
|---|---|---|---|---|
| Synthetic, sample (300 images) | 0.056 | 0.029 | 0.007 | 0.016 |
| Historical, sample (282) | 0.303 | 0.220 | 0.218 | 0.160 |
| Synthetic, full test (1,569) | 0.066 | 0.030 | 0.004 | not run |
| Historical, full test (677) | 0.236 | 0.170 | 0.164 | not run |

1. Fine-tuning helped a lot on synthetic lines, where it has a home advantage (same fonts and effects
   as its training data). It made no clear difference on historical print: -0.006 [-0.012, 0.001].
2. Gemini has the lowest CER on historical print. Under the strict score it is clearly better than
   Tesseract, but not clearly better than either EasyOCR version.
3. Gemini's wrong words are often real words (about a third), and it can invent text.

## How it fits together

| Stage | Modules in `src/bangla_ocr/` | Output |
|---|---|---|
| Ingest | `download`, `sources`, `reid`, `corpus`, `synth`, `shaping`, `ingest` | `data/interim/` |
| Clean and split | `normalise`, `clean`, `split`, `checks` | `data/processed/{train,val,test}.parquet` |
| Orchestrate, publish | `defs` (Dagster), `card`, `publish` | private Hugging Face dataset |
| Predict | `predict` + `tesseract`, `easyocr_engine`, `gemini_engine` | `data/predictions/<engine>/<id>/` |
| Score | `metrics`, `score`, `bootstrap`, `breakdown`, `hallucination`, `sensitivity`, `sample` | tables |
| Fine-tune | `finetune` | `data/models/easyocr_ft/` |
| Report | `scripts/final_report.py`, `scripts/compare_engines.py` | `results/` |

Predictions are cached under a hash of the engine settings and the data file, so a changed setting or
new data never reuses old outputs.

Final test runs: `tesseract/fd3806085e5a`, `easyocr/14e8c29fc5dd`, `easyocr_ft/40e4e0e0202f`,
`gemini/daec4ca20050` (582-image sample).

## Decisions and why

| Decision | Why |
|---|---|
| REID2019 historical pages are test-only | It is the only real data, and too small to split |
| Split by a hash of the text | The same line appears in 5 fonts, so a random split would leak |
| Synthetic and historical are never averaged | The larger synthetic part would hide the historical result |
| Intervals resample texts or pages, not images | Images from one page or text are not independent |
| Gemini reads a fixed 582-image sample | Free quota is 500 calls a day; the sample was fixed before any test call |
| `gemini-3.5-flash-lite`, not `gemini-3.8-flash` | 500 free calls a day against 20; changed before any call |
| Look-alike characters are not merged in labels | It barely changes CER and no conclusion |
| Strict CER is the headline; other rules are extra checks | They were added after the scores were seen |
| Fine-tune on this PC's CPU with the image part frozen | No Kaggle credentials here; frozen features are computed once |
| 3 learning rates, 4 epochs, 1 seed, fixed in advance | Chosen on val, so test was used once |
| Known label errors are left in | The dataset version is pinned; fix them in the next version |

## Only on this PC

`data/` is not in Git, except `data/predictions/` (every engine's outputs, with Gemini's raw
responses). It is backed up because Gemini's answers vary between calls and a rerun takes two days
of quota.

| What | Size | If lost |
|---|---|---|
| `data/predictions_repeat/` | 16 KB | Second Gemini run on 30 val images (the noise check). Cannot be reproduced exactly |
| `data/models/easyocr_ft/` | 640 MB | Retrain: a little over 2 hours. The new file may have another hash, which means a new test cache |
| `data/processed/` | 260 MB | Rebuild, or download the pinned Hugging Face revision |
| `data/raw/`, `data/interim/` | 5.7 GB | Rebuild with the README commands. `interim/ft_features/` can be deleted to free space |
| `.env` | | Needs `HF_TOKEN` and `GEMINI_API_KEY` |

`scripts/final_report.py` finds each run by its settings, so on a new PC it needs more than the
predictions: the pinned dataset, the lexicon (`python -m bangla_ocr.hallucination`), Tesseract
5.4.0, and the exact `bengali_ft.pth`.

The dataset is `codemishkat/bangla-ocr-bench` on Hugging Face (private), pinned at revision `94f4021`.

## Open decisions for the user

- Make the dataset public, or publish the fine-tuned model? Both are private or local today.
- Do the improvement round under "Next" in PROGRESS.md, or stop here?

## Known limits

One training seed, one Gemini run, 20 historical pages in the shared sample, some wrong historical
labels, and no full-page test. The full list is in REPORT.md.
