# Instructions for coding agents

Bangla OCR benchmark: a data pipeline, an eval harness for four OCR systems, and a fine-tune.

## Start of a session

1. Read [PROJECT_CONTEXT.md](PROJECT_CONTEXT.md): goal, state, decisions, what is only on this PC.
2. Read "Current phase" and "Next" in [PROGRESS.md](PROGRESS.md). The rest of that file is the
   detailed log: search it, do not read it all.
3. Results and limitations are in [REPORT.md](REPORT.md).

## Rules

- **Git:** never run `git add`, `commit`, `push`, `tag`, or change history unless the user asks for
  that action. One request covers one action. Otherwise suggest a commit message and stop.
- **Ask first** before publishing (Hugging Face or anywhere else), spending money, or using accounts.
- **Secrets:** never print, log or commit `.env`.
- **Test data:** REID2019 is test-only. Never train on it, tune on it or choose settings with it.
  Choose on `val`, then run `test` once.
- **Pinned things stay pinned:** dataset revision (`publish.PINNED`), sample ids (`sample.PINNED`),
  model hashes (`sources.py`). Changing one makes old and new scores incomparable.
- **Strict CER is the headline.** Report a new scoring rule beside it, and say if it was added after
  the scores were seen.
- **Do not delete or rewrite `data/predictions/`.** It is in Git, and Gemini's part cannot be
  reproduced.
- **PC limits:** 8 GB RAM (often under 1 GB free), no GPU. Run one heavy job at a time and make long
  jobs resumable. Flag anything that is not free.

## Code

- Python 3.12 with uv. Before a commit: `uv run ruff format .`, `uv run ruff check .`,
  `uv run pytest` (about 1 minute, 407 tests).
- Simple and modular, few dependencies, short comments that say why.
- Open files with `encoding="utf-8"`. Write invisible characters as `\u200d` escapes.
- Tests use hard-coded expected values and check both sides of an edge.

## Working with the user

- They are a beginner learning for a data and evals engineering job. Use plain language, say why
  each thing matters at work, and flag their mistakes honestly.
- The build is finished. The project is now in **teaching mode**: see "Next" in PROGRESS.md.
