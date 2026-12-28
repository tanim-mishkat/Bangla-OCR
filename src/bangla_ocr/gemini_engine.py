"""Gemini over its REST API: pinned model id + prompt, API-default settings, raw response kept.

A 200 response is the model's answer, whatever it says: a refusal (SAFETY, RECITATION, blocked
prompt) is scored as empty output and never retried. Only rate limits, server errors and
network failures are retried: they say nothing about the model's OCR.
"""

import base64
import http.client
import json
import os
import re
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from functools import cache
from pathlib import Path

import polars as pl

from bangla_ocr.predict import Engine, StopRun

MODEL = "gemini-3.5-flash-lite"  # stable id; the exact build is each response's modelVersion
API = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
# One prompt for synth and REID, fixed before any test call (REID is test-only: no tuning).
PROMPT = (
    "This image shows printed Bangla (Bengali) text. Transcribe it exactly as printed, "
    "character for character, in reading order. Keep the original spelling, digits and "
    "punctuation. Do not correct, translate, explain or add anything. Output only the "
    "transcription as plain text. If there is no readable text, output nothing."
)
# Free-tier requests/minute per project, read in AI Studio on 2026-12-28. Requests/day: 500 and
# 20, reset at midnight Pacific; the API reports when they are spent (daily_quota_spent).
RPM = {"gemini-3.5-flash-lite": 15, "gemini-3.8-flash": 5}
PACE = 1.2  # calls start 60 / rpm * PACE seconds apart: under the limit with some slack
RETRY = {408, 429, 500, 502, 503, 504}
FATAL = {401, 403, 404}  # no access / unknown model: no row can succeed
MAX_ATTEMPTS = 5
MAX_FAILED_ROWS = 5  # in a row: the cause is not the images (offline, API down, region blocked)
BACKOFF, MAX_WAIT = 5.0, 120.0  # seconds: 5, 10, 20, 40; a longer wait asked by the API = stop
TIMEOUT = 120.0

Send = Callable[[str, str, dict], tuple[int, dict]]


def dotenv(path: Path) -> dict[str, str]:
    """KEY=VALUE lines of a .env file ({} if it does not exist)."""
    if not path.exists():
        return {}
    try:
        text = path.read_text(encoding="utf-8-sig")  # -sig: Windows editors add a BOM
    except UnicodeDecodeError:  # e.g. UTF-16 from PowerShell 5.1 `>`
        raise StopRun(f"{path} is not UTF-8: save it as UTF-8") from None
    lines = (ln.strip() for ln in text.splitlines())
    pairs = (ln.split("=", 1) for ln in lines if "=" in ln and not ln.startswith("#"))
    return {k.strip(): v.strip().strip("\"'") for k, v in pairs}


@cache
def api_key(env_file: Path = Path(".env")) -> str:
    """GEMINI_API_KEY from the environment, else from .env. Never printed or stored."""
    key = os.environ.get("GEMINI_API_KEY") or dotenv(env_file).get("GEMINI_API_KEY") or ""
    key = key.strip()
    if not key:
        raise StopRun("GEMINI_API_KEY is not set: put it in .env (see .env.example)")
    if not re.fullmatch(r"[!-~]+", key):  # an invalid header value would be echoed in an error
        raise StopRun("GEMINI_API_KEY has spaces or non-ASCII characters: paste it again")
    return key


def payload(png: bytes) -> dict:
    """Request body: the image, then the prompt. No generationConfig = API defaults."""
    image = {"mimeType": "image/png", "data": base64.b64encode(png).decode("ascii")}
    return {"contents": [{"parts": [{"inlineData": image}, {"text": PROMPT}]}]}


def post(url: str, key: str, body: dict) -> tuple[int, dict]:
    """One HTTP call -> (status, JSON body). The key goes in a header, never in the URL."""
    request = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json", "x-goog-api-key": key},
    )
    try:
        with urllib.request.urlopen(request, timeout=TIMEOUT) as response:
            status, raw = response.status, response.read()
    except urllib.error.HTTPError as e:
        status, raw = e.code, e.read()
    try:
        parsed = json.loads(raw)
    except ValueError:
        parsed = None
    if isinstance(parsed, dict):
        return status, parsed
    text = raw[:300].decode("utf-8", "replace")
    if status == 200:
        raise ConnectionError(f"unreadable response body: {text}")
    return status, {"error": {"message": text}}


def text_of(response: dict) -> str:
    """Answer text of the first candidate; "" if blocked or empty. Thought parts excluded."""
    candidates = response.get("candidates") or [{}]
    parts = candidates[0].get("content", {}).get("parts", [])
    return "".join(p.get("text", "") for p in parts if not p.get("thought"))


def _error(body: dict) -> dict:
    error = body.get("error")
    return error if isinstance(error, dict) else {"message": str(error or "")}


def _details(body: dict, kind: str) -> list[dict]:
    details = _error(body).get("details") or []
    return [d for d in details if isinstance(d, dict) and str(d.get("@type")).endswith(kind)]


def retry_delay(body: dict) -> float | None:
    """Seconds the API asks us to wait (google.rpc.RetryInfo, e.g. "37s"), if it says."""
    for d in _details(body, "RetryInfo"):
        try:
            return float(str(d.get("retryDelay")).rstrip("s"))
        except ValueError:
            return None
    return None


def daily_quota_spent(body: dict) -> bool:
    """True if a 429 names a per-day quota (google.rpc.QuotaFailure): waiting will not help."""
    violations = (v for d in _details(body, "QuotaFailure") for v in d.get("violations", []))
    return any("PerDay" in str(v.get("quotaId")) for v in violations)


def key_rejected(body: dict) -> bool:
    """True if the API refused the key itself (it answers 400 API_KEY_INVALID, not 401)."""
    return any(str(d.get("reason")).startswith("API_KEY") for d in _details(body, "ErrorInfo"))


def generate(
    png: bytes,
    model: str,
    key: str,
    send: Send = post,
    sleep: Callable = time.sleep,
    pace: Callable = lambda: None,
) -> tuple[str, dict]:
    """(text, meta) for one image; meta keeps the raw response, API latency and attempt count.

    Retries RETRY statuses and network failures up to MAX_ATTEMPTS; `pace` runs before every
    attempt. Raises StopRun when no row can succeed, RuntimeError when only this row failed
    (it is retried on the next run).
    """
    url, body = API.format(model=model), payload(png)
    for attempt in range(1, MAX_ATTEMPTS + 1):
        pace()
        start = time.perf_counter()
        try:
            status, response = send(url, key, body)
        except (OSError, http.client.HTTPException) as e:  # timeout, reset, DNS, ...
            status, response = None, {"error": {"message": f"{type(e).__name__}: {e}"}}
        latency = time.perf_counter() - start
        if status == 200:
            return text_of(response), {
                "response": response,
                "latency_s": latency,
                "attempts": attempt,
            }
        # the error text is printed and cached: it must never carry the key
        message = str(_error(response).get("message", "")).replace(key, "***")[:300]
        problem = f"HTTP {status}: {message}" if status else message
        if status in FATAL or key_rejected(response):
            raise StopRun(problem)
        if status == 429 and daily_quota_spent(response):
            raise StopRun(problem)
        if status is not None and status not in RETRY:
            raise RuntimeError(problem)  # e.g. 400 for one bad image
        if attempt < MAX_ATTEMPTS:
            wait = retry_delay(response) or BACKOFF * 2 ** (attempt - 1)
            if wait > MAX_WAIT:
                raise StopRun(f"{problem} (asked to wait {wait:.0f} s)")
            sleep(wait)
    if status == 429:
        raise StopRun(f"{problem} (after {MAX_ATTEMPTS} attempts: daily quota probably spent)")
    raise RuntimeError(f"{problem} (after {MAX_ATTEMPTS} attempts)")


class Pacer:
    """Makes calls start at least `interval` seconds apart."""

    def __init__(self, interval: float, clock: Callable = time.monotonic, sleep=time.sleep):
        self.interval, self.clock, self.sleep = interval, clock, sleep
        self.last = float("-inf")

    def wait(self) -> None:
        remaining = self.last + self.interval - self.clock()
        if remaining > 0:
            self.sleep(remaining)
        self.last = self.clock()


def engine(model: str = MODEL) -> Engine:
    pacer = Pacer(60 / RPM[model] * PACE)
    failed = 0  # rows in a row

    def read(row: dict) -> tuple[str, dict]:
        nonlocal failed
        key = api_key()  # before pacing: a missing key stops the run at once
        try:
            out = generate(row["image"], model, key, pace=pacer.wait)
        except StopRun:
            raise
        except Exception as e:
            failed += 1
            if failed >= MAX_FAILED_ROWS:
                raise StopRun(f"{failed} rows in a row failed, last: {e}") from e
            raise
        failed = 0
        return out

    return Engine(
        name="gemini",
        config={
            "model": model,
            "api": "v1beta generateContent (REST)",
            "prompt": PROMPT,  # same for synth and REID
            "request": "inline PNG as stored, then the prompt; no generationConfig (defaults)",
        },
        read=read,
    )


def api_stats(preds: pl.DataFrame) -> pl.DataFrame:
    """One row per answered call, from the cached raw responses: what the API did and used."""
    rows = []
    for pid, meta in preds.filter(pl.col("meta").is_not_null()).select("id", "meta").iter_rows():
        m = json.loads(meta)
        response, usage = m["response"], m["response"].get("usageMetadata", {})
        candidates = response.get("candidates") or [{}]
        block = response.get("promptFeedback", {}).get("blockReason")
        rows.append(
            {
                "id": pid,
                "model_version": response.get("modelVersion"),
                "finish": f"BLOCKED_{block}" if block else candidates[0].get("finishReason"),
                "latency_s": m["latency_s"],
                "attempts": m["attempts"],
                "input_tokens": usage.get("promptTokenCount", 0),
                "output_tokens": usage.get("candidatesTokenCount", 0),
                "thinking_tokens": usage.get("thoughtsTokenCount", 0),
            }
        )
    schema = {
        "id": pl.String,
        "model_version": pl.String,
        "finish": pl.String,
        "latency_s": pl.Float64,
        "attempts": pl.Int64,
        "input_tokens": pl.Int64,
        "output_tokens": pl.Int64,
        "thinking_tokens": pl.Int64,
    }
    return pl.DataFrame(rows, schema=schema)
