import base64
import io
import json

import polars as pl
import pytest

from bangla_ocr import gemini_engine as g
from bangla_ocr import predict
from bangla_ocr.predict import StopRun

OK = {
    "candidates": [{"content": {"parts": [{"text": "আমি ভাত খাই"}]}, "finishReason": "STOP"}],
    "usageMetadata": {"promptTokenCount": 300, "candidatesTokenCount": 9, "thoughtsTokenCount": 40},
    "modelVersion": "gemini-3.5-flash-lite-001",
}


def err(message: str = "boom", details: list | None = None) -> dict:
    return {"error": {"message": message, "details": details or []}}


RETRY_37 = {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "37s"}
PER_DAY = {
    "@type": "type.googleapis.com/google.rpc.QuotaFailure",
    "violations": [{"quotaId": "GenerateRequestsPerDayPerProjectPerModel-FreeTier"}],
}
PER_MINUTE = {
    "@type": "type.googleapis.com/google.rpc.QuotaFailure",
    "violations": [{"quotaId": "GenerateRequestsPerMinutePerProjectPerModel-FreeTier"}],
}


class Api:
    """Fake transport: replays (status, body) pairs or raises exceptions; records calls + sleeps."""

    def __init__(self, *replies):
        self.replies, self.calls, self.sleeps = list(replies), [], []

    def send(self, url, key, body):
        self.calls.append((url, key, body))
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply

    def generate(self, **kwargs):
        return g.generate(b"png", "m", "KEY", send=self.send, sleep=self.sleeps.append, **kwargs)


# --- request ---


def test_payload_is_image_then_prompt_with_default_settings():
    body = g.payload(b"\x89PNG bytes")
    image, text = body["contents"][0]["parts"]
    assert base64.b64decode(image["inlineData"]["data"]) == b"\x89PNG bytes"
    assert image["inlineData"]["mimeType"] == "image/png"
    assert text == {"text": g.PROMPT}
    assert set(body) == {"contents"}  # no generationConfig: API defaults


def test_post_sends_key_in_header_never_in_url(monkeypatch):
    seen = {}

    class Response:
        status = 200

        def read(self):
            return json.dumps(OK).encode()

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    def urlopen(request, timeout):
        seen["url"], seen["headers"] = request.full_url, dict(request.header_items())
        return Response()

    monkeypatch.setattr(g.urllib.request, "urlopen", urlopen)
    assert g.post(g.API.format(model="m"), "SECRET", {"a": 1}) == (200, OK)
    assert "SECRET" not in seen["url"]
    assert seen["headers"]["X-goog-api-key"] == "SECRET"


# --- response ---


@pytest.mark.parametrize(
    ("response", "expected"),
    [
        (OK, "আমি ভাত খাই"),
        ({"candidates": [{"content": {"parts": [{"text": "ক"}, {"text": "খ"}]}}]}, "কখ"),
        (  # thought parts are not the answer
            {
                "candidates": [
                    {"content": {"parts": [{"text": "hm", "thought": True}, {"text": "ক"}]}}
                ]
            },
            "ক",
        ),
        ({"candidates": [{"finishReason": "RECITATION"}]}, ""),  # refused: no content
        ({"candidates": [{"content": {}, "finishReason": "SAFETY"}]}, ""),
        ({"promptFeedback": {"blockReason": "SAFETY"}}, ""),  # prompt blocked: no candidates
        ({}, ""),
    ],
)
def test_text_of(response, expected):
    assert g.text_of(response) == expected


# --- generate: what is retried, what is an answer, what stops the run ---


def test_success_keeps_raw_response_and_attempts():
    api = Api((200, OK))
    text, meta = api.generate()
    assert text == "আমি ভাত খাই"
    assert meta["response"] == OK and meta["attempts"] == 1 and meta["latency_s"] >= 0
    assert api.sleeps == []
    url, key, body = api.calls[0]
    assert url.endswith("/models/m:generateContent") and key == "KEY" and body == g.payload(b"png")


@pytest.mark.parametrize("finish", ["SAFETY", "RECITATION", "MAX_TOKENS", "OTHER"])
def test_refusal_or_cutoff_is_an_answer_not_retried(finish):
    api = Api((200, {"candidates": [{"finishReason": finish}]}))
    text, meta = api.generate()
    assert text == "" and len(api.calls) == 1
    assert meta["response"]["candidates"][0]["finishReason"] == finish


def test_server_errors_retried_with_exponential_backoff():
    api = Api((503, err()), (500, err()), (200, OK))
    _, meta = api.generate()
    assert meta["attempts"] == 3 and api.sleeps == [5.0, 10.0]


def test_network_failure_retried():
    api = Api(TimeoutError("timed out"), ConnectionResetError("reset"), (200, OK))
    assert api.generate()[1]["attempts"] == 3


def test_rate_limit_waits_as_long_as_the_api_asks():
    api = Api((429, err(details=[PER_MINUTE, RETRY_37])), (200, OK))
    api.generate()
    assert api.sleeps == [37.0]


def test_daily_quota_stops_the_run_at_once():
    api = Api((429, err("quota", [PER_DAY, RETRY_37])))
    with pytest.raises(StopRun, match="HTTP 429: quota"):
        api.generate()
    assert len(api.calls) == 1 and api.sleeps == []


def test_asked_to_wait_too_long_stops_the_run():
    hours = {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "3600s"}
    api = Api((429, err(details=[hours])))
    with pytest.raises(StopRun, match="3600 s"):
        api.generate()
    assert api.sleeps == []


def test_rate_limited_on_every_attempt_stops_the_run():
    api = Api(*[(429, err())] * g.MAX_ATTEMPTS)
    with pytest.raises(StopRun, match="daily quota probably spent"):
        api.generate()
    assert len(api.calls) == g.MAX_ATTEMPTS and api.sleeps == [5.0, 10.0, 20.0, 40.0]


def test_server_down_on_every_attempt_fails_only_this_row():
    api = Api(*[(503, err("overloaded"))] * g.MAX_ATTEMPTS)
    with pytest.raises(RuntimeError, match="HTTP 503: overloaded"):
        api.generate()


def test_network_down_on_every_attempt_fails_only_this_row():
    api = Api(*[TimeoutError("timed out")] * g.MAX_ATTEMPTS)
    with pytest.raises(RuntimeError, match="TimeoutError: timed out"):
        api.generate()


def test_bad_request_fails_only_this_row_without_retry():
    api = Api((400, err("image too large")))
    with pytest.raises(RuntimeError, match="HTTP 400: image too large"):
        api.generate()
    assert len(api.calls) == 1


@pytest.mark.parametrize("status", [401, 403, 404])
def test_bad_key_or_unknown_model_stops_the_run(status):
    api = Api((status, err("denied")))
    with pytest.raises(StopRun, match=f"HTTP {status}: denied"):
        api.generate()
    assert len(api.calls) == 1


def test_invalid_key_stops_the_run_although_it_is_a_400():
    # the real API's answer to a wrong key (probed 2026-12-28)
    info = {"@type": "type.googleapis.com/google.rpc.ErrorInfo", "reason": "API_KEY_INVALID"}
    api = Api((400, err("API key not valid. Please pass a valid API key.", [info])))
    with pytest.raises(StopRun, match="API key not valid"):
        api.generate()
    assert len(api.calls) == 1


@pytest.mark.parametrize(
    ("reply", "error"),
    [
        ((403, err("Consumer 'api_key:KEY' has been suspended")), StopRun),
        ((400, err("bad request for api_key:KEY")), RuntimeError),
        (ConnectionError("proxy refused header KEY"), RuntimeError),
    ],
)
def test_error_text_never_contains_the_key(reply, error):
    api = Api(*[reply] * g.MAX_ATTEMPTS)
    with pytest.raises(error) as e:
        api.generate()
    assert "KEY" not in str(e.value) and "***" in str(e.value)


def test_pace_runs_before_every_attempt():
    order = []
    api = Api((503, err()), (503, err()), (200, OK))
    send = api.send
    api.send = lambda *a: (order.append("send"), send(*a))[1]
    api.generate(pace=lambda: order.append("pace"))
    assert order == ["pace", "send"] * 3


@pytest.mark.parametrize(
    "body",
    [
        {"error": "plain text"},
        {"error": {"message": "x", "details": None}},
        {"error": {"message": "x", "details": ["text", {"@type": None}]}},
        {"error": {"details": [{"@type": "x/RetryInfo"}]}},  # no retryDelay
        {"error": {"details": [{"@type": "x/RetryInfo", "retryDelay": "soon"}]}},
        {"error": {"details": [{"@type": "x/QuotaFailure", "violations": [{"quotaId": None}]}]}},
        {"error": {"details": [{"@type": "x/ErrorInfo", "reason": None}]}},
    ],
)
def test_odd_error_bodies_still_follow_the_retry_rules(body):
    api = Api(*[(429, body)] * g.MAX_ATTEMPTS)
    with pytest.raises(StopRun, match="daily quota probably spent"):
        api.generate()
    assert api.sleeps == [5.0, 10.0, 20.0, 40.0]


def test_post_wraps_a_non_object_error_body(monkeypatch):
    def urlopen(request, timeout):
        raise g.urllib.error.HTTPError(request.full_url, 429, "Too Many", {}, io.BytesIO(b"[1, 2]"))

    monkeypatch.setattr(g.urllib.request, "urlopen", urlopen)
    assert g.post("https://example.invalid", "SECRET", {}) == (
        429,
        {"error": {"message": "[1, 2]"}},
    )


# --- quota helpers ---


def test_retry_delay_and_daily_quota_parsing():
    assert g.retry_delay(err(details=[RETRY_37])) == 37.0
    assert g.retry_delay(err(details=[{"@type": "x/RetryInfo", "retryDelay": "1.5s"}])) == 1.5
    assert g.retry_delay(err()) is None and g.retry_delay({}) is None
    assert g.daily_quota_spent(err(details=[PER_DAY]))
    assert not g.daily_quota_spent(err(details=[PER_MINUTE]))
    assert not g.daily_quota_spent({})


# --- pacing ---


def test_pacer_spaces_call_starts():
    now, sleeps = [100.0], []

    def sleep(seconds):
        sleeps.append(seconds)
        now[0] += seconds

    pacer = g.Pacer(4.8, clock=lambda: now[0], sleep=sleep)
    pacer.wait()  # first call: no wait
    now[0] += 1.0  # the call took 1 s
    pacer.wait()  # must start 4.8 s after the previous start
    now[0] += 10.0  # a slow call: already past the interval
    pacer.wait()
    assert sleeps == [pytest.approx(3.8)]


# --- key ---


def test_dotenv_parsing(tmp_path):
    env = tmp_path / ".env"
    env.write_text(
        "# comment\nGEMINI_API_KEY = 'abc=def' \nHF_TOKEN=\n\nnot a pair\n", encoding="utf-8"
    )
    assert g.dotenv(env) == {"GEMINI_API_KEY": "abc=def", "HF_TOKEN": ""}
    assert g.dotenv(tmp_path / "missing") == {}


def test_api_key_prefers_environment_then_dotenv(tmp_path, monkeypatch):
    env = tmp_path / ".env"
    env.write_text("GEMINI_API_KEY=from-file\n", encoding="utf-8")
    g.api_key.cache_clear()
    monkeypatch.setenv("GEMINI_API_KEY", "from-env")
    assert g.api_key(env) == "from-env"
    g.api_key.cache_clear()
    monkeypatch.delenv("GEMINI_API_KEY")
    assert g.api_key(env) == "from-file"
    g.api_key.cache_clear()


@pytest.mark.parametrize(
    ("content", "encoding"),
    [
        ("GEMINI_API_KEY=from-file\n", "utf-8-sig"),  # BOM: Notepad, PowerShell 5.1 Out-File
        ('  GEMINI_API_KEY = "from-file"  \r\n', "utf-8"),
    ],
)
def test_api_key_reads_windows_made_dotenv(tmp_path, monkeypatch, content, encoding):
    g.api_key.cache_clear()
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    env = tmp_path / ".env"
    env.write_bytes(content.encode(encoding))
    assert g.api_key(env) == "from-file"
    g.api_key.cache_clear()


def test_utf16_dotenv_stops_the_run(tmp_path, monkeypatch):
    g.api_key.cache_clear()
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    env = tmp_path / ".env"
    env.write_bytes("GEMINI_API_KEY=abc\n".encode("utf-16"))  # PowerShell 5.1 `>`
    with pytest.raises(StopRun, match="not UTF-8"):
        g.api_key(env)


def test_key_from_environment_is_stripped(tmp_path, monkeypatch):
    g.api_key.cache_clear()
    monkeypatch.setenv("GEMINI_API_KEY", "  abc123\r\n")  # a CR/LF would break the header
    assert g.api_key(tmp_path / "none") == "abc123"
    g.api_key.cache_clear()


@pytest.mark.parametrize("key", ["abc 123", "abc\x00", "চাবি"])
def test_malformed_key_stops_the_run_without_echoing_it(tmp_path, monkeypatch, key):
    g.api_key.cache_clear()
    monkeypatch.setenv("GEMINI_API_KEY", key)
    with pytest.raises(StopRun) as e:
        g.api_key(tmp_path / "none")
    assert key not in str(e.value)


def test_missing_key_stops_the_run(tmp_path, monkeypatch):
    g.api_key.cache_clear()
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    empty = tmp_path / ".env"
    empty.write_text("GEMINI_API_KEY=\n", encoding="utf-8")
    with pytest.raises(StopRun, match="GEMINI_API_KEY is not set"):
        g.api_key(empty)


# --- engine ---


def test_engine_config_pins_model_and_prompt_but_no_secret(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "SECRET")
    config = g.engine().config
    assert config["model"] == g.MODEL and config["prompt"] == g.PROMPT
    assert "SECRET" not in json.dumps(config)
    other = g.engine("gemini-3.8-flash").config
    assert predict.config_id(config) != predict.config_id(other)  # other model: other cache


def test_engine_stops_after_failed_rows_in_a_row(monkeypatch):
    outcomes = iter(["fail"] * 4 + ["ok"] + ["fail"] * 5)

    def generate(png, model, key, pace):
        if next(outcomes) == "fail":
            raise RuntimeError("HTTP 400: User location is not supported")
        return "ক", {}

    monkeypatch.setattr(g, "generate", generate)
    monkeypatch.setattr(g, "api_key", lambda: "KEY")
    read = g.engine().read
    for _ in range(4):
        with pytest.raises(RuntimeError):  # each alone is one bad row
            read({"image": b""})
    assert read({"image": b""}) == ("ক", {})  # a success resets the count
    for _ in range(4):
        with pytest.raises(RuntimeError):
            read({"image": b""})
    with pytest.raises(StopRun, match="5 rows in a row failed, last: HTTP 400"):
        read({"image": b""})


def test_engine_paces_every_attempt_at_the_models_rate(monkeypatch):
    paces = []

    def generate(png, model, key, pace):
        paces.append(pace)
        return "ক", {}

    monkeypatch.setattr(g, "generate", generate)
    monkeypatch.setattr(g, "api_key", lambda: "KEY")
    g.engine("gemini-3.8-flash").read({"image": b""})
    pacer = paces[0].__self__  # generate calls it before each attempt
    assert isinstance(pacer, g.Pacer) and pacer.interval == pytest.approx(60 / 5 * 1.2)


def test_unknown_model_has_no_rate_limit():
    with pytest.raises(KeyError):
        g.engine("gemini-unknown")


def test_engine_run_caches_raw_response(tmp_path, monkeypatch):
    split = tmp_path / "val.parquet"
    pl.DataFrame({"id": ["a", "b"], "source": ["synth"] * 2, "image": [b"1", b"2"]}).write_parquet(
        split
    )
    seen = []

    def generate(png, model, key, pace):
        seen.append((png, model, key))
        return "ক", {"response": OK, "latency_s": 0.5, "attempts": 1}

    monkeypatch.setattr(g, "generate", generate)
    monkeypatch.setattr(g, "api_key", lambda: "KEY")
    monkeypatch.setattr(g, "PACE", 0)  # no real sleeping
    df = predict.load(predict.run(g.engine(), split, tmp_path / "out"))
    assert sorted(seen) == [(b"1", g.MODEL, "KEY"), (b"2", g.MODEL, "KEY")]
    assert df["pred"].to_list() == ["ক", "ক"]
    assert json.loads(df["meta"][0])["response"] == OK


def test_api_stats_from_cached_responses():
    blocked = {"promptFeedback": {"blockReason": "SAFETY"}, "modelVersion": "v1"}
    preds = pl.DataFrame(
        {
            "id": ["a", "b", "c"],
            "meta": [
                json.dumps({"response": OK, "latency_s": 1.5, "attempts": 2}),
                json.dumps({"response": blocked, "latency_s": 0.5, "attempts": 1}),
                None,  # an errored row has no response
            ],
        }
    )
    stats = g.api_stats(preds)
    assert stats["id"].to_list() == ["a", "b"]
    assert stats["finish"].to_list() == ["STOP", "BLOCKED_SAFETY"]
    assert stats["model_version"].to_list() == ["gemini-3.5-flash-lite-001", "v1"]
    a = stats.row(0, named=True)
    assert (a["input_tokens"], a["output_tokens"], a["thinking_tokens"]) == (300, 9, 40)
    assert (a["latency_s"], a["attempts"]) == (1.5, 2)
    assert stats.row(1, named=True)["input_tokens"] == 0
    assert g.api_stats(preds.head(0)).is_empty()
