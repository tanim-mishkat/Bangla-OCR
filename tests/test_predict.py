import runpy
import sys

import polars as pl
import pytest

from bangla_ocr import predict
from bangla_ocr.predict import Engine


@pytest.fixture
def split(tmp_path):
    path = tmp_path / "test.parquet"
    pl.DataFrame(
        {
            "id": [f"r{i}" for i in range(7)],
            "source": ["synth"] * 6 + ["reid2019"],
            "image": [f"img{i}".encode() for i in range(7)],
        }
    ).write_parquet(path)
    return path


def fake(calls: list, fail: set = frozenset(), config: dict | None = None) -> Engine:
    def read(row):
        calls.append(row["id"])
        if row["id"] in fail:
            raise RuntimeError("rate limited")
        return "" if row["id"] == "r0" else row["image"].decode().upper()

    return Engine("fake", config or {"v": 1}, read)


def test_predicts_every_row_and_keeps_empty_output(split, tmp_path):
    calls = []
    path = predict.run(fake(calls), split, tmp_path / "out", batch=3)
    df = predict.load(path)
    assert sorted(calls) == [f"r{i}" for i in range(7)]
    assert df.schema == predict.SCHEMA
    assert len(list(path.glob("part-*.parquet"))) == 3  # 7 rows in batches of 3
    preds = dict(zip(df["id"], df["pred"], strict=True))
    assert preds["r0"] == "" and preds["r1"] == "IMG1"  # "" is a prediction, not missing
    assert df["error"].null_count() == 7


def test_resume_runs_only_missing_ids(split, tmp_path):
    out = tmp_path / "out"
    predict.run(fake([]), split, out, limit=4)
    calls = []
    predict.run(fake(calls), split, out)
    assert calls == ["r4", "r5", "r6"]


def test_errors_are_recorded_then_retried(split, tmp_path):
    out = tmp_path / "out"
    path = predict.run(fake([], fail={"r2"}), split, out)
    first = predict.load(path).filter(pl.col("id") == "r2").row(0, named=True)
    assert first["pred"] is None and first["error"] == "RuntimeError: rate limited"

    calls = []
    predict.run(fake(calls), split, out)
    assert calls == ["r2"]
    df = predict.load(path)
    assert df.height == 7 and df["error"].null_count() == 7  # retry superseded the error


def test_new_config_never_reuses_old_predictions(split, tmp_path):
    out = tmp_path / "out"
    a = predict.run(fake([], config={"psm": 7}), split, out)
    calls = []
    b = predict.run(fake(calls, config={"psm": 6}), split, out)
    assert a != b and len(calls) == 7
    assert (b / "config.json").read_text(encoding="utf-8").count('"psm": 6') == 1


def test_config_id_ignores_key_order():
    assert predict.config_id({"a": 1, "b": 2}) == predict.config_id({"b": 2, "a": 1})


def test_load_missing_dir_is_empty(tmp_path):
    assert predict.load(tmp_path / "nothing").is_empty()


def test_changed_input_data_never_reuses_old_predictions(split, tmp_path):
    out = tmp_path / "out"
    a = predict.run(fake([]), split, out)
    pl.read_parquet(split).with_columns(image=pl.lit(b"new")).write_parquet(split)
    calls = []
    b = predict.run(fake(calls), split, out)
    assert a != b and len(calls) == 7
    assert b == predict.run_dir(fake([]), split, out)


# --- ids subset (a fixed sample) ---


def test_ids_run_only_those_rows(split, tmp_path):
    calls = []
    path = predict.run(fake(calls), split, tmp_path / "out", ids=["r5", "r1", "r3"])
    assert sorted(calls) == ["r1", "r3", "r5"]
    assert sorted(predict.load(path)["id"]) == ["r1", "r3", "r5"]


def test_sample_and_full_run_share_one_cache(split, tmp_path):
    out = tmp_path / "out"
    a = predict.run(fake([]), split, out, ids=["r1", "r3"])
    calls = []
    b = predict.run(fake(calls), split, out)
    assert a == b == predict.run_dir(fake([]), split, out)  # ids are not in the cache key
    assert sorted(calls) == ["r0", "r2", "r4", "r5", "r6"]


def test_limit_applies_to_the_selected_ids(split, tmp_path):
    calls = []
    predict.run(fake(calls), split, tmp_path / "out", ids=["r6", "r2", "r4"], limit=2)
    assert sorted(calls) == ["r2", "r4"]


def test_unknown_ids_are_refused_before_any_call(split, tmp_path):
    calls = []
    with pytest.raises(ValueError, match="1 ids are not in"):
        predict.run(fake(calls), split, tmp_path / "out", ids=["r1", "nope"])
    assert calls == []


# --- meta (an engine's raw response) ---


def test_engine_may_return_text_with_meta(split, tmp_path):
    engine = Engine("fake", {"v": 1}, lambda row: ("ক", {"finish": "STOP", "text": "কখ"}))
    df = predict.load(predict.run(engine, split, tmp_path / "out", limit=1))
    assert df["pred"][0] == "ক"
    assert df["meta"][0] == '{"finish": "STOP", "text": "কখ"}'  # JSON, Bangla not escaped


def test_text_only_engine_has_null_meta(split, tmp_path):
    df = predict.load(predict.run(fake([]), split, tmp_path / "out"))
    assert df["meta"].null_count() == 7


def test_load_reads_parts_written_before_meta_existed(tmp_path):
    old = {"id": ["r0", "r1"], "pred": ["ক", None], "seconds": [0.1, 0.2], "error": [None, "E: x"]}
    pl.DataFrame(old).write_parquet(tmp_path / "part-00000.parquet")
    retry = {"id": "r1", "pred": "খ", "seconds": 0.3, "error": None, "meta": "{}"}
    pl.DataFrame([retry], schema=predict.SCHEMA).write_parquet(tmp_path / "part-00001.parquet")
    df = predict.load(tmp_path)
    assert df.schema == predict.SCHEMA
    assert df.sort("id").rows() == [("r0", "ক", 0.1, None, None), ("r1", "খ", 0.3, None, "{}")]


# --- stopping mid-batch ---


@pytest.mark.parametrize("stop", [predict.StopRun("daily quota spent"), KeyboardInterrupt()])
def test_stop_mid_batch_keeps_finished_rows(split, tmp_path, stop):
    def read(row):
        if row["id"] == "r2":
            raise stop
        return "ok"

    out = tmp_path / "out"
    with pytest.raises(type(stop)):
        predict.run(Engine("fake", {"v": 1}, read), split, out)
    path = predict.run_dir(fake([]), split, out)
    saved = predict.load(path)
    assert "r2" not in saved["id"].to_list()  # the stopped row is not recorded as an error
    assert saved.height >= 1 and saved["error"].null_count() == saved.height

    calls = []
    predict.run(fake(calls), split, out)  # resume: only what is missing
    assert sorted(calls) == sorted({f"r{i}" for i in range(7)} - set(saved["id"]))


@pytest.mark.filterwarnings("ignore::RuntimeWarning")  # runpy: module already imported
def test_cli_stops_when_an_engine_raises_stoprun(split, tmp_path, monkeypatch):
    # `python -m bangla_ocr.predict` is a second copy of the module (__main__); the engine
    # raises the importable copy's StopRun, which the CLI must still treat as a stop.
    def read(row):
        raise predict.StopRun("no key")

    engine = Engine("fake", {"v": 1}, read)
    monkeypatch.setattr(predict, "engines", lambda: {"fake": lambda: engine})
    monkeypatch.setattr(predict.checks, "split_paths", lambda: {"test": split})
    monkeypatch.setattr(sys, "argv", ["predict", "fake"])
    monkeypatch.chdir(tmp_path)  # PRED_DIR is relative
    with pytest.raises(SystemExit, match="stopped .*: no key"):
        runpy.run_module("bangla_ocr.predict", run_name="__main__")
    assert predict.load(predict.run_dir(engine, split)).is_empty()  # no error rows written


def test_resume_runs_new_rows_before_rows_that_failed(split, tmp_path):
    # rows that fail every time must not block a resume from reaching untried rows
    out = tmp_path / "out"
    predict.run(fake([], fail={"r1", "r2"}), split, out, limit=4)  # r0 ok, r1 r2 fail, r3 ok
    calls = []
    predict.run(fake(calls, fail={"r1", "r2"}), split, out, batch=2)
    assert calls == ["r4", "r5", "r6", "r1", "r2"]


def test_rows_run_in_sorted_id_order(tmp_path):
    path = tmp_path / "test.parquet"
    ids = ["r3", "r0", "r2", "r1"]  # file order is not id order
    pl.DataFrame({"id": ids, "source": ["synth"] * 4, "image": [b"x"] * 4}).write_parquet(path)
    calls = []
    predict.run(fake(calls), path, tmp_path / "out", batch=3)
    assert calls == ["r0", "r1", "r2", "r3"]
