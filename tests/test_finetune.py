import importlib.util

import numpy as np
import polars as pl
import pytest

from bangla_ocr import checks, easyocr_engine, finetune
from bangla_ocr.download import RAW_DIR
from bangla_ocr.finetune import batches, encode, lr_factor, padded_width, shards

CHARSET = {c: i for i, c in enumerate("কখি।৷a \u09dc\u09df", start=1)}
ALLOWED = set(CHARSET) - {"a"}

# --- labels ---


def test_encode_gives_class_ids_in_order():
    assert encode("কি খ।", CHARSET, ALLOWED) == [1, 3, 7, 2, 4]


def test_encode_uses_the_models_precomposed_letters():
    # NFC labels hold letter + nukta (2 code points); the model has one class for the pair
    assert encode("\u09af\u09bc\u09a1\u09bc", CHARSET, ALLOWED) == [9, 8]


def test_encode_rejects_a_character_the_model_does_not_have():
    assert encode("ক°", CHARSET, ALLOWED) is None


def test_encode_rejects_a_character_the_engine_blocks():
    assert encode("কa", CHARSET, ALLOWED) is None  # in the charset, but never output for Bangla


# --- shards and batches ---


@pytest.mark.parametrize(
    ("width", "height", "expected"),
    [(640, 64, 640), (641, 64, 704), (64, 64, 64), (32, 64, 128), (300, 50, 384)],
)
def test_padded_width(width, height, expected):
    assert padded_width(width, height) == expected


def rows(widths: list[int]) -> pl.DataFrame:
    return pl.DataFrame(
        {"id": [f"r{i}" for i in range(len(widths))], "width": widths, "height": 64}
    )


def test_a_shard_has_one_width_and_every_row_is_in_one_shard():
    df = rows([100, 600, 110, 120, 590, 125])
    out = shards(df, size=3)
    assert out == [(128, ["r0", "r2", "r3"]), (128, ["r5"]), (640, ["r1", "r4"])]


def test_shards_do_not_depend_on_row_order():
    df = rows([100, 600, 110, 120, 590])
    assert shards(df.reverse(), size=2) == shards(df, size=2)


def test_batches_cover_each_row_once_and_never_mix_widths():
    sizes = [(128, 5), (128, 4), (640, 3)]
    out = batches(sizes, 4, np.random.default_rng(0))
    every_row = [(shard, row) for shard, (_, n) in enumerate(sizes) for row in range(n)]
    assert sorted(x for b in out for x in b) == every_row
    assert all(len({sizes[s][0] for s, _ in b}) == 1 for b in out)
    assert max(len(b) for b in out) == 4


def test_batches_repeat_for_a_seed_and_change_between_epochs():
    sizes = [(128, 40), (640, 40)]
    first = batches(sizes, 8, np.random.default_rng([1, 1]))
    assert first == batches(sizes, 8, np.random.default_rng([1, 1]))
    assert first != batches(sizes, 8, np.random.default_rng([1, 2]))


def test_learning_rate_warms_up_then_decays_to_zero():
    assert lr_factor(0, 1000, warmup=100) == 0.01
    assert lr_factor(100, 1000, warmup=100) == 1.0
    assert lr_factor(550, 1000, warmup=100) == pytest.approx(0.5)
    assert lr_factor(1000, 1000, warmup=100) == pytest.approx(0.0)


# --- the real model: our split pipeline must equal EasyOCR's own ---

installed = importlib.util.find_spec("easyocr") is not None
needs_model = pytest.mark.skipif(
    not (
        installed
        and (RAW_DIR / "easyocr_models" / "bengali.pth").exists()
        and checks.split_paths()["val"].exists()
    ),
    reason="EasyOCR weights or val split not available",
)


@pytest.fixture(scope="module")
def reader():
    return finetune.base_reader()


@pytest.fixture(scope="module")
def images():
    return (
        pl.scan_parquet(checks.split_paths()["val"])
        .sort("id")
        .head(6)
        .select("id", "image", "text", "width", "height")
        .collect()
    )


@needs_model
def test_features_then_head_equals_easyocr(reader, images):
    import torch

    net = finetune.head(reader.recognizer.eval())
    charset, allowed = finetune.alphabet(reader)
    blocked = [i for c, i in charset.items() if c not in allowed]
    for r in images.iter_rows(named=True):
        x = finetune.prepare(r["image"])
        assert x.shape[3] == padded_width(r["width"], r["height"])
        with torch.inference_mode():
            half = finetune.visual(reader.recognizer, x).numpy().astype(np.float16)
            scores = net(torch.from_numpy(half.astype(np.float32)))
            scores[:, :, blocked] = -torch.inf
            best = scores.argmax(2)
        ours = reader.converter.decode_greedy(best.reshape(-1).numpy(), [best.shape[1]])
        assert ours == reader.recognize(r["image"], detail=0)


@needs_model
def test_train_resume_and_export_on_a_tiny_split(tmp_path, monkeypatch, images):
    import torch

    df = images.with_columns(source=pl.lit("synth"))
    paths = {s: tmp_path / f"{s}.parquet" for s in ("train", "val")}
    for path in paths.values():
        df.write_parquet(path)
    monkeypatch.setattr(checks, "split_paths", lambda: paths)
    monkeypatch.setattr(finetune, "FEATURE_DIR", tmp_path / "features")
    monkeypatch.setattr(finetune, "RUN_DIR", tmp_path / "runs")
    monkeypatch.setattr(finetune, "WARMUP", 1)
    base = finetune.base_reader()
    for split in paths:
        finetune.extract(split, base)

    with pytest.raises(ValueError, match="not finished"):
        finetune.export(tmp_path / "model.pth", lrs=(1e-3,), epochs=2)
    run = finetune.train(1e-3, epochs=2)
    history = torch.load(run)["history"]
    assert [h["epoch"] for h in history] == [0, 1, 2]
    assert history[2]["loss"] < history[1]["loss"]

    before = run.stat().st_mtime_ns
    assert finetune.train(1e-3, epochs=2) == run  # finished: a rerun trains nothing
    assert run.stat().st_mtime_ns == before

    out = tmp_path / "model.pth"
    record = finetune.export(out, lrs=(1e-3,), epochs=2)
    assert record["run"] == run.stem
    assert record["epoch"] == min(history, key=lambda h: h["val_cer"])["epoch"]
    with pytest.raises(ValueError, match="not finished"):  # a planned run is missing
        finetune.export(out, lrs=(1e-3, 1e-4), epochs=2)
    new, old = torch.load(out), base.recognizer.state_dict()
    assert new.keys() == {f"module.{k}" for k in old}
    best = torch.load(run)["best"]
    assert torch.equal(new["module.Prediction.weight"], best["1.weight"])
    # the frozen part, batch-norm statistics included, must not move
    assert all(
        torch.equal(new[f"module.{k}"], v) for k, v in old.items() if k.startswith("Feature")
    )


def test_features_from_another_plan_are_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(finetune, "feature_path", lambda split: tmp_path)
    plan = [(128, ["a", "b"])]
    finetune.check_manifest("train", plan, create=True)
    finetune.check_manifest("train", plan)
    with pytest.raises(ValueError, match="other code"):  # same sizes, other rows
        finetune.check_manifest("train", [(128, ["a", "c"])], create=True)


def test_shards_without_a_manifest_are_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(finetune, "feature_path", lambda split: tmp_path)
    (tmp_path / "0000.npy").touch()
    with pytest.raises(ValueError, match="without a manifest"):
        finetune.check_manifest("train", [(128, ["a"])], create=True)


def test_new_data_or_settings_start_a_new_run(tmp_path, monkeypatch):
    paths = {s: tmp_path / s for s in ("train", "val")}
    for path in paths.values():
        path.write_text("one")
    monkeypatch.setattr(checks, "split_paths", lambda: paths)
    first = finetune.run_path(finetune.run_config(1e-3, 4, 0))
    assert finetune.run_path(finetune.run_config(1e-3, 5, 0)) != first
    paths["val"].write_text("two")
    assert finetune.run_path(finetune.run_config(1e-3, 4, 0)) != first


@needs_model
def test_labels_refuses_real_rows(tmp_path, monkeypatch, images, reader):
    path = tmp_path / "train.parquet"
    images.with_columns(source=pl.lit("reid2019")).write_parquet(path)
    monkeypatch.setattr(checks, "split_paths", lambda: {"train": path})
    with pytest.raises(ValueError, match="test-only"):
        finetune.labels("train", reader)


@needs_model
def test_finetuned_engine_loads_our_file_the_way_easyocr_does(tmp_path, monkeypatch, images):
    # an exported but untrained head is the published model: outputs must not change at all
    import torch

    base = finetune.base_reader()
    path = tmp_path / "same.pth"
    torch.save({f"module.{k}": v for k, v in base.recognizer.state_dict().items()}, path)
    monkeypatch.setattr(easyocr_engine, "MODEL_PATH", path)
    easyocr_engine.finetuned_reader.cache_clear()
    ours, theirs = easyocr_engine.finetuned_engine(), easyocr_engine.engine()
    assert ours.config["model_sha256"] != theirs.config["model_sha256"]
    rows = [{"image": png, "source": "synth"} for png in images["image"][:3]]
    assert [ours.read(r) for r in rows] == [theirs.read(r) for r in rows]
    easyocr_engine.finetuned_reader.cache_clear()
