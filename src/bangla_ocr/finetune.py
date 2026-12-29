"""Fine-tune EasyOCR's bengali_g1 recogniser on our synthetic train split, on a CPU.

The CNN (44M parameters) stays frozen, so its output per image never changes: compute it once,
cache it, and train only the sequence + output layers ("the head") on the cached features.
Preprocessing is EasyOCR's own code, so the head trains on what it sees at inference. (Two
engine-only steps are left out of val CER here: quantisation, and EasyOCR's second try with more
contrast when its confidence is very low.)

Learning rate (LRS) and epoch are chosen on val. REID and the test split are never read here.

Usage: python -m bangla_ocr.finetune features            (~1 h, resumable)
       python -m bangla_ocr.finetune train --lr 3e-4     (~8 min per epoch, resumable)
       python -m bangla_ocr.finetune export              (best val run -> MODEL_PATH)
"""

import argparse
import hashlib
import json
import math
from importlib.metadata import version
from pathlib import Path

import numpy as np
import polars as pl

from bangla_ocr import checks
from bangla_ocr.download import sha256_file
from bangla_ocr.metrics import edit_distance
from bangla_ocr.normalise import normalise_text
from bangla_ocr.sources import EASYOCR_BEN

FEATURE_DIR = Path("data/interim/ft_features")
RUN_DIR = Path("data/models/easyocr_ft/runs")
MODEL_PATH = Path("data/models/easyocr_ft/bengali_ft.pth")
HEIGHT = 64  # EasyOCR's model height; padded widths are multiples of it
SHARD = 256
CNN_BATCH = 16
THREADS = 8  # physical cores
BATCH = 32
EPOCHS = 4
LRS = (3e-4, 1e-3, 1e-4)  # fixed before training; export needs all of them finished
WARMUP = 100
SEED = 20261229

# EasyOCR's charset has these three precomposed; NFC labels keep them as letter + nukta.
PRECOMPOSED = {"\u09a1\u09bc": "\u09dc", "\u09a2\u09bc": "\u09dd", "\u09af\u09bc": "\u09df"}


def encode(text: str, charset: dict[str, int], allowed: set[str]) -> list[int] | None:
    """Label -> CTC class ids; None if the model cannot output one of its characters."""
    for pair, char in PRECOMPOSED.items():
        text = text.replace(pair, char)
    if set(text) - allowed or set(text) - charset.keys():
        return None
    return [charset[c] for c in text]


def padded_width(width: int, height: int) -> int:
    """Width EasyOCR pads this image to. Images of equal padded width can share a batch."""
    ratio = width / height
    return math.ceil(max(ratio, 1 / ratio)) * HEIGHT


def shards(rows: pl.DataFrame, size: int = SHARD) -> list[tuple[int, list[str]]]:
    """(padded width, ids) groups; one width per shard, so a shard is one dense array."""
    keyed = rows.select(
        "id",
        padded=pl.struct("width", "height").map_elements(
            lambda r: padded_width(r["width"], r["height"]), return_dtype=pl.Int64
        ),
    ).sort("padded", "id")
    out = []
    for (width,), group in keyed.group_by("padded", maintain_order=True):
        ids = group["id"].to_list()
        out += [(width, ids[i : i + size]) for i in range(0, len(ids), size)]
    return out


def batches(sizes: list[tuple[int, int]], batch: int, rng: np.random.Generator) -> list[list]:
    """Shuffled batches of (shard, row); a batch only mixes shards of the same width.

    sizes: (padded width, rows) of each shard.
    """
    by_width: dict[int, list] = {}
    for shard, (width, n) in enumerate(sizes):
        by_width.setdefault(width, []).extend((shard, row) for row in range(n))
    out = []
    for width in sorted(by_width):
        items = by_width[width]
        items = [items[i] for i in rng.permutation(len(items))]
        out += [items[i : i + batch] for i in range(0, len(items), batch)]
    return [out[i] for i in rng.permutation(len(out))]


def lr_factor(step: int, total: int, warmup: int = WARMUP) -> float:
    """Linear warmup, then cosine decay to 0."""
    if step < warmup:
        return (step + 1) / warmup
    return 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, total - warmup)))


def base_reader():
    """The pinned recogniser, not quantised (quantised layers cannot be trained)."""
    import easyocr

    from bangla_ocr.easyocr_engine import SETTINGS, model_dir

    return easyocr.Reader(
        SETTINGS["langs"],
        gpu=False,
        detector=False,
        model_storage_directory=str(model_dir()),
        download_enabled=False,
        quantize=False,
        verbose=False,
    )


def prepare(png: bytes):
    """PNG -> (1, 1, 64, padded width) tensor, as Reader.recognize does for a whole image."""
    from easyocr.recognition import AlignCollate
    from easyocr.utils import get_image_list, reformat_input
    from PIL import Image

    _, grey = reformat_input(png)
    height, width = grey.shape
    crops, max_width = get_image_list([[0, width, 0, height]], [], grey, model_height=HEIGHT)
    collate = AlignCollate(imgH=HEIGHT, imgW=int(max_width), keep_ratio_with_pad=True)
    return collate([Image.fromarray(crops[0][1], "L")])


def visual(model, images):
    """The frozen part of easyocr's Model.forward: images -> (batch, frames, 512)."""
    out = model.FeatureExtraction(images)
    return model.AdaptiveAvgPool(out.permute(0, 3, 1, 2)).squeeze(3)


def head(model):
    """The trained part of Model.forward: features -> class scores per frame."""
    import torch

    return torch.nn.Sequential(model.SequenceModeling, model.Prediction)


def alphabet(reader) -> tuple[dict[str, int], set[str]]:
    """(character -> class id, characters the engine may output)."""
    return reader.converter.dict, set(reader.lang_char)


def labels(split: str, reader) -> pl.DataFrame:
    """Rows of a split. Train drops labels the model cannot spell; val keeps all, like test."""
    df = pl.read_parquet(
        checks.split_paths()[split], columns=["id", "source", "text", "width", "height"]
    )
    if (df["source"] != "synth").any():
        raise ValueError(f"{split} has non-synth rows: REID is test-only")
    if split == "train":
        charset, allowed = alphabet(reader)
        keep = [encode(t, charset, allowed) is not None for t in df["text"]]
        print(f"train: {df.height - sum(keep)} of {df.height} rows dropped (not in charset)")
        df = df.filter(pl.Series(keep))
    return df


def feature_path(split: str) -> Path:
    key = f"{EASYOCR_BEN.sha256}:{sha256_file(checks.split_paths()[split])}"
    return FEATURE_DIR / f"{split}-{hashlib.sha256(key.encode()).hexdigest()[:12]}"


def _sha(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def check_manifest(split: str, plan: list, create: bool = False) -> None:
    """Shards are matched to rows by position only, so refuse shards made from another plan.

    The plan also depends on code (which labels are dropped, shard size), not just on the data.
    """
    path = feature_path(split) / "manifest.json"
    packages = ("easyocr", "torch", "opencv-python-headless")
    manifest = {"plan": _sha(plan), **{name: version(name) for name in packages}}
    if create and not path.exists():
        if any(path.parent.glob("*.npy")):
            raise ValueError(f"{path.parent}: shards without a manifest, delete them first")
        path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    if json.loads(path.read_text(encoding="utf-8")) != manifest:
        raise ValueError(f"{path.parent}: features were made by other code, delete them first")


def extract(split: str, reader) -> None:
    """Cache CNN features, one float16 .npy per shard. Finished shards are skipped."""
    import torch

    out = feature_path(split)
    out.mkdir(parents=True, exist_ok=True)
    plan = shards(labels(split, reader))
    check_manifest(split, plan, create=True)
    model = reader.recognizer.eval()
    for n, (_, ids) in enumerate(plan):
        path = out / f"{n:04d}.npy"
        if path.exists():
            continue
        images = (
            pl.scan_parquet(checks.split_paths()[split])
            .filter(pl.col("id").is_in(ids))
            .select("id", "image")
            .collect()
        )
        images = dict(images.iter_rows())
        parts = []
        with torch.inference_mode():
            for i in range(0, len(ids), CNN_BATCH):
                batch = torch.cat([prepare(images[pid]) for pid in ids[i : i + CNN_BATCH]])
                parts.append(visual(model, batch).numpy().astype(np.float16))
        tmp = path.with_suffix(".tmp")
        with open(tmp, "wb") as f:
            np.save(f, np.concatenate(parts))
        tmp.replace(path)
        print(f"  {split} {n + 1}/{len(plan)} shards", flush=True)


def load_features(split: str, reader) -> tuple[list[np.ndarray], list[tuple[int, list[str]]], dict]:
    """(memory-mapped shards, shard plan, id -> label text)."""
    df = labels(split, reader)
    plan = shards(df)
    check_manifest(split, plan)
    path = feature_path(split)
    arrays = [np.load(path / f"{n:04d}.npy", mmap_mode="r") for n in range(len(plan))]
    for (_, ids), a in zip(plan, arrays, strict=True):
        if len(ids) != len(a):
            raise ValueError(f"{path}: feature shards do not match the split")
    return arrays, plan, dict(df.select("id", "text").iter_rows())


def evaluate(net, reader, data) -> float:
    """Greedy CER on a split: characters the engine blocks are blocked here too."""
    import torch

    arrays, plan, text = data
    charset, allowed = alphabet(reader)
    blocked = [i for c, i in charset.items() if c not in allowed]
    edits = chars = 0
    net.eval()
    with torch.inference_mode():
        for a, (_, ids) in zip(arrays, plan, strict=True):
            for i in range(0, len(ids), BATCH):
                scores = net(torch.from_numpy(a[i : i + BATCH].astype(np.float32)))
                scores[:, :, blocked] = -math.inf
                best = scores.argmax(2)
                hyps = reader.converter.decode_greedy(
                    best.reshape(-1).numpy(), [best.shape[1]] * len(best)
                )
                for pid, hyp in zip(ids[i : i + BATCH], hyps, strict=True):
                    edits += edit_distance(text[pid], normalise_text(hyp))
                    chars += len(text[pid])
    return edits / chars


def _save(obj, path: Path) -> None:
    import torch

    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def run_config(lr: float, epochs: int, seed: int) -> dict:
    """Everything a run depends on. Its hash names the run, so new data never resumes an old one."""
    paths = checks.split_paths()
    return {
        "lr": lr,
        "epochs": epochs,
        "seed": seed,
        "batch": BATCH,
        "warmup": WARMUP,
        "base_sha256": EASYOCR_BEN.sha256,
        "train_sha256": sha256_file(paths["train"]),
        "val_sha256": sha256_file(paths["val"]),
    }


def run_path(config: dict) -> Path:
    return RUN_DIR / f"lr{config['lr']:g}-{_sha(config)[:8]}.pt"


def train(lr: float, epochs: int = EPOCHS, seed: int = SEED) -> Path:
    """Train the head, tracking the best epoch by val CER. A rerun resumes after the last epoch.

    A run is one file (last + best weights, optimiser, history), replaced atomically per epoch:
    a kill can never leave weights and history that disagree.
    """
    import torch
    from torch.nn.functional import ctc_loss

    torch.set_num_threads(THREADS)
    config = run_config(lr, epochs, seed)
    path = run_path(config)
    path.parent.mkdir(parents=True, exist_ok=True)
    reader = base_reader()
    net = head(reader.recognizer)
    charset, allowed = alphabet(reader)
    arrays, plan, text = load_features("train", reader)
    val = load_features("val", reader)
    targets = {pid: encode(t, charset, allowed) for pid, t in text.items()}
    sizes = [(width, len(ids)) for width, ids in plan]
    steps = len(batches(sizes, BATCH, np.random.default_rng(0)))
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.01)
    if path.exists():
        state = torch.load(path, weights_only=True)
        if state["targets_sha256"] != _sha(targets):
            raise ValueError(f"{path}: trained on differently encoded labels, delete it first")
        net.load_state_dict(state["net"])
        opt.load_state_dict(state["opt"])
        best, history = state["best"], state["history"]
    else:
        best = {k: v.clone() for k, v in net.state_dict().items()}
        history = [{"epoch": 0, "loss": None, "val_cer": evaluate(net, reader, val)}]
    print(f"{path.name}: {history}", flush=True)

    for epoch in range(len(history), epochs + 1):
        net.train()
        rng = np.random.default_rng([seed, epoch])  # per epoch: a resumed run sees the same order
        total = 0.0
        for i, batch in enumerate(batches(sizes, BATCH, rng)):
            x = torch.from_numpy(np.stack([arrays[s][r] for s, r in batch]).astype(np.float32))
            y = [targets[plan[s][1][r]] for s, r in batch]
            for group in opt.param_groups:
                group["lr"] = lr * lr_factor((epoch - 1) * steps + i, epochs * steps, WARMUP)
            log_probs = net(x).log_softmax(2).transpose(0, 1)
            loss = ctc_loss(
                log_probs,
                torch.tensor([c for t in y for c in t]),
                torch.full((len(y),), x.shape[1]),
                torch.tensor([len(t) for t in y]),
                zero_infinity=True,
            )
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step()
            total += loss.item()
        cer = evaluate(net, reader, val)
        if cer < min(h["val_cer"] for h in history):
            best = {k: v.clone() for k, v in net.state_dict().items()}
        history.append({"epoch": epoch, "loss": total / steps, "val_cer": cer})
        _save(
            {
                "net": net.state_dict(),
                "best": best,
                "opt": opt.state_dict(),
                "history": history,
                "config": config,
                "targets_sha256": _sha(targets),
            },
            path,
        )
        print(f"  epoch {epoch}: loss {total / steps:.4f}  val CER {cer:.4f}", flush=True)
    return path


def export(
    out: Path = MODEL_PATH, lrs: tuple = LRS, epochs: int = EPOCHS, seed: int = SEED
) -> dict:
    """Best run by val CER -> a full recogniser file in EasyOCR's format + a JSON record.

    Needs every planned run, finished: picking from whatever exists would let the choice (and
    the number of models that ever see test) depend on when this was called.
    """
    import torch

    runs = {}
    for lr in lrs:
        path = run_path(run_config(lr, epochs, seed))
        history = torch.load(path, weights_only=True)["history"] if path.exists() else []
        if len(history) != epochs + 1:
            raise ValueError(f"{path} is not finished: run `finetune train --lr {lr:g}` first")
        runs[path] = history
    chosen = min(runs, key=lambda path: min(h["val_cer"] for h in runs[path]))
    state = torch.load(chosen, weights_only=True)
    reader = base_reader()
    # head() shares its layers with the full model, so this updates reader.recognizer
    head(reader.recognizer).load_state_dict(state["best"])
    out.parent.mkdir(parents=True, exist_ok=True)
    # "module." prefix: EasyOCR's loader strips it (weights saved from DataParallel)
    _save({f"module.{k}": v for k, v in reader.recognizer.state_dict().items()}, out)
    record = {
        "run": chosen.stem,
        "epoch": min(state["history"], key=lambda h: h["val_cer"])["epoch"],
        "model_sha256": sha256_file(out),
        "torch": torch.__version__,
        "config": state["config"],
        "runs": {path.stem: history for path, history in runs.items()},
    }
    out.with_suffix(".json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    return record


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="step", required=True)
    sub.add_parser("features")
    t = sub.add_parser("train")
    t.add_argument("--lr", type=float, required=True)
    t.add_argument("--epochs", type=int, default=EPOCHS)
    sub.add_parser("export")
    args = ap.parse_args()

    if args.step == "features":
        import torch

        torch.set_num_threads(THREADS)
        reader = base_reader()
        for split in ("val", "train"):
            extract(split, reader)
    elif args.step == "train":
        print(train(args.lr, args.epochs))
    else:
        record = export()
        print(json.dumps({k: v for k, v in record.items() if k != "runs"}, indent=2))


if __name__ == "__main__":
    main()
