"""Laptop demo: the six optimizers on MLP-128 with CIFAR-10 (170 MB download).

The study itself trains on CIFAR-5m, a 6 GB download that needs about 10 GB
of memory. This script runs the same code path on a small world instead:
CIFAR-10's 50,000 training images, each seen once (45,056 for training =
176 steps at batch 256, the other 4,944 for validation), and its 10,000 test
images. Every optimizer uses the configuration selected for MLP-128 in the
study, on one seed. It takes about a minute and needs no other data.

    uv run python scripts/demo.py

Outputs go to logs/diagnostics/demo/ (own results/ and logs/), so the
analysis of the study never reads them. The numbers are not comparable to
the paper's: 20 times less data, and real instead of synthetic images.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from muonarch import runner, train  # noqa: E402

DATA = ROOT / "data" / "cifar10_demo"
OUT = ROOT / "logs" / "diagnostics" / "demo"
VERSION = "cifar10-demo-v1"
BATCH, STEPS = 256, 176
N_TRAIN, N_VAL, N_TEST = BATCH * STEPS, 50_000 - BATCH * STEPS, 10_000
LABEL = {"adamw": "AdamW", "muon": "Muon", "moonlight": "Moonlight",
         "muonall": "MuonAll", "lionmuon": "Lion-Muon", "manifold": "Manifold Muon"}


def prepare() -> None:
    """Write CIFAR-10 in the layout muonarch.data.Cifar5m reads."""
    if (DATA / "meta.json").exists():
        return
    from torchvision.datasets import CIFAR10
    DATA.mkdir(parents=True, exist_ok=True)
    tr = CIFAR10(DATA / "download", train=True, download=True)
    te = CIFAR10(DATA / "download", train=False, download=True)
    x, y = np.asarray(tr.data, dtype=np.uint8), np.asarray(tr.targets, dtype=np.int64)
    splits = {"train": (x[:N_TRAIN], y[:N_TRAIN]),
              "val": (x[N_TRAIN:], y[N_TRAIN:]),
              "test": (np.asarray(te.data, dtype=np.uint8),
                       np.asarray(te.targets, dtype=np.int64))}
    for name, (a, b) in splits.items():
        np.save(DATA / f"{name}.npy", a)
        np.save(DATA / f"{name}_labels.npy", b)
    (DATA / "meta.json").write_text(json.dumps(
        {"version": VERSION, "source": "CIFAR-10 (torchvision)",
         "n_train": N_TRAIN, "n_val": N_VAL, "n_test": N_TEST}, indent=2))


def configs() -> dict[str, dict]:
    """The MLP-128 configuration of each optimizer's reported runs."""
    out = {}
    for f in sorted((ROOT / "results" / "mlp128").glob("*.json")):
        cfg = json.loads(f.read_text())["config"]
        if cfg["phase"] == "fresh_seed" and cfg["seed"] == 1:
            out[cfg["optimizer"]] = cfg
    return out


def main() -> None:
    prepare()
    rows = []
    for opt, base in configs().items():
        cfg = dict(base, phase="demo", budget_base_steps=STEPS, batch=BATCH,
                   data_path=str(DATA),
                   data={"dataset": "cifar5m", "version": VERSION, "n_train": N_TRAIN,
                         "n_val": N_VAL, "n_test": N_TEST},
                   eval=dict(base["eval"], every_steps=44))
        res = train.run(cfg, OUT, device=runner._default_device())
        rows.append((res["final_val_loss"], opt, res.get("final_test_acc")))
    print(f"\n{'optimizer':<15}{'val loss':>10}{'test acc':>10}")
    for loss, opt, acc in sorted(rows):
        print(f"{LABEL.get(opt, opt):<15}{loss:>10.4f}{100 * acc:>9.1f}%")


if __name__ == "__main__":
    main()
