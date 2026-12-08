"""Batch-size check on MLP-512: AdamW and Muon at batch 1024 and 4096.

Newton-Schulz costs the same per step whatever the batch size, while the
forward and backward passes scale with it, so the batch size sets the
optimizer's share of the computation. The main study uses batch 256. This
script repeats the MLP-512 comparison of AdamW and Muon at batch 1024 and
4096 with the SAME data budget (901,120 images; 880 and 220 steps):

  1. learning-rate sweep on seed 0 (six values, a factor of 2 apart, with the
     main study's edge rule: up to two more values if the best is at an
     edge); every other hyperparameter keeps its batch-256 value. AdamW
     first; Muon's auxiliary AdamW group then uses AdamW's selected rate.
  2. the selected configuration on fresh seeds 1-3.
  3. an AdamW budget curve per seed (1/8, 1/4, 1/2, 1 and 2 times the
     budget), as in the main study, for the token and FLOP speedups.

Outputs go to logs/diagnostics/batch_size/b<batch>/ (own results/, logs/ and
checkpoints/), so the headline analysis never reads them.

    caffeinate -i uv run python scripts/batch_size_check.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from muonarch import runner, train  # noqa: E402
from muonarch.schedule import CHECKPOINT_FRACTIONS, checkpoint_step  # noqa: E402

STUDY = "mlp512"
BATCHES = (1024, 4096)
IMAGES = 3520 * 256                      # the main study's 1x budget
OUT = ROOT / "logs" / "diagnostics" / "batch_size"
SEEDS = (1, 2, 3)
LR_GRID = {"adamw": [2.5e-4 * 2**k for k in range(6)],
           "muon": [2.5e-3 * 2**k for k in range(6)]}
MAX_EDGE = 2


def base_configs() -> dict[str, dict]:
    out = {}
    for f in sorted((ROOT / "results" / STUDY).glob("*.json")):
        cfg = json.loads(f.read_text())["config"]
        if (cfg["phase"] == "fresh_seed" and cfg["seed"] == 1
                and cfg["optimizer"] in LR_GRID):
            out[cfg["optimizer"]] = cfg
    return out


def run(cfg: dict, root: Path) -> dict:
    cfg = dict(cfg, data_path=str(ROOT / "data" / "cifar5m"))
    if not runner.result_valid(root, cfg):
        print(f"running  b{cfg['batch']} {cfg['optimizer']} {cfg['phase']} "
              f"lr={cfg['lr']:g} seed={cfg['seed']} x{cfg['budget_multiplier']}",
              flush=True)
    return train.run(cfg, root, device=runner._default_device())


def loss(res: dict) -> float:
    v = res.get("final_val_loss")
    return float("inf") if res["status"] != "completed" or v is None else float(v)


def sweep(base: dict, root: Path) -> float:
    """Seed-0 learning-rate sweep with the edge rule; returns the best lr."""
    grid = list(LR_GRID[base["optimizer"]])
    losses = {lr: loss(run(dict(base, phase="cd", seed=0, lr=lr), root)) for lr in grid}
    for _ in range(MAX_EDGE):
        best = min(losses, key=losses.get)
        lrs = sorted(losses)
        if best == lrs[0]:
            new = best / 2
        elif best == lrs[-1]:
            new = best * 2
        else:
            break
        losses[new] = loss(run(dict(base, phase="cd", seed=0, lr=new), root))
    return min(losses, key=losses.get)


def main() -> None:
    bases = base_configs()
    for batch in BATCHES:
        root = OUT / f"b{batch}"
        steps = IMAGES // batch
        common = dict(batch=batch, budget_base_steps=steps)
        adamw = dict(bases["adamw"], **common)
        adamw["lr"] = sweep(adamw, root)
        muon = dict(bases["muon"], **common,
                    adamw_group_lr=adamw["lr"], adamw_group_wd=adamw["wd"])
        muon["lr"] = sweep(muon, root)
        print(f"b{batch}: selected lr adamw {adamw['lr']:g}, muon {muon['lr']:g}",
              flush=True)
        for s in SEEDS:
            run(dict(adamw, phase="fresh_seed", seed=s), root)
            run(dict(muon, phase="fresh_seed", seed=s), root)
            const = dict(adamw, phase="budget_constant", seed=s, budget_multiplier=2.0)
            run(const, root)
            parent = runner.config_hash(const)
            for m in CHECKPOINT_FRACTIONS:
                run(dict(const, phase="budget_branch", budget_multiplier=m,
                         branch={"parent_hash": parent,
                                 "checkpoint_step": checkpoint_step(steps, m)}), root)


if __name__ == "__main__":
    main()
