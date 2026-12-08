"""Dense auxiliary-learning-rate check.

Muon, Lion-Muon and Manifold Muon train their auxiliary group (embedding,
normalization gains) with AdamW at the learning rate AdamW selected in the
same study. On the dense transformer that value (1e-3) turned out to be too
low (scripts/adamw_lr_check.py). This script reruns the three variants'
fresh-seed configurations with the auxiliary learning rate set to the
corrected AdamW value (4e-3), everything else unchanged, under the phase
name "aux_lr_check" (never read by the headline analysis).

    caffeinate -i uv run python scripts/dense_aux_lr_check.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from muonarch import runner, train  # noqa: E402

STUDY = "dense"
AUX_LR = 4e-3
OPTIMIZERS = ("muon", "lionmuon", "manifold")


def configs(root: Path = ROOT) -> list[dict]:
    out = []
    for f in sorted((root / "results" / STUDY).glob("*.json")):
        cfg = json.loads(f.read_text())["config"]
        if (cfg["phase"] == "fresh_seed" and cfg["optimizer"] in OPTIMIZERS
                and cfg["budget_multiplier"] == 1.0):
            new = dict(cfg)
            new["phase"] = "aux_lr_check"
            new["adamw_group_lr"] = AUX_LR
            out.append(new)
    out.sort(key=lambda c: (OPTIMIZERS.index(c["optimizer"]), c["seed"]))
    return out


def main(root: Path = ROOT) -> None:
    for cfg in configs(root):
        tag = f"{cfg['optimizer']} seed {cfg['seed']}"
        if runner.result_valid(root, cfg):
            print(f"done     {tag}")
            continue
        print(f"running  {tag}", flush=True)
        train.run(cfg, root, device=runner._default_device())


if __name__ == "__main__":
    main()
