# Evaluating Muon Variants Across Neural Network Architectures

We compare AdamW with five Muon variants (Muon, Moonlight, MuonAll, Manifold Muon, Lion-Muon)
under one tuning procedure, on MLPs of width 128/256/512 and on a small dense and
Mixture-of-Experts (MoE) transformer, with three evaluation seeds each.

## Main result

Muon, Moonlight, MuonAll and Lion-Muon reach a lower loss than AdamW on all five models and need
1.3–2.8× less data to match it (values above 2× are extrapolated); Manifold Muon is worse than AdamW on all five. Whether the data
saving is also a **compute** saving depends on the batch size relative to the matrix sizes: on
the transformers the variants stay 1.2–1.5× faster than AdamW per FLOP, but on the MLPs at batch
256 the orthogonalization costs 2.5–10.5× the model's own computation and Muon, Moonlight and
MuonAll are slower than AdamW. On MLP-512, Muon's FLOP speedup rises from 0.21× at batch 256 to
1.33× at batch 4096. No variant is best everywhere.

![Final validation loss](figures/f1_final_loss.png)

![Speedup over AdamW per token and per FLOP](figures/f2_speedup.png)

## Method

- **Models.** *Study A:* 3-hidden-layer ReLU MLPs (width 128/256/512) on CIFAR-5m, 900k images,
  each seen once. *Study B:* a 6-layer Qwen-style transformer (d=128), dense and Mixture-of-Experts
  versions with equal active compute, on 20M FineWeb-Edu tokens.
- **Optimizers.** Muon, Moonlight, MuonAll and Lion-Muon share one Newton–Schulz implementation
  (5 iterations, fp32), so the variants differ only in their stated idea.
- **Equal tuning.** Every optimizer gets the same coordinate-descent budget over learning rate,
  weight decay and its own hyperparameters, with a fixed acceptance threshold. The winning
  configuration is rerun on 3 fresh seeds. The MoE uses a shorter recipe (12 trials over learning
  rate and weight decay). On the dense transformer the acceptance rule alone keeps AdamW at
  1e-3; the reported results use 4e-3 for AdamW and for the auxiliary group of Muon, Lion-Muon
  and Manifold Muon, against which the best speedup is 1.4× instead of 1.7×.
- **Speedup.** The AdamW data (or FLOPs) needed to reach an optimizer's final loss, divided by
  that optimizer's own, read off an AdamW budget curve.

## Reproduce

Requires Python 3.11–3.12 and [uv](https://docs.astral.sh/uv/). The result file and training log
of every run are in `results/` and `logs/`, so all figures and tables rebuild without training
and without the datasets:

```bash
uv sync
uv run python -m muonarch.figures        # figures/*.png|pdf and tables/report_numbers.md, tables/main.md
uv run python scripts/paper_tables.py    # the paper's tables as LaTeX, in tables/latex/
uv run pytest -q
```

`tables/report_numbers.md` holds the numbers of the paper's main tables and figures; the
reference-script accuracies are reproduced by `scripts/oracle_tml.py` and
`scripts/diag_ref_regime.py` (outputs not stored).

A one-minute demo runs the six optimizers on CIFAR-10 (downloaded by torchvision, 170 MB)
through the same training code:

```bash
uv run python scripts/demo.py
```

To train, fetch the data into `data/` and run a study (a run is identified by a hash of its
configuration, so finished runs are skipped):

```bash
uv run python scripts/prepare_cifar5m.py --out data/cifar5m     # 6 GB download, ~10 GB of memory
uv run hf download Paulopasso/fineweb-edu-bpe4096-45m --repo-type dataset --local-dir data/fineweb
# or tokenize FineWeb-Edu yourself: uv run python scripts/prepare_fineweb.py
uv run python -m muonarch.runner --study mlp128    # mlp128 | mlp256 | mlp512 | dense | moe
```

Follow-up experiments have their own scripts: `scripts/adamw_lr_check.py` and
`scripts/dense_aux_lr_check.py` (dense AdamW and auxiliary learning rates),
`scripts/batch_size_check.py` (MLP-512 at batch 1024 and 4096), `scripts/diag_manifold.py` and
`scripts/diag_ref_regime.py` (Manifold Muon audit). The update-geometry measurements of the
paper's Appendix G come from `scripts/geometry_probe_heads.py`, `geometry_probe_func.py` and
`geometry_probe_adam.py`. They are single forward/backward passes, not training runs; all three
need `data/fineweb`, and the first two also read the dense AdamW checkpoints under
`checkpoints/dense/`, which the `dense` study writes and git does not store.

## Run MoE on a Kaggle T4

1. Create a Kaggle notebook, select the T4 GPU accelerator, and enable Internet for dependency
   and dataset downloads. If the GitHub clone needs authentication, attach the repository ZIP to
   the notebook and extract it in `/kaggle/working`. Run the remaining commands from the
   extracted repository directory.
2. In a Bash cell, clone the branch (if using Git), install the locked environment, and verify
   that PyTorch sees the T4. The runner uses one GPU per process.

   ```bash
   cd /kaggle/working
   git clone --branch master https://github.com/paulopasso/muon-variants-282.git
   cd muon-variants-282
   python -m pip install uv
   uv sync --locked
   nvidia-smi
   uv run python -c 'import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))'
   ```
3. Download the pinned FineWeb-Edu tokens into the repository:

   ```bash
   uv run hf download Paulopasso/fineweb-edu-bpe4096-45m --repo-type dataset --local-dir data/fineweb
   ```
4. To rerun the 18 headline jobs with their saved settings, replay the completed fresh-seed
   configs into a separate run directory. Use the same repository working directory in every
   cell. The saved records report CUDA and fp32. Exact bitwise reproduction across software
   versions is hardware- and environment-dependent.

   ```bash
   uv run python - <<'PY'
   import json
   from pathlib import Path
   from muonarch import train

   repo = Path.cwd()
   output = repo / "data" / "kaggle-moe-replay"
   for path in sorted((repo / "results" / "moe").glob("*.json")):
       result = json.loads(path.read_text(encoding="utf-8"))
       config = result["config"]
       if config["phase"] == "fresh_seed" and result["status"] == "completed":
           config["data_path"] = str(repo / "data" / "fineweb")
           replay = train.run(config, output, device="cuda:0")
           if replay["status"] != "completed":
               raise RuntimeError(f"{path.name}: {replay['status']}")
   PY
   ```

   For the full tuning DAG, keep the dense donor results and use a separate output root.
   Run this from a clean branch checkout with the pinned dataset already downloaded:

   ```bash
   run_root=/kaggle/working/moe-full
   mkdir -p "$run_root/results" "$run_root/data"
   cp -r results/dense "$run_root/results/"
   ln -sfn "$PWD/data/fineweb" "$run_root/data/fineweb"
   uv run python -m muonarch.runner --study moe --root "$run_root" --device cuda:0 --status
   uv run python -m muonarch.runner --study moe --root "$run_root" --device cuda:0
   ```
5. Save the run directory as notebook output before the session ends. Restore it to resume
   from completed runs, including any checkpoints needed for the full tuning DAG.

**Hardware.** The MLP and dense-transformer runs were made on Apple-silicon laptops (PyTorch MPS
backend); the MoE study (32 GPU-hours) on NVIDIA T4 GPUs. Budgets are fixed in steps, tokens and
FLOPs, never in wall-clock time. The MoE study is complete: tuning plus three seeds for all six
optimizers. The runner picks CUDA, then MPS, then CPU; pass `--device cuda|mps|cpu` to
`muonarch.runner` to choose (e.g. `uv run python -m muonarch.runner --study moe --device cuda`).

**Internal references.** Some docstrings cite `PLAN.md`, `DEVIATIONS.md` or `design.md`. These
were the team's planning notes and are not part of the repository; the paper's Section 4 and
Appendices A-C are the authoritative description of the protocol.
