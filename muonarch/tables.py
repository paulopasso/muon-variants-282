"""Every number the report quotes, computed from the result files.

``write_all(root, outdir)`` writes ``tables/report_numbers.md`` (one section
per table or quoted number of the report) and ``tables/main.md``. It reads ``results/`` and ``logs/`` only: no
training, no datasets. ``python -m muonarch.figures`` calls it after the
figures, so one command rebuilds every figure and table.

All sections use ``analysis.headline_view`` (MLP FLOP count of the paper, dense
baseline at 4e-3) unless they say "protocol-selected".
"""

from __future__ import annotations

import json
import math
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from muonarch import analysis as an

ORDER = an.TABLE_ORDER
LABEL = an.OPTIMIZER_LABEL
STUDIES = an.STUDIES
BATCH_DIR = Path("logs") / "diagnostics" / "batch_size"


def _md(headers: list[str], rows: list[list]) -> list[str]:
    out = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return out + [""]


def _gm(mat) -> float:
    m = np.asarray(mat, dtype=float).ravel()
    m = m[np.isfinite(m) & (m > 0)]
    return float(np.exp(np.log(m).mean())) if m.size else math.nan


def _present(df: pd.DataFrame, study: str) -> list[str]:
    return [o for o in ORDER if not an._fresh(df, study, o).empty]


# ---------------------------------------------------------------------------
# Sections

def final_losses(df: pd.DataFrame) -> list[str]:
    lines = ["## Final validation loss (mean ± std over the 3 fresh seeds)", ""]
    rows = []
    for opt in ORDER:
        row = [LABEL[opt]]
        for st in STUDIES:
            fr = an._fresh(df, st, opt)
            v = fr["final_val_loss"].to_numpy(dtype=float)
            row.append(f"{v.mean():.3f} ± {v.std(ddof=1):.3f}" if v.size > 1 else "—")
        rows.append(row)
    lines += _md(["optimizer", *STUDIES], rows)
    lines += ["Best per model and whether the seed rule separates it from the runner-up:", ""]
    rows = []
    for st in STUDIES:
        means = {o: float(an._fresh(df, st, o)["final_val_loss"].mean())
                 for o in _present(df, st)}
        order = sorted(means, key=means.get)
        if len(order) < 2:
            continue
        d, stds = an._paired_vs(df, st, order[1], order[0])
        rows.append([st, LABEL[order[0]], LABEL[order[1]], f"{d.mean():+.4f}",
                     f"{2 * max(stds):.4f}", "yes" if an.seed_rule(d, stds) else "no",
                     " > ".join(LABEL[o] for o in order)])
    lines += _md(["model", "best", "runner-up", "gap", "2 x std", "separated",
                  "order (best first)"], rows)
    return lines


def gaps_to_adamw(df: pd.DataFrame) -> list[str]:
    lines = ["## Gap to AdamW (variant minus AdamW, paired by seed)", ""]
    rows = []
    for st in STUDIES:
        for opt in _present(df, st):
            if opt == "adamw":
                continue
            d, stds = an._paired_vs(df, st, opt, "adamw")
            rows.append([st, LABEL[opt], f"{d.mean():+.4f}",
                         ", ".join(f"{x:+.4f}" for x in d), f"{2 * max(stds):.4f}",
                         "yes" if an.seed_rule(d, stds) else "no"])
    return lines + _md(["model", "optimizer", "mean gap", "by seed", "2 x std",
                        "separated"], rows)


def variant_pairs(df: pd.DataFrame) -> list[str]:
    lines = ["## Variant against variant (a minus b, paired by seed)", ""]
    rows = []
    pairs = [("muonall", "muon"), ("moonlight", "muon"), ("lionmuon", "muon"),
             ("moonlight", "muonall")]
    for st in STUDIES:
        for a, b in pairs:
            p = an._paired_vs(df, st, a, b)
            if p is None:
                continue
            d, stds = p
            rows.append([st, f"{LABEL[a]} − {LABEL[b]}", f"{d.mean():+.4f}",
                         f"{2 * max(stds):.4f}", "yes" if an.seed_rule(d, stds) else "no"])
    return lines + _md(["model", "pair", "mean", "2 x std", "separated"], rows)


def speedups(df: pd.DataFrame) -> list[str]:
    lines = ["## Speedup over AdamW (geometric mean and range over 3 curve seeds x 3 run seeds)",
             "", "† some cell lies beyond the largest AdamW budget (2x): extrapolated.", ""]
    rows = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for st in STUDIES:
            tok, fl = an.token_speedup_range(st, df), an.flop_speedup_range(st, df)
            ex = an.speedup_extrapolation(st, df)
            for opt in [o for o in ORDER if o in tok.index]:
                mark = "†" if bool(ex.loc[opt, "extrapolated"]) else ""
                rows.append([
                    st, LABEL[opt],
                    f"{_gm(tok.loc[opt, 'matrix']):.2f}{mark}",
                    f"{tok.loc[opt, 'speedup_min']:.2f}–{tok.loc[opt, 'speedup_max']:.2f}",
                    f"{_gm(fl.loc[opt, 'matrix']):.3f}{mark}",
                    f"{fl.loc[opt, 'speedup_min']:.3f}–{fl.loc[opt, 'speedup_max']:.3f}"])
    return lines + _md(["model", "optimizer", "token", "token range", "FLOP",
                        "FLOP range"], rows)


def beats_adamw_2x(df: pd.DataFrame) -> list[str]:
    """Measured, no curve fit: does the variant at 1x reach a lower loss than
    AdamW at 2x the data?"""
    lines = ["## Variant at 1x against AdamW at 2x the data (measured, no fit)", "",
             "Pairs (variant seed, AdamW seed) out of 9 in which the variant's 1x loss "
             "is below AdamW's 2x loss.", ""]
    rows = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for st in STUDIES:
            seeds = an._curve_seeds(st, df)
            if not seeds:
                continue
            d1 = an._unit_size(an._fresh(df, st, "adamw"))
            two = [max(an.curve_points(st, s, df))[1] for s in seeds]
            assert all(abs(max(an.curve_points(st, s, df))[0] / d1 - 2) < 1e-6 for s in seeds)
            for opt in _present(df, st):
                if opt == "adamw":
                    continue
                v = an._fresh(df, st, opt)["final_val_loss"].to_numpy(dtype=float)
                wins = int(sum(x < y for x in v for y in two))
                rows.append([st, LABEL[opt], f"{wins}/{len(v) * len(two)}",
                             f"{v.mean():.4f}", f"{np.mean(two):.4f}"])
    return lines + _md(["model", "optimizer", "pairs won", "variant 1x mean",
                        "AdamW 2x mean"], rows)


def overhead(df: pd.DataFrame) -> list[str]:
    lines = ["## Optimizer FLOPs as a multiple of the model's forward+backward FLOPs", ""]
    rows = []
    for opt in ORDER:
        row = [LABEL[opt]]
        for st in STUDIES:
            fr = an._fresh(df, st, opt)
            r = (fr["flops_optimizer"] / fr["flops_model"]).dropna()
            row.append(f"{r.mean():.3f}" if len(r) else "—")
        rows.append(row)
    return lines + _md(["optimizer", *STUDIES], rows)


def dense_vs_moe(df: pd.DataFrame) -> list[str]:
    lines = ["## Dense-versus-MoE test (H4)", "",
             "Per seed: (variant − AdamW on MoE) − (variant − AdamW on dense). "
             "Detected iff |mean| > 2 x std of the three differences.", ""]
    t = an.h3_interaction(df)
    rows = [[LABEL[o], f"{t.loc[o, 'mean_gap_diff']:+.4f}", f"{t.loc[o, 'std_gap_diff']:.4f}",
             "yes" if t.loc[o, "real"] else "no"] for o in ORDER if o in t.index]
    return lines + _md(["optimizer", "mean", "std", "detected"], rows)


def dense_baseline(raw: pd.DataFrame) -> list[str]:
    lines = ["## Dense baseline and auxiliary learning rates", "",
             "AdamW at each learning rate (fresh seeds 1-3, 1x budget); gain = "
             "loss at 1e-3 minus loss at this rate, paired by seed.", ""]
    chk = an.adamw_lr_check(raw, "dense")
    rows = []
    for _, r in chk.iterrows():
        v = [r["losses"][s] for s in sorted(r["losses"])]
        rows.append([f"{r['lr']:g}", ", ".join(f"{x:.4f}" for x in v),
                     f"{np.mean(v):.4f} ± {np.std(v, ddof=1):.4f}",
                     "" if r["gain"] is None else f"{r['gain_mean']:+.4f}",
                     "" if r["gain"] is None else ("yes" if r["real"] else "no")])
    lines += _md(["AdamW lr", "loss by seed", "mean ± std", "gain", "separated"], rows)
    lines += ["Variants whose auxiliary AdamW group uses AdamW's learning rate: "
              "protocol-selected (auxiliary lr 1e-3) against the rerun (4e-3); "
              "difference = rerun minus protocol, paired by seed.", ""]
    rows = []
    for opt in an.AUX_ADAMW_OPTIMIZERS:
        old = an._loss_by_seed(raw, "dense", opt)
        new = raw[(raw["study"] == "dense") & (raw["optimizer"] == opt)
                  & (raw["phase"] == an.AUX_LR_CHECK_PHASE) & (raw["status"] == "completed")]
        new = {int(s): float(l) for s, l in zip(new["seed"], new["final_val_loss"])}
        seeds = sorted(set(old) & set(new))
        if not seeds:
            rows.append([LABEL[opt], f"{np.mean(list(old.values())):.4f}", "not run", "", ""])
            continue
        a = np.array([old[s] for s in seeds])
        b = np.array([new[s] for s in seeds])
        d = b - a
        sep = an.seed_rule(d, (a.std(ddof=1), b.std(ddof=1))) if len(seeds) > 1 else False
        rows.append([LABEL[opt], f"{a.mean():.4f} ± {a.std(ddof=1):.4f}",
                     f"{b.mean():.4f} ± {b.std(ddof=1):.4f}", f"{d.mean():+.4f}",
                     "yes" if sep else "no"])
    lines += _md(["optimizer", "aux lr 1e-3", "aux lr 4e-3", "difference", "separated"], rows)
    lines += ["Speedups on dense against each AdamW baseline (variant runs: protocol-selected):", ""]
    sp = an.adamw_lr_check_speedups(an.fix_mlp_input_flops(raw), "dense")
    rows = [[r["baseline"], LABEL[r["optimizer"]],
             f"{r['token_min']:.2f}–{r['token_max']:.2f}",
             f"{r['flop_min']:.2f}–{r['flop_max']:.2f}"] for _, r in sp.iterrows()]
    return lines + _md(["AdamW baseline", "optimizer", "token", "FLOP"], rows)


def _configs(root: Path, study: str) -> dict[str, dict]:
    out = {}
    for f in sorted((root / "results" / study).glob("*.json")):
        d = json.loads(f.read_text())
        c = d["config"]
        if c["phase"] == "fresh_seed" and c["seed"] == 1 and d["status"] == "completed":
            out[c["optimizer"]] = c
    return out


def hyperparameters(root: Path, df: pd.DataFrame) -> list[str]:
    lines = ["## Selected hyperparameters (the fresh-seed configurations)", "",
             "Dense: AdamW's learning rate and the auxiliary learning rate are the "
             "tuned 4e-3 wherever the headline view uses those runs.", ""]
    rows = []
    for st in STUDIES:
        cfgs = _configs(root, st)
        for opt in ORDER:
            c = cfgs.get(opt)
            if c is None:
                continue
            fr = an._fresh(df, st, opt)
            lr = float(fr["lr"].iloc[0])
            aux = fr["adamw_group_lr"].iloc[0] if "adamw_group_lr" in fr else None
            lm = c.get("lionmuon") or {}
            mf = c.get("manifold") or {}
            rows.append([
                st, LABEL[opt], f"{lr:g}",
                "—" if c.get("wd") is None else f"{c['wd']:g}",
                "—" if opt in ("adamw", "lionmuon") or c.get("momentum") is None
                else f"{c['momentum']:g}",
                str(tuple(c.get("adamw_betas") or ())) or "—",
                "off" if c.get("grad_clip") is None else f"{c['grad_clip']:g}",
                f"{lm['alpha']:g} / {lm['beta2']:g}" if lm else "—",
                "—" if aux is None or pd.isna(aux) else f"{aux:g} / {c.get('adamw_group_wd', float('nan')):g}",
                f"{mf.get('dual_cap')}" if mf else "—"])
    return lines + _md(["model", "optimizer", "lr", "wd", "momentum", "AdamW betas",
                        "clip", "alpha / beta2", "aux lr / wd", "dual cap"], rows)


def sensitivity(df: pd.DataFrame) -> list[str]:
    lines = ["## Learning-rate range and failed runs", "",
             "Range: number of factor-2 steps around the selected learning rate "
             "whose loss stays within 1% (MLP) or 0.02 (transformer) of the best; "
             "— when no sweep exists at the selected configuration. Failed: "
             "share of the optimizer's tuning runs that were non-finite or "
             "ended more than 0.5 above its best.", ""]
    rows = []
    for st in STUDIES:
        for opt in _present(df, st):
            tol = 0.01 if st in an.STUDY_A else 0.02
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                has = an.has_accepted_lr_sweep(df, st, opt)
                w = an.lr_basin_width(st, opt, df, tol) if has else None
            rows.append([st, LABEL[opt], "—" if w is None else f"{w:g}",
                         f"{100 * an.divergence_rate(st, opt, df):.1f}%"])
    return lines + _md(["model", "optimizer", "lr range", "failed runs"], rows)


def mlp_generalization(df: pd.DataFrame) -> list[str]:
    lines = ["## MLP: train-validation gap and test accuracy (fresh seeds)", "",
             "Gap = mean training loss over the last evaluation window (176 steps, "
             "during which the model still improves) minus the final validation "
             "loss. Positive: no sign of overfitting in one pass over the data.", ""]
    rows = []
    for st in an.STUDY_A:
        for opt in _present(df, st):
            fr = an._fresh(df, st, opt)
            rows.append([st, LABEL[opt], f"{fr['train_val_gap'].mean():+.4f}",
                         f"{100 * fr['final_test_acc'].mean():.2f}%"])
    return lines + _md(["model", "optimizer", "train − val", "test accuracy"], rows)


def routing(logs: pd.DataFrame | None, df: pd.DataFrame) -> list[str]:
    lines = ["## MoE routing balance at the end of training", "",
             "From the router logits of all six layers on a fixed batch, pooled: "
             "entropy of the expert token shares (uniform over 16 experts = "
             f"{math.log(16):.4f}) and the smallest and largest share (uniform = "
             "0.0625). Mean over the 3 fresh seeds.", ""]
    ev = an._fresh_logs(logs, "eval", df)
    if ev.empty or "expert_entropy" not in ev.columns:
        return lines + ["No MoE logs.", ""]
    ev = ev[(ev["study"] == "moe") & ev["expert_entropy"].notna()]
    rows = []
    for opt in ORDER:
        g = ev[ev["optimizer"] == opt]
        if g.empty:
            continue
        last = g.sort_values("step").groupby("hash").tail(1)
        rows.append([LABEL[opt], f"{last['expert_entropy'].mean():.4f}",
                     f"{pd.to_numeric(last['expert_share_min']).mean():.4f}",
                     f"{pd.to_numeric(last['expert_share_max']).mean():.4f}",
                     f"{pd.to_numeric(g['expert_share_min']).min():.4f}",
                     f"{pd.to_numeric(g['expert_share_max']).max():.4f}"])
    return lines + _md(["optimizer", "entropy", "min share", "max share",
                        "min share (any eval)", "max share (any eval)"], rows)


def batch_size_rows(root: Path, df: pd.DataFrame) -> pd.DataFrame:
    """MLP-512, AdamW against Muon, per batch size: selected learning rates,
    losses, token and FLOP speedup, and the optimizer's FLOP overhead."""
    frames = {256: df[df["study"] == "mlp512"]}
    for d in sorted((root / BATCH_DIR).glob("b*")):
        if (d / "results").is_dir():
            frames[int(d.name[1:])] = an.fix_mlp_input_flops(an.load_results(d))
    recs = []
    for b, f in sorted(frames.items()):
        if an._fresh(f, "mlp512", "muon").empty or not an._curve_seeds("mlp512", f):
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            tok = an.token_speedup_range("mlp512", f)
            fl = an.flop_speedup_range("mlp512", f)
            ex = an.speedup_extrapolation("mlp512", f)
        a, m = an._fresh(f, "mlp512", "adamw"), an._fresh(f, "mlp512", "muon")
        recs.append({
            "batch": b, "steps": int(a["budget_base_steps"].iloc[0]),
            "adamw_lr": float(a["lr"].iloc[0]), "muon_lr": float(m["lr"].iloc[0]),
            "adamw_loss": float(a["final_val_loss"].mean()),
            "adamw_std": float(a["final_val_loss"].std(ddof=1)),
            "muon_loss": float(m["final_val_loss"].mean()),
            "muon_std": float(m["final_val_loss"].std(ddof=1)),
            "overhead": float((m["flops_optimizer"] / m["flops_model"]).mean()),
            "tok": _gm(tok.loc["muon", "matrix"]),
            "tok_lo": float(tok.loc["muon", "speedup_min"]),
            "tok_hi": float(tok.loc["muon", "speedup_max"]),
            "flop": _gm(fl.loc["muon", "matrix"]),
            "flop_lo": float(fl.loc["muon", "speedup_min"]),
            "flop_hi": float(fl.loc["muon", "speedup_max"]),
            "extrapolated": bool(ex.loc["muon", "extrapolated"]),
        })
    return pd.DataFrame(recs)


def batch_size(root: Path, df: pd.DataFrame) -> list[str]:
    lines = ["## Batch-size check: MLP-512, AdamW against Muon", "",
             "Same data budget (901,120 images) at every batch size; learning rate "
             "re-tuned on seed 0 at batch 1024 and 4096, 3 fresh seeds. Overhead = "
             "Muon's optimizer FLOPs / model FLOPs.", ""]
    t = batch_size_rows(root, df)
    if t.empty:
        return lines + ["Not run.", ""]
    rows = [[r["batch"], r["steps"], f"{r['adamw_lr']:g}", f"{r['muon_lr']:g}",
             f"{r['adamw_loss']:.4f} ± {r['adamw_std']:.4f}",
             f"{r['muon_loss']:.4f} ± {r['muon_std']:.4f}",
             f"{r['tok']:.2f} ({r['tok_lo']:.2f}–{r['tok_hi']:.2f})"
             + ("†" if r["extrapolated"] else ""),
             f"{r['overhead']:.2f}",
             f"{r['flop']:.2f} ({r['flop_lo']:.2f}–{r['flop_hi']:.2f})"
             + ("†" if r["extrapolated"] else "")] for _, r in t.iterrows()]
    return lines + _md(["batch", "steps", "AdamW lr", "Muon lr", "AdamW loss",
                        "Muon loss", "token speedup", "overhead", "FLOP speedup"], rows)


def run_counts(raw: pd.DataFrame) -> list[str]:
    lines = ["## Runs and wall-clock time", ""]
    rows = []
    for st in STUDIES:
        r = raw[(raw["study"] == st) & (raw["phase"] != "smoke")]
        rows.append([st, len(r), f"{r['wall_clock_s'].sum() / 3600:.1f}",
                     ", ".join(f"{k}: {v}" for k, v in r["device"].value_counts().items())])
    tot = raw[raw["phase"] != "smoke"]
    rows.append(["all", len(tot), f"{tot['wall_clock_s'].sum() / 3600:.1f}", ""])
    lines += _md(["model", "runs (no smoke)", "hours", "device"], rows)
    lines += ["Runs per phase:", ""]
    tab = (raw[raw["phase"] != "smoke"].groupby(["phase", "study"]).size()
           .unstack("study").reindex(columns=list(STUDIES)).fillna(0).astype(int))
    lines += _md(["phase", *STUDIES], [[p, *tab.loc[p].tolist()] for p in tab.index])
    med = (raw[raw["phase"] == "fresh_seed"].groupby(["study", "optimizer"])["wall_clock_s"]
           .median().unstack("study").reindex(index=list(ORDER), columns=list(STUDIES)))
    lines += ["Median wall-clock seconds of a fresh-seed run:", ""]
    lines += _md(["optimizer", *STUDIES],
                 [[LABEL[o], *[f"{med.loc[o, s]:.0f}" for s in STUDIES]] for o in ORDER])
    return lines


# ---------------------------------------------------------------------------

def report(root: Path | str) -> str:
    root = Path(root)
    raw = an.load_results(root)
    df = an.headline_view(raw)
    logs = an.headline_logs(an.load_logs(root), df)
    lines = ["# Numbers quoted in the report", "",
             "Generated by `python -m muonarch.tables` (also run by "
             "`python -m muonarch.figures`). Headline view: MLP FLOPs without the "
             "first layer's input gradient; dense AdamW at learning rate "
             f"{an.DENSE_ADAMW_LR:g} and, where rerun, the auxiliary learning rate "
             "of Muon, Lion-Muon and Manifold Muon at the same value.", ""]
    for part in (final_losses(df), gaps_to_adamw(df), variant_pairs(df), speedups(df),
                 beats_adamw_2x(df), overhead(df), dense_vs_moe(df), dense_baseline(raw),
                 hyperparameters(root, df), sensitivity(df), mlp_generalization(df),
                 routing(logs, df), batch_size(root, df), run_counts(raw)):
        lines += part
    return "\n".join(lines)


def write_all(root: Path | str, outdir: Path | str | None = None) -> list[Path]:
    root = Path(root)
    outdir = Path(outdir) if outdir is not None else root / "tables"
    outdir.mkdir(parents=True, exist_ok=True)
    out = outdir / "report_numbers.md"
    out.write_text(report(root), encoding="utf-8")
    df = an.headline_view(an.load_results(root))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        main = an.main_table(df, outdir)
    return [out, main]


def main(argv: list[str] | None = None) -> int:
    import sys
    argv = list(sys.argv[1:] if argv is None else argv)
    root = Path(argv[0]) if argv else Path(".")
    for p in write_all(root, Path(argv[1]) if len(argv) > 1 else None):
        print(f"wrote {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
