"""LaTeX source of the paper's tables, computed from the result files.

    uv run python scripts/paper_tables.py [outdir]     (default: tables/latex)

Writes one ``<name>.tex`` per table. The same numbers, in Markdown, are in
``tables/report_numbers.md`` (``python -m muonarch.tables``). Reads
``results/`` and ``logs/`` only.
"""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from muonarch import analysis as an  # noqa: E402
from muonarch import tables as tb  # noqa: E402

ORDER = an.TABLE_ORDER
LABEL = an.OPTIMIZER_LABEL
STUDIES = an.STUDIES
NAME = {"mlp128": "MLP-128", "mlp256": "MLP-256", "mlp512": "MLP-512",
        "dense": "Dense", "moe": "MoE"}
VARIANTS = [o for o in ORDER if o != "adamw"]


def sci(x: float) -> str:
    """0.004 -> 4e-3, 0.003125 -> 3.125e-3, 0.0176777 -> 1.768e-2 (4 significant digits)."""
    if x == 0:
        return "0"
    e = int(np.floor(np.log10(abs(x))))
    m = float(f"{x / 10 ** e:.4g}")
    if m >= 10:
        m, e = m / 10, e + 1
    return f"{m:g}e{e}"


def pm(v) -> str:
    v = np.asarray(v, dtype=float)
    return f"{v.mean():.3f} \\pm {v.std(ddof=1):.3f}"


def loss(df, st, opt):
    return an._fresh(df, st, opt).sort_values("seed")["final_val_loss"].to_numpy(dtype=float)


def swap_aux(df: pd.DataFrame, raw: pd.DataFrame, lr: float = an.DENSE_ADAMW_LR) -> pd.DataFrame:
    """``df`` with the dense fresh-seed runs of the auxiliary-AdamW variants
    replaced by their reruns at auxiliary learning rate ``lr``."""
    out = df
    for opt in an.AUX_ADAMW_OPTIMIZERS:
        if not an.aux_lr_check_complete(raw, opt, "dense", lr):
            continue
        alt = raw[(raw["study"] == "dense") & (raw["optimizer"] == opt)
                  & (raw["phase"] == an.AUX_LR_CHECK_PHASE)
                  & (raw["status"] == "completed")].copy()
        alt["phase"] = "fresh_seed"
        drop = (out["study"] == "dense") & (out["optimizer"] == opt) & (out["phase"] == "fresh_seed")
        out = pd.concat([out[~drop], alt], ignore_index=True)
    return out


def results_table(df) -> str:
    best = {}
    for st in STUDIES:
        means = {o: loss(df, st, o).mean() for o in ORDER}
        order = sorted(means, key=means.get)
        d, stds = an._paired_vs(df, st, order[1], order[0])
        best[st] = order[0] if an.seed_rule(d, stds) else None
    rows = []
    for opt in ORDER:
        cells = []
        for st in STUDIES:
            c = pm(loss(df, st, opt))
            cells.append(f"$\\mathbf{{{c}}}$" if best[st] == opt else f"${c}$")
        rows.append(f"    {LABEL[opt]:<14}& " + " & ".join(cells) + " \\\\")
    return "\n".join(rows)


def speedup_table(df) -> str:
    out = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for st in STUDIES:
            tok, fl = an.token_speedup_range(st, df), an.flop_speedup_range(st, df)
            ex = an.speedup_extrapolation(st, df)
            seeds = an._curve_seeds(st, df)
            two = [max(an.curve_points(st, s, df))[1] for s in seeds]
            out.append(f"    \\multicolumn{{6}}{{@{{}}l}}{{\\emph{{{NAME[st]}}}}} \\\\")
            for opt in VARIANTS:
                fr = an._fresh(df, st, opt)
                r = float((fr["flops_optimizer"] / fr["flops_model"]).mean())
                v = loss(df, st, opt)
                wins = int(sum(x < y for x in v for y in two))
                d, stds = an._paired_vs(df, st, opt, "adamw")
                sep = "yes" if an.seed_rule(d, stds) else "no"
                mark = "$^\\dagger$" if bool(ex.loc[opt, "extrapolated"]) else ""
                t = f"{tb._gm(tok.loc[opt, 'matrix']):.2f} ({tok.loc[opt, 'speedup_min']:.2f}--{tok.loc[opt, 'speedup_max']:.2f}){mark}"
                dec = 3 if tb._gm(fl.loc[opt, "matrix"]) < 0.1 else 2
                f = (f"{tb._gm(fl.loc[opt, 'matrix']):.{dec}f} ({fl.loc[opt, 'speedup_min']:.{dec}f}--"
                     f"{fl.loc[opt, 'speedup_max']:.{dec}f}){mark}")
                out.append(f"    {LABEL[opt]} & ${d.mean():+.3f}$ ({sep}) & {t} & {(f'{r:.3f}' if r < 0.1 else f'{r:.2f}')} & {f} & {wins}/{len(v) * len(two)} \\\\")
            if st != STUDIES[-1]:
                out.append("    \\addlinespace")
    return "\n".join(out)


def hparam_table() -> str:
    out = []
    for st in STUDIES:
        cfgs = tb._configs(ROOT, st)
        out.append(f"    \\multicolumn{{7}}{{@{{}}l}}{{\\emph{{{NAME[st]}}}}} \\\\")
        for opt in ORDER:
            c = dict(cfgs[opt])
            lr, wd = c["lr"], c.get("wd")
            aux_lr, aux_wd = c.get("adamw_group_lr"), c.get("adamw_group_wd")
            if st == "dense" and opt == "adamw":
                lr = an.DENSE_ADAMW_LR
            if st == "dense" and opt in an.AUX_ADAMW_OPTIMIZERS:
                aux_lr = an.DENSE_ADAMW_LR
            mom = c.get("momentum")
            lm = c.get("lionmuon") or {}
            alpha = lm.get("alpha", c.get("alpha"))
            b2 = lm.get("beta2", c.get("beta2")) if opt == "lionmuon" else None
            aux = "--"
            if opt in an.AUX_ADAMW_OPTIMIZERS and aux_lr is not None:
                aux = f"{sci(aux_lr)} / {aux_wd:g}"
            elif opt == "moonlight":
                aux = "as matrices"
            out.append("    " + " & ".join([
                LABEL[opt], sci(lr), "--" if wd is None else f"{wd:g}",
                "--" if mom is None or opt in ("adamw", "lionmuon") else f"{mom:g}",
                "--" if opt != "lionmuon" else f"{alpha:g}",
                "--" if opt != "lionmuon" else f"{b2:g}", aux]) + " \\\\")
        if st != STUDIES[-1]:
            out.append("    \\addlinespace")
    return "\n".join(out)


def baseline_tables(raw) -> dict[str, str]:
    fixed = an.fix_mlp_input_flops(raw)
    chk = an.adamw_lr_check(raw, "dense")
    a = []
    for _, r in chk.iterrows():
        v = [r["losses"][s] for s in sorted(r["losses"])]
        gain = "--" if r["gain"] is None else f"${r['gain_mean']:+.3f}$ ({'yes' if r['real'] else 'no'})"
        a.append(f"    AdamW, lr {sci(r['lr'])} & " + " & ".join(f"{x:.3f}" for x in v)
                 + f" & ${pm(v)}$ & {gain} \\\\")
    for opt in an.AUX_ADAMW_OPTIMIZERS:
        old = an._loss_by_seed(raw, "dense", opt)
        new = raw[(raw["study"] == "dense") & (raw["optimizer"] == opt)
                  & (raw["phase"] == an.AUX_LR_CHECK_PHASE) & (raw["status"] == "completed")]
        new = {int(s): float(l) for s, l in zip(new["seed"], new["final_val_loss"])}
        seeds = sorted(set(old) & set(new))
        o = np.array([old[s] for s in seeds])
        n = np.array([new[s] for s in seeds])
        sep = an.seed_rule(o - n, (o.std(ddof=1), n.std(ddof=1)))
        a.append("    \\addlinespace" if opt == an.AUX_ADAMW_OPTIMIZERS[0] else "")
        a.append(f"    {LABEL[opt]}, auxiliary lr 1e-3 & " + " & ".join(f"{x:.3f}" for x in o)
                 + f" & ${pm(o)}$ & -- \\\\")
        a.append(f"    {LABEL[opt]}, auxiliary lr 4e-3 & " + " & ".join(f"{x:.3f}" for x in n)
                 + f" & ${pm(n)}$ & ${(o - n).mean():+.3f}$ ({'yes' if sep else 'no'}) \\\\")
    # speedups and H4 against each baseline, for both variant configurations
    frames = {"1e-3": fixed}
    for lr in an.adamw_lr_check_lrs(raw, "dense"):
        if an._lr_check_curve_complete(raw, "dense", lr):
            frames[sci(lr)] = an.adamw_lr_check_baseline(fixed, "dense", lr)
    b = []
    for opt in VARIANTS:
        for label, sw in (("protocol", False), ("aux 4e-3", True)):
            if sw and opt not in an.AUX_ADAMW_OPTIMIZERS:
                continue
            cells = []
            for name in ("1e-3", "2e-3", "4e-3"):
                d = swap_aux(frames[name], raw) if sw else frames[name]
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    tok = an.token_speedup_range("dense", d)
                p, stds = an._paired_vs(d, "dense", opt, "adamw")
                cells.append(f"${p.mean():+.3f}$" + ("" if an.seed_rule(p, stds) else "$^\\circ$"))
                cells.append(f"{tb._gm(tok.loc[opt, 'matrix']):.2f} ({tok.loc[opt, 'speedup_min']:.2f}--{tok.loc[opt, 'speedup_max']:.2f})")
            aux = {"protocol": "1e-3" if opt in an.AUX_ADAMW_OPTIMIZERS else "--",
                   "aux 4e-3": "4e-3"}[label]
            b.append(f"    {LABEL[opt]} & {aux} & " + " & ".join(cells) + " \\\\")
    return {"tab_baseline_runs": "\n".join(x for x in a if x),
            "tab_baseline_effect": "\n".join(b)}


def h4_table(raw, df) -> str:
    """Dense-versus-MoE test with the corrected dense runs (``df``) and with
    the protocol-selected ones (``raw``)."""
    new, old = an.h3_interaction(df), an.h3_interaction(an.fix_mlp_input_flops(raw))
    rows = []
    for opt in VARIANTS:
        gd, _ = an._paired_vs(df, "dense", opt, "adamw")
        gm, _ = an._paired_vs(df, "moe", opt, "adamw")
        cells = [f"${gd.mean():+.3f}$", f"${gm.mean():+.3f}$"]
        for t in (new, old):
            cells.append(f"${t.loc[opt, 'mean_gap_diff']:+.3f} \\pm {t.loc[opt, 'std_gap_diff']:.3f}$")
            cells.append("yes" if bool(t.loc[opt, "real"]) else "no")
        rows.append(f"    {LABEL[opt]} & " + " & ".join(cells) + " \\\\")
    return "\n".join(rows)


def batch_table(df) -> str:
    t = tb.batch_size_rows(ROOT, df)
    rows = []
    for _, r in t.iterrows():
        rows.append(
            f"    {int(r['batch']):,} & {int(r['steps']):,} & {sci(r['adamw_lr'])} & {sci(r['muon_lr'])} & "
            f"${r['adamw_loss']:.3f} \\pm {r['adamw_std']:.3f}$ & ${r['muon_loss']:.3f} \\pm {r['muon_std']:.3f}$ & "
            f"{r['tok']:.2f} ({r['tok_lo']:.2f}--{r['tok_hi']:.2f}) & {r['overhead']:.2f} & "
            f"{r['flop']:.2f} ({r['flop_lo']:.2f}--{r['flop_hi']:.2f}) \\\\".replace(",", "{,}"))
    return "\n".join(rows)


def mlp_table(df) -> str:
    rows = []
    for opt in ORDER:
        cells = []
        for st in an.STUDY_A:
            fr = an._fresh(df, st, opt)
            gap = float(fr["train_val_gap"].mean())  # train (last window) - val
            acc = fr["final_test_acc"].to_numpy(dtype=float) * 100
            cells += [f"${gap:+.3f}$", f"${acc.mean():.1f} \\pm {acc.std(ddof=1):.1f}$"]
        rows.append(f"    {LABEL[opt]} & " + " & ".join(cells) + " \\\\")
    return "\n".join(rows)


def sensitivity_table(df) -> str:
    rows = []
    for opt in ORDER:
        cells = []
        for st in STUDIES:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                has = an.has_accepted_lr_sweep(df, st, opt)
                w = an.lr_basin_width(st, opt, df, 0.01 if st in an.STUDY_A else 0.02) if has else None
            t = df[(df["study"] == st) & (df["optimizer"] == opt)
                   & df["phase"].isin(an.headline_tuning_phases(df, st) + ("fresh_seed",))]
            nan = int((t["status"] == "diverged").sum())
            comp = t[t["status"] == "completed"]["final_val_loss"]
            far = int((comp > comp.min() + 0.5).sum())
            cells.append(f"{'--' if w is None else int(w)} / {nan} / {far} / {len(t)}")
        rows.append(f"    {LABEL[opt]} & " + " & ".join(cells) + " \\\\")
    return "\n".join(rows)


def routing_table(logs, df) -> str:
    lines = tb.routing(logs, df)
    rows = []
    for l in lines:
        if l.startswith("| ") and not l.startswith("| optimizer") and "---" not in l:
            c = [x.strip() for x in l.strip("|").split("|")]
            rows.append("    " + " & ".join(c) + " \\\\")
    return "\n".join(rows)


def moe_tuning_table(raw) -> str:
    t = raw[(raw["study"] == "moe") & raw["phase"].isin(["stage_a", "stage_b", "edge"])]
    rows = []
    for opt in ORDER:
        o = t[t["optimizer"] == opt]
        best = o["final_val_loss"].min()

        def cell(r):
            v = f"{r['final_val_loss']:.3f}"
            v = f"\\textbf{{{v}}}" if r["final_val_loss"] == best else v
            wd = "" if pd.isna(r["wd"]) else f", wd {r['wd']:g}"
            return f"{sci(r['lr'])}{wd}: {v}"
        a = o[o["phase"].isin(["stage_a", "edge"])].sort_values("lr")
        b = o[o["phase"] == "stage_b"].sort_values(["lr", "wd"])
        wd_a = a["wd"].dropna().unique()
        head = f"{LABEL[opt]} (wd {wd_a[0]:g})" if len(wd_a) else LABEL[opt]
        ca = "; ".join(f"{sci(r['lr'])}: " + (f"\\textbf{{{r['final_val_loss']:.3f}}}"
                                               if r["final_val_loss"] == best
                                               else f"{r['final_val_loss']:.3f}")
                       for _, r in a.iterrows())
        cb = "; ".join(cell(r) for _, r in b.iterrows())
        rows.append(f"    {head} & {ca} & {cb} \\\\")
    return "\n".join(rows)


def run_table(raw) -> str:
    r = raw[raw["phase"] != "smoke"]
    rows = []
    for st in STUDIES:
        s = r[r["study"] == st]
        dev = ", ".join(f"{k} {v}" for k, v in s["device"].value_counts().items())
        rows.append(f"    {NAME[st]} & {len(s)} & {s['wall_clock_s'].sum() / 3600:.1f} & {dev} \\\\")
    rows.append(f"    Total & {len(r)} & {r['wall_clock_s'].sum() / 3600:.1f} & \\\\")
    return "\n".join(rows)


def wallclock_table(df) -> str:
    rows = []
    for opt in ORDER:
        cells = []
        for st in STUDIES:
            f = df[(df["study"] == st) & (df["optimizer"] == opt) & (df["phase"] == "fresh_seed")
                   & (df["seed"].isin([1, 2, 3])) & (df["budget_multiplier"] == 1)
                   & (df["status"] == "completed")]
            cells.append(f"{f['wall_clock_s'].median():.0f}")
        rows.append(f"    {LABEL[opt]} & " + " & ".join(cells) + " \\\\")
    return "\n".join(rows)


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    outdir = Path(argv[0]) if argv else ROOT / "tables" / "latex"
    outdir.mkdir(parents=True, exist_ok=True)
    raw = an.load_results(ROOT)
    df = an.headline_view(raw)
    logs = an.headline_logs(an.load_logs(ROOT), df)
    parts = {
        "tab_results": results_table(df),
        "tab_speedups": speedup_table(df),
        "tab_hparams": hparam_table(),
        "tab_batch": batch_table(df),
        "tab_h4": h4_table(raw, df),
        "tab_mlp": mlp_table(df),
        "tab_sensitivity": sensitivity_table(df),
        "tab_routing": routing_table(logs, df),
        "tab_moe_tuning": moe_tuning_table(raw),
        "tab_runs": run_table(raw),
        "tab_wallclock": wallclock_table(an.fix_mlp_input_flops(raw)),
        **baseline_tables(raw),
    }
    for name, body in parts.items():
        (outdir / f"{name}.tex").write_text(body + "\n")
        print(f"written {name}.tex")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
