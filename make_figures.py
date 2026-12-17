"""
make_figures.py  --  generate every figure in the manuscript from runs.json.

    python3 make_figures.py path/to/runs.json [outdir]

Produces vector PDFs sized for a single manuscript column. Like the tables,
nothing here is transcribed: each figure is computed from the same cache the
tables are, so a figure and its table cannot disagree.

Figures use distinct markers and line styles as well as colour, so they remain
readable in greyscale.
"""

import json
import os
import sys
import numpy as np
from scipy import stats

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PATH = sys.argv[1] if len(sys.argv) > 1 else "real7/runs.json"
OUT = sys.argv[2] if len(sys.argv) > 2 else "figs"
os.makedirs(OUT, exist_ok=True)
R = json.load(open(PATH))
M = "sel_noisyval_acc"
EPS_CAP = 0.9

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9,
    "axes.labelsize": 9,
    "axes.titlesize": 9,
    "legend.fontsize": 8,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linewidth": 0.5,
    "figure.dpi": 150,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
})


# ---------------------------------------------------------------- data access

def val(r):
    v = [x for x in (r["curve"].get("val_noisy_acc") or []) if x is not None]
    return max(v) if v else None


def arm(exp=None, loss=None, tag=None, eps=None, exps=None):
    d = {}
    for r in R.values():
        if exps is not None:
            if r["exp"] not in exps:
                continue
        elif exp is not None and r["exp"] != exp:
            continue
        if loss is not None and r["loss"] != loss:
            continue
        if tag is not None and (r.get("meta", {}).get("tag") or "") != tag:
            continue
        if eps is not None and abs(r.get("eps", -1) - eps) > 1e-9:
            continue
        d[r["seed"]] = r
    return d


def ms(a, field=M):
    v = np.array([r[field] for r in a.values() if r.get(field) is not None])
    if len(v) == 0:
        return np.nan, 0.0, 0
    return v.mean(), (v.std(ddof=1) if len(v) > 1 else 0.0), len(v)


def paired(a, b):
    ks = sorted(set(a) & set(b))
    if len(ks) < 3:
        return None
    x = np.array([a[k][M] for k in ks])
    y = np.array([b[k][M] for k in ks])
    d = x - y
    return d.mean(), (d.std(ddof=1) / np.sqrt(len(ks)))


# ===========================================================================
# Figure 1 -- model selection: protocol bars + training dynamics
# ===========================================================================

def fig_protocol():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.9))

    losses = [("ce", "CE"), ("ls_static", "LS"), ("afl_v2_topk", "Top-$k$"),
              ("afl_oracle_max", "Oracle"), ("gce", "GCE"), ("sce", "SCE"),
              ("nce_rce", "NCE+RCE")]
    protos = [("final_acc", "final epoch"), ("sel_noisyval_acc", "noisy-val ES"),
              ("sel_cleanval_acc", "clean-val ES")]
    x = np.arange(len(losses))
    w = 0.26
    hatches = ["", "//", ".."]
    for i, (f, lab) in enumerate(protos):
        vals = [ms(arm("S1b_ref", L), f)[0] for L, _ in losses]
        ax1.bar(x + (i - 1) * w, vals, w, label=lab, hatch=hatches[i],
                edgecolor="black", linewidth=0.4)
    ax1.set_xticks(x)
    ax1.set_xticklabels([n for _, n in losses], rotation=35, ha="right")
    ax1.set_ylim(0.70, 1.02)
    ax1.set_ylabel("Clean test accuracy")
    ax1.set_title("(a) Selection protocol changes the ranking")
    ax1.legend(loc="upper center", ncol=3, framealpha=0.95,
               columnspacing=1.0, handlelength=1.4)

    styles = {"ce": ("-", "o"), "ls_static": ("-", "s"), "afl_v2_topk": ("-", "^"),
              "gce": ("--", "D"), "sce": ("--", "v")}
    for L, name in [("ce", "CE"), ("ls_static", "LS"), ("afl_v2_topk", "Top-$k$"),
                    ("gce", "GCE"), ("sce", "SCE")]:
        runs = list(arm("S1b_ref", L).values())
        if not runs:
            continue
        n = min(len(r["curve"]["acc"]) for r in runs)
        a = np.array([r["curve"]["acc"][:n] for r in runs])
        ls_, mk = styles[L]
        ax2.plot(range(1, n + 1), a.mean(0), ls_, marker=mk, markersize=3,
                 markevery=3, linewidth=1.1, label=name)
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Clean test accuracy")
    ax2.set_title("(b) Memorisation after the accuracy peak")
    ax2.legend(loc="lower left", framealpha=0.9)
    ax1.set_xlabel("")
    fig.tight_layout()
    p = os.path.join(OUT, "fig_protocol.pdf")
    fig.savefig(p)
    plt.close(fig)
    print("  wrote", p)


# ===========================================================================
# Figure 2 -- allocation x budget, with the ceiling
# ===========================================================================

def fig_allocation():
    fig, ax = plt.subplots(figsize=(4.4, 3.2))
    series = [("ls_static", "Static (uniform)", "-", "o",
               [0.10, 0.20, 0.30, 0.36, 0.50, 0.70]),
              ("afl_v2_topk", "Top-$k$ (model-derived)", "-", "^",
               [0.10, 0.20, 0.30, 0.36]),
              ("afl_oracle_matched", "Oracle (ground truth)", "--", "s",
               [0.10, 0.20, 0.30, 0.36])]
    for loss, lab, ls_, mk, budgets in series:
        xs, ys, es = [], [], []
        for b in budgets:
            a = arm(loss=loss, eps=b, exps=("S1b_ref", "S1c_budget"))
            m, s, n = ms(a)
            if n == 0:
                continue
            xs.append(b); ys.append(m); es.append(s / np.sqrt(max(n, 1)))
        ax.errorbar(xs, ys, yerr=es, fmt=ls_ + mk, markersize=4, capsize=2,
                    linewidth=1.1, label=lab)
    ceiling = 0.40 * EPS_CAP
    ax.axvline(ceiling, color="0.35", linestyle=":", linewidth=1.1)
    ax.annotate(r"ceiling $b=\eta\varepsilon_{\max}$", xy=(ceiling, ax.get_ylim()[0]),
                xytext=(-4, 26), textcoords="offset points", rotation=90,
                fontsize=7.5, color="0.30", ha="right")
    ax.set_xlabel(r"Smoothing budget $b=\mathbb{E}_x[\varepsilon(x)]$")
    ax.set_ylabel("Clean test accuracy")
    ax.set_title("Allocation and budget at 40% noise")
    ax.legend(loc="lower right", framealpha=0.9)
    fig.tight_layout()
    p = os.path.join(OUT, "fig_allocation.pdf")
    fig.savefig(p)
    plt.close(fig)
    print("  wrote", p)


# ===========================================================================
# Figure 3 -- value of targeting vs noise rate (budget matched)
# ===========================================================================

def fig_noise():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.9))

    offscale = []
    for es, ls_, mk in [(0.5, "-", "o"), (0.9, "--", "s")]:
        xs, ys, errs = [], [], []
        for eta in [0.10, 0.30, 0.50, 0.70]:
            e = f"S2_sweep{int(eta * 100)}"
            st = arm(e, "ls_static", tag=f"matched{es}")
            tk = arm(e, "afl_v2_topk", tag=f"epssel{es}")
            r = paired(tk, st)
            if r is None:
                continue
            if r[0] < -0.05:          # the eta=0.7, eps_sel=0.9 collapse
                offscale.append((eta * 100, r[0]))
                continue
            xs.append(eta * 100); ys.append(r[0]); errs.append(r[1])
        ax1.errorbar(xs, ys, yerr=errs, fmt=ls_ + mk, markersize=4, capsize=2,
                     linewidth=1.1,
                     label=rf"$\varepsilon_{{\mathrm{{sel}}}}={es}$")
    ax1.axhline(0, color="0.4", linewidth=0.7)
    for xv, yv in offscale:
        ax1.annotate(f"{yv:+.3f}\n(off scale)", xy=(xv, -0.004),
                     xytext=(-6, -30), textcoords="offset points",
                     fontsize=7, ha="center", color="0.25",
                     arrowprops=dict(arrowstyle="-|>", color="0.35",
                                     linewidth=0.8, shrinkA=0, shrinkB=1))
    ax1.set_ylim(-0.012, 0.028)
    ax1.set_xlabel("Label-noise rate (%)")
    ax1.set_ylabel("Top-$k$ $-$ static (matched budget)")
    ax1.set_title("(a) Value of targeting grows with noise")
    ax1.legend(loc="lower left", framealpha=0.9)

    fam = [("ce", "CE", "-", "o"), ("ls_static", "LS", "-", "s"),
           ("afl_v2_topk", "Top-$k$", "-", "^"),
           ("afl_oracle_matched", "Oracle", ":", "*"),
           ("gce", "GCE", "--", "D"), ("sce", "SCE", "--", "v")]
    for loss, lab, ls_, mk in fam:
        xs, ys = [], []
        for eta in [0.10, 0.30, 0.50, 0.70]:
            e = f"S2_sweep{int(eta * 100)}"
            if loss == "ls_static":
                cand = [ms(arm(e, loss, eps=b))[0] for b in [0.10, 0.30, 0.50]
                        if arm(e, loss, eps=b)]
            elif loss == "afl_v2_topk":
                cand = [ms(arm(e, loss, tag=f"epssel{x}"))[0] for x in [0.25, 0.5, 0.9]
                        if arm(e, loss, tag=f"epssel{x}")]
            elif loss == "afl_oracle_matched":
                cand = [ms(arm(e, loss, tag="epssel0.9"))[0]] if arm(e, loss, tag="epssel0.9") else []
            else:
                t = "tuned" if loss in ("gce", "sce") else None
                cand = [ms(arm(e, loss, tag=t))[0]] if arm(e, loss, tag=t) else []
            if cand:
                xs.append(eta * 100); ys.append(max(cand))
        ax2.plot(xs, ys, ls_, marker=mk, markersize=4, linewidth=1.1, label=lab)
    ax2.set_xlabel("Label-noise rate (%)")
    ax2.set_ylabel("Clean test accuracy")
    ax2.set_title("(b) Mechanism families across noise")
    ax2.legend(loc="lower left", ncol=2, framealpha=0.9)
    fig.tight_layout()
    p = os.path.join(OUT, "fig_noise.pdf")
    fig.savefig(p)
    plt.close(fig)
    print("  wrote", p)


fig_protocol()
fig_allocation()
fig_noise()
print("done")
