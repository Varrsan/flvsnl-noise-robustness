"""
flvsnl_analyze1c.py  --  Analysis for Stage 1c.

Produces the two-factor decomposition the paper needs:
  Table D  accuracy on the allocation x budget grid
  Table E  the decomposition -- how much is targeting, how much is budget
  Table F  top-k versus explicit sample discarding
"""

import os
import numpy as np
from scipy import stats

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

FIG_DIR = os.path.join(RESULTS_DIR, "figures")
os.makedirs(FIG_DIR, exist_ok=True)

METRIC = "sel_noisyval_acc"      # honest protocol; the paper's headline
ARMS = [("ls_static", "static (no targeting)"),
        ("afl_v2_topk", "top-k (model's own ranking)"),
        ("afl_oracle_matched", "oracle (ground truth)")]
BUDGETS = [0.10, 0.20, 0.30, 0.36, 0.50, 0.70]
CEILING = 0.36                    # noise_rate x EPS_CAP for the targeted arms


def _runs(loss, budget):
    """b=0.10 lives in Stage 1b; everything else in Stage 1c."""
    out = {}
    for r in RUNS.values():
        if r["loss"] != loss or r["exp"] not in ("S1b_ref", "S1c_budget"):
            continue
        if abs(r.get("eps", -1) - budget) > 1e-9:
            continue
        if r.get(METRIC) is not None:
            out[r["seed"]] = r
    return [out[s] for s in sorted(out)]


def _vals(loss, budget, field=METRIC):
    return np.array([r[field] for r in _runs(loss, budget) if r.get(field) is not None])


def _pair(a, b):
    n = min(len(a), len(b))
    if n < 3:
        return None
    d = a[:n] - b[:n]
    rs = np.random.RandomState(0)
    bo = d[rs.randint(0, n, size=(20000, n))].mean(axis=1)
    p = stats.ttest_rel(a[:n], b[:n]).pvalue if d.std(ddof=1) > 0 else np.nan
    return d.mean(), np.percentile(bo, 2.5), np.percentile(bo, 97.5), p


# =============================================================================
# Table D -- the grid
# =============================================================================

def table_grid():
    print("\n" + "=" * 100)
    print("  TABLE D -- ACCURACY ON THE ALLOCATION x BUDGET GRID "
          f"({METRIC})")
    print("=" * 100)
    print(f"{'budget b':<12}" + "".join(f"{lab:>32}" for _, lab in ARMS))
    print("-" * 100)
    for b in BUDGETS:
        row = f"{b:<12.2f}"
        for loss, _ in ARMS:
            v = _vals(loss, b)
            if len(v) == 0:
                row += f"{'--':>32}"
            else:
                got = _vals(loss, b, "mean_eps_avg")
                flag = ""
                if len(got) and abs(got.mean() - b) > 0.02:
                    flag = f" !{got.mean():.2f}"      # budget not delivered
                row += f"{v.mean():>26.4f}{flag:>6}"
        print(row)
    print(f"\n  Targeted arms cannot exceed b = {CEILING:.2f} "
          "(= noise_rate x eps_cap); '!' marks a row where the requested")
    print("  budget was not actually delivered -- treat any such point as void.")


# =============================================================================
# Table E -- decomposition
# =============================================================================

def table_decomposition():
    print("\n" + "=" * 100)
    print("  TABLE E -- DECOMPOSITION: is the gain TARGETING or BUDGET?")
    print("=" * 100)

    base = _vals("ls_static", 0.10)
    print("A. Value of targeting, measured WITHIN each budget "
          "(this is the clean comparison)")
    print(f"{'budget':<10}{'oracle - static':>34}{'top-k - static':>34}{'recovered':>12}")
    print("-" * 100)
    for b in [0.10, 0.20, 0.30, 0.36]:
        st = _vals("ls_static", b)
        orc = _pair(_vals("afl_oracle_matched", b), st)
        tk = _pair(_vals("afl_v2_topk", b), st)
        if not orc or not tk:
            continue
        rec = 100 * tk[0] / orc[0] if abs(orc[0]) > 1e-6 else float("nan")
        print(f"{b:<10.2f}{orc[0]:>+12.4f} (p={orc[3]:.3f})"
              f"{tk[0]:>+22.4f} (p={tk[3]:.3f}){rec:>11.0f}%")

    print("\nB. Value of budget alone, with NO targeting "
          "(static at b vs static at 0.10)")
    print(f"{'budget':<10}{'static(b) - static(0.10)':>34}")
    print("-" * 100)
    for b in [0.20, 0.30, 0.36, 0.50, 0.70]:
        r = _pair(_vals("ls_static", b), base)
        if r:
            print(f"{b:<10.2f}{r[0]:>+12.4f}  CI[{r[1]:>+7.4f},{r[2]:>+7.4f}]"
                  f"  p={r[3]:.4f}")

    print("\nC. The Stage 1b number that motivated this stage, now resolved")
    om = _vals("afl_oracle_matched", 0.36)
    if len(om):
        r1 = _pair(om, _vals("ls_static", 0.10))
        r2 = _pair(om, _vals("ls_static", 0.36))
        if r1:
            print(f"  oracle(0.36) - static(0.10)  {r1[0]:>+8.4f}  p={r1[3]:.4f}"
                  "   <- the CONFOUNDED comparison from Stage 1b")
        if r2:
            print(f"  oracle(0.36) - static(0.36)  {r2[0]:>+8.4f}  p={r2[3]:.4f}"
                  "   <- budget-matched: THIS is the targeting effect")
        if r1 and r2:
            print(f"\n  So of the {r1[0]:+.4f} total, {r2[0]:+.4f} is targeting "
                  f"and {r1[0] - r2[0]:+.4f} is simply spending more.")
            print("  If the budget share is the larger one, the paper's story is")
            print("  about smoothing MAGNITUDE, not adaptivity -- and the whole")
            print("  adaptive-loss literature is answering the wrong question.")


# =============================================================================
# Table F -- does target-side smoothing become sample selection?
# =============================================================================

def table_discard():
    print("\n" + "=" * 100)
    print("  TABLE F -- TOP-K AT FULL BUDGET vs EXPLICIT SAMPLE DISCARDING")
    print("=" * 100)
    d = _vals("ce_discard_topk", 0.36)
    if len(d) == 0:
        print("  (no discard runs)")
        return
    print(f"{'arm':<40}{'acc':>10}{'std':>9}")
    print("-" * 100)
    for loss, lab, b in [("ce_discard_topk", "discard top-k (Co-teaching-style)", 0.36),
                         ("afl_v2_topk", "top-k smoothing at b=0.36", 0.36),
                         ("afl_oracle_matched", "oracle at b=0.36", 0.36),
                         ("ls_static", "static at b=0.36", 0.36),
                         ("ls_static", "static at b=0.10", 0.10)]:
        v = _vals(loss, b)
        if len(v):
            print(f"{lab:<40}{v.mean():>10.4f}"
                  f"{v.std(ddof=1) if len(v) > 1 else 0:>9.4f}")
    r = _pair(_vals("afl_v2_topk", 0.36), d)
    if r:
        print(f"\n  top-k(0.36) - discard = {r[0]:+.4f}  "
              f"CI[{r[1]:+.4f},{r[2]:+.4f}]  p={r[3]:.4f}")
        print("\n  If these are equivalent, say so in the paper: target-side")
        print("  adaptivity at its effective limit IS sample selection, reached")
        print("  from the loss-function side. Cite Co-teaching and DivideMix and")
        print("  claim the unification. Do not let a reviewer find it first.")

    # how clean is the discard decision?
    shares = _vals("ce_discard_topk", 0.36, "share_to_clean_avg")
    if len(shares):
        print(f"\n  Fraction of discarded samples that were correctly labelled: "
              f"{shares.mean():.3f}")
        print("  (0.0 would be a perfect selector; 0.6 would be random.)")


# =============================================================================
# Figure
# =============================================================================

def plot_grid(fname="s1c_allocation_budget.png"):
    plt.figure(figsize=(7.5, 5))
    for loss, lab in ARMS:
        xs, ys, es = [], [], []
        for b in BUDGETS:
            v = _vals(loss, b)
            got = _vals(loss, b, "mean_eps_avg")
            if len(v) == 0:
                continue
            if len(got) and abs(got.mean() - b) > 0.02:
                continue                       # budget not delivered; skip
            xs.append(b); ys.append(v.mean())
            es.append(v.std(ddof=1) if len(v) > 1 else 0)
        if xs:
            plt.errorbar(xs, ys, yerr=es, marker="o", capsize=3, label=lab)
    d = _vals("ce_discard_topk", 0.36)
    if len(d):
        plt.axhline(d.mean(), ls=":", color="k", lw=1.2,
                    label="discard top-k (sample selection)")
    plt.axvline(CEILING, ls="--", color="grey", lw=0.8)
    plt.annotate("ceiling for\ntargeted arms", (CEILING, plt.ylim()[0]),
                 textcoords="offset points", xytext=(4, 12), fontsize=8, color="grey")
    plt.xlabel("smoothing budget b (mean epsilon over the training set)")
    plt.ylabel("test accuracy (early stopped on noisy validation)")
    plt.title("Allocation vs budget: which one buys the accuracy?")
    plt.legend(fontsize=8); plt.grid(alpha=0.3); plt.tight_layout()
    p = os.path.join(FIG_DIR, fname); plt.savefig(p, dpi=150); plt.close()
    print(f"\n  saved {p}")


table_grid()
table_decomposition()
table_discard()
plot_grid()
print("\n" + "=" * 100)
