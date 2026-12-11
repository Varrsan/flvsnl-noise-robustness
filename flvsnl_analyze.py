"""
flvsnl_analyze.py  --  Aggregation, statistics and figures.

Run after any stage:   %run -i flvsnl_analyze.py
CPU only. Reads results_v2/runs.json, so it can be run on a laptop after
downloading that one file.

Statistical policy for this paper (a NEGATIVE-result paper needs this to be
airtight):

  1. A non-significant paired t-test is NOT evidence of no difference.
     We therefore report, for every headline comparison:
       - the mean difference and its bootstrap 95% CI  (the primary number)
       - a paired t-test p-value                        (secondary, for tradition)
       - a TOST equivalence test against a stated margin (the honest way to
         support "no better than")
  2. Wilcoxon signed-rank cannot reach p<0.05 with n<6, so with 5 seeds it is
     reported only descriptively.
  3. Sign consistency across all conditions is reported separately. With k
     independent conditions all pointing the same way, the exact binomial
     p-value is 2 * 0.5^k -- this is usually far stronger evidence than any
     single within-condition t-test, and it is the argument the paper should
     lead with.
"""

import os
import json
import numpy as np
from scipy import stats

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

FIG_DIR = os.path.join(RESULTS_DIR, "figures")
os.makedirs(FIG_DIR, exist_ok=True)

EQUIV_MARGIN = 0.01     # 1 accuracy point: the smallest difference we would care about
ALPHA = 0.05


# =============================================================================
# Aggregation
# =============================================================================

def collect(exp, metric="final_acc", **filters):
    """-> {loss: {seed: value}} for one experiment."""
    out = {}
    for r in RUNS.values():
        if r["exp"] != exp:
            continue
        skip = False
        for k, v in filters.items():
            if r.get(k, r.get("meta", {}).get(k)) != v:
                skip = True
                break
        if skip:
            continue
        slot = out.setdefault(r["loss"], {})
        if r["seed"] in slot and slot[r["seed"]] != r[metric]:
            # Two runs share (exp, loss, seed) but differ in value, so they
            # differ in configuration (eps/tag/hp). Silently keeping one would
            # make the arm an arbitrary pick. Warn loudly instead.
            print(f"  [OVERWRITE] {exp}/{r['loss']}/seed {r['seed']}: multiple "
                  f"configurations match. Filter on eps/tag/hp -- this table "
                  f"is showing an ARBITRARY one.")
        slot[r["seed"]] = r[metric]
    return out


def summarise(exp, metric="final_acc", order=None, **filters):
    data = collect(exp, metric, **filters)
    if not data:
        print(f"  (no runs for exp={exp} {filters})")
        return {}
    losses = order or sorted(data, key=lambda L: -np.mean(list(data[L].values())))
    print(f"\n=== {exp} :: {metric} ===")
    print(f"{'loss':<22}{'family':<30}{'mean':>8}{'std':>8}{'n':>4}  mean_eps")
    print("-" * 88)
    rows = {}
    for L in losses:
        if L not in data:
            continue
        vals = np.array([data[L][s] for s in sorted(data[L])])
        eps = [r["mean_eps_avg"] for r in RUNS.values()
               if r["exp"] == exp and r["loss"] == L and r["mean_eps_avg"] is not None]
        eps_s = f"{np.mean(eps):.4f}" if eps else "   -- "
        fam = next((r["family"] for r in RUNS.values()
                    if r["exp"] == exp and r["loss"] == L), "?")
        print(f"{L:<22}{fam:<30}{vals.mean():>8.4f}{vals.std(ddof=1) if len(vals)>1 else 0:>8.4f}"
              f"{len(vals):>4}  {eps_s}")
        rows[L] = vals
    return rows


# =============================================================================
# Paired statistics
# =============================================================================

def bootstrap_ci(d, n_boot=20000, alpha=0.05, seed=0):
    """Percentile bootstrap CI for the mean of paired differences."""
    rs = np.random.RandomState(seed)
    n = len(d)
    if n < 2:
        return (np.nan, np.nan)
    boots = d[rs.randint(0, n, size=(n_boot, n))].mean(axis=1)
    return (float(np.percentile(boots, 100 * alpha / 2)),
            float(np.percentile(boots, 100 * (1 - alpha / 2))))


def tost(d, margin=EQUIV_MARGIN):
    """
    Two one-sided tests for equivalence of paired differences within +/- margin.
    Returns p; p < alpha => we can assert the difference is smaller than margin.
    """
    n = len(d)
    if n < 2:
        return np.nan
    dbar, sd = d.mean(), d.std(ddof=1)
    if sd == 0:
        return 0.0 if abs(dbar) < margin else 1.0
    se, df = sd / np.sqrt(n), n - 1
    p_lower = 1 - stats.t.cdf((dbar + margin) / se, df)   # H0: d <= -margin
    p_upper = stats.t.cdf((dbar - margin) / se, df)       # H0: d >=  margin
    return float(max(p_lower, p_upper))


def compare(rows, ref, others, label=""):
    """
    Paired comparison of `ref` against each of `others`.
    Positive delta means `ref` wins.
    """
    if ref not in rows:
        print(f"  (reference '{ref}' missing)")
        return
    print(f"\n--- Paired comparisons vs {ref} {label} ---")
    print(f"{'other':<22}{'delta':>9}{'95% CI':>20}{'t-p':>8}{'TOST-p':>9}  verdict")
    print("-" * 92)
    a = rows[ref]
    for o in others:
        if o not in rows:
            continue
        b = rows[o]
        n = min(len(a), len(b))
        d = a[:n] - b[:n]
        lo, hi = bootstrap_ci(d)

        # Guard against degenerate cases. With n < 3, or when every seed gives
        # the identical difference (sd = 0), the t statistic blows up and scipy
        # returns p = 0. That is an artefact, not a finding.
        degenerate = (n < 3) or (d.std(ddof=1) == 0)
        if degenerate:
            p_t, p_e = np.nan, np.nan
            verdict = f"n={n}, no test" if n < 3 else "zero variance, no test"
        else:
            p_t = stats.ttest_rel(a[:n], b[:n]).pvalue
            p_e = tost(d)
            if p_t < ALPHA and d.mean() > 0:
                verdict = f"{ref} better"
            elif p_t < ALPHA and d.mean() < 0:
                verdict = f"{o} better"
            elif p_e < ALPHA:
                verdict = f"equivalent (<{EQUIV_MARGIN:.0%})"
            else:
                verdict = "inconclusive"
        f_t = f"{p_t:>8.3f}" if p_t == p_t else f"{'--':>8}"
        f_e = f"{p_e:>9.3f}" if p_e == p_e else f"{'--':>9}"
        print(f"{o:<22}{d.mean():>+9.4f}  [{lo:>+7.4f},{hi:>+7.4f}]"
              f"{f_t}{f_e}  {verdict}")


def sign_consistency(exps, ref, other, metric="final_acc"):
    """
    Count how often `ref` beats `other` across conditions. This is the argument
    the paper should lead with for the negative result.
    """
    wins, total, deltas = 0, 0, []
    for e in exps:
        rows = collect(e, metric)
        if ref not in rows or other not in rows:
            continue
        seeds = sorted(set(rows[ref]) & set(rows[other]))
        if not seeds:
            continue
        d = np.mean([rows[ref][s] - rows[other][s] for s in seeds])
        deltas.append(d)
        wins += int(d > 0)
        total += 1
    if total == 0:
        return
    p = float(stats.binomtest(wins, total, 0.5).pvalue) if total > 0 else np.nan
    print(f"  {ref} vs {other:<22} wins {wins}/{total} conditions  "
          f"mean delta={np.mean(deltas):+.4f}  binomial p={p:.4f}")


# =============================================================================
# Diagnostics: can the model's own output identify mislabelled samples?
# =============================================================================

def diagnostics_table(exp, loss="ce"):
    """
    The direct test of the paper's mechanism claim.

    auroc_entropy      -- how well V1's signal detects mislabelled samples
    auroc_disagreement -- how well V2's signal does
    auroc_loss         -- the small-loss criterion (Co-teaching / DivideMix)

    ~0.50 means uninformative. If auroc_loss is high (say >0.75) early on while
    the paper claims model confidence cannot identify noise, the claim as
    written is too strong and must be narrowed to how the signal is USED.
    """
    runs = [r for r in RUNS.values()
            if r["exp"] == exp and r["loss"] == loss and r.get("diagnostics")]
    if not runs:
        print(f"  (no diagnostics for exp={exp} loss={loss})")
        return
    epochs = sorted({d["epoch"] for r in runs for d in r["diagnostics"]})
    print(f"\n=== Signal diagnostics :: {exp} :: trained with {loss} "
          f"({len(runs)} seeds) ===")
    print(f"{'epoch':>6}{'AUROC ent':>11}{'AUROC dis':>11}{'AUROC loss':>12}"
          f"{'ent clean':>11}{'ent noisy':>11}")
    print("-" * 62)
    for ep in epochs:
        ds = [d for r in runs for d in r["diagnostics"] if d["epoch"] == ep]
        ds = [d for d in ds if "auroc_entropy" in d]
        if not ds:
            continue
        g = lambda k: np.mean([d[k] for d in ds])
        print(f"{ep:>6}{g('auroc_entropy'):>11.3f}{g('auroc_disagreement'):>11.3f}"
              f"{g('auroc_loss'):>12.3f}{g('mean_entropy_clean'):>11.3f}"
              f"{g('mean_entropy_noisy'):>11.3f}")


# =============================================================================
# Figures
# =============================================================================

def plot_noise_curve(exps_rates, losses, metric="final_f1", fname="noise_curve.png"):
    plt.figure(figsize=(7.5, 5))
    for L in losses:
        xs, ys, es = [], [], []
        for exp, rate in exps_rates:
            rows = collect(exp, metric)
            if L not in rows:
                continue
            v = np.array(list(rows[L].values()))
            xs.append(rate * 100); ys.append(v.mean())
            es.append(v.std(ddof=1) if len(v) > 1 else 0.0)
        if xs:
            plt.errorbar(xs, ys, yerr=es, marker="o", capsize=3, label=L)
    plt.xlabel("Label-noise rate (%)")
    plt.ylabel(metric.replace("_", " "))
    plt.title("Loss-family comparison vs label-noise rate")
    plt.legend(fontsize=8, ncol=2); plt.grid(alpha=0.3); plt.tight_layout()
    p = os.path.join(FIG_DIR, fname); plt.savefig(p, dpi=150); plt.close()
    print(f"  saved {p}")


def plot_training_curves(exp, losses, fname="training_curves.png"):
    """
    Shows WHERE each loss peaks and how far it falls. The draft reports only
    final-epoch numbers at a fixed 20 epochs; a reviewer will want to see that
    the ranking is not an artefact of when training happened to stop.
    """
    plt.figure(figsize=(7.5, 5))
    for L in losses:
        curves = [r["curve"]["acc"] for r in RUNS.values()
                  if r["exp"] == exp and r["loss"] == L]
        if not curves:
            continue
        n = min(len(c) for c in curves)
        arr = np.array([c[:n] for c in curves])
        m = arr.mean(axis=0)
        plt.plot(range(1, n + 1), m, marker="", label=L)
        if arr.shape[0] > 1:
            sd = arr.std(axis=0, ddof=1)
            plt.fill_between(range(1, n + 1), m - sd, m + sd, alpha=0.15)
    plt.xlabel("Epoch"); plt.ylabel("Clean test accuracy")
    plt.title(f"Training dynamics: {exp}")
    plt.legend(fontsize=8, ncol=2); plt.grid(alpha=0.3); plt.tight_layout()
    p = os.path.join(FIG_DIR, fname); plt.savefig(p, dpi=150); plt.close()
    print(f"  saved {p}")


def plot_eps_sweep(fname="eps_sweep.png"):
    by = {}
    for r in RUNS.values():
        if r["exp"] != "S3_epssweep":
            continue
        by.setdefault(r["loss"], {}).setdefault(r["eps"], []).append(r["final_acc"])
    if not by:
        print("  (no eps sweep runs)")
        return
    plt.figure(figsize=(7.5, 5))
    for L, d in by.items():
        xs = sorted(d)
        ys = [np.mean(d[x]) for x in xs]
        es = [np.std(d[x], ddof=1) if len(d[x]) > 1 else 0 for x in xs]
        plt.errorbar(xs, ys, yerr=es, marker="o", capsize=3, label=L)
    plt.axvline(0, color="k", lw=0.8, ls=":")
    plt.xlabel("epsilon (negative = negative label smoothing)")
    plt.ylabel("Clean test accuracy")
    plt.title("Epsilon sweep, KMNIST 40% symmetric noise")
    plt.legend(fontsize=8); plt.grid(alpha=0.3); plt.tight_layout()
    p = os.path.join(FIG_DIR, fname); plt.savefig(p, dpi=150); plt.close()
    print(f"  saved {p}")


def export_csv(fname="all_runs.csv"):
    import csv
    p = os.path.join(RESULTS_DIR, fname)
    cols = ["exp", "loss", "family", "seed", "eps", "gamma", "epochs",
            "final_acc", "final_f1", "best_acc", "best_f1", "best_epoch",
            "mean_eps_avg", "wall_sec"]
    with open(p, "w", newline="") as f:
        w = csv.writer(f); w.writerow(cols + ["noise", "noise_type", "dataset"])
        for r in sorted(RUNS.values(), key=lambda r: (r["exp"], r["loss"], r["seed"])):
            m = r.get("meta", {})
            w.writerow([r.get(c) for c in cols] +
                       [m.get("noise"), m.get("noise_type"), m.get("dataset")])
    print(f"  saved {p}  ({len(RUNS)} runs)")


# =============================================================================
# Default report
# =============================================================================

def report():
    print("\n" + "=" * 92)
    print("  ANALYSIS REPORT")
    print("=" * 92)

    # ---- Stage 1 -----------------------------------------------------------
    order = ["ce", "focal", "ls_static", "bootstrap", "afl_v1", "afl_v2",
             "afl_v1_matched", "afl_v2_matched",
             "afl_oracle_matched", "afl_oracle_max",
             "gce", "sce", "mae", "nce_rce"]
    rows = summarise("S1_sym40", "final_acc", order=order)
    if rows:
        print("\n  NOTE: check the mean_eps column. afl_v1/afl_v2 should show a "
              "mean\n  epsilon well BELOW the ls_static value; the *_matched "
              "variants should\n  match it. That column is the audit that "
              "mean-matching worked.")
        compare(rows, "ls_static",
                ["afl_v1", "afl_v2", "afl_v1_matched", "afl_v2_matched",
                 "bootstrap", "afl_oracle_matched", "afl_oracle_max"],
                label="(target-side family)")
        compare(rows, "gce", ["ls_static", "sce", "nce_rce", "mae", "ce"],
                label="(loss-side vs the rest)")
        summarise("S1_sym40", "best_acc", order=order)
        print("\n  NOTE: best_acc uses the clean TEST set to pick the epoch, so "
              "it leaks.\n  Report it as a diagnostic upper bound only; keep "
              "final_acc as the headline.")
        diagnostics_table("S1_sym40", "ce")
        diagnostics_table("S1_sym40", "ls_static")
        plot_training_curves("S1_sym40",
                             ["ce", "ls_static", "afl_v1_matched",
                              "afl_oracle_max", "gce", "sce"],
                             "s1_training_curves.png")

    # ---- Stage 2 -----------------------------------------------------------
    rates = [0.10, 0.20, 0.30, 0.40, 0.50, 0.70]
    exps = [(f"S2_sym{int(r*100)}", r) for r in rates]
    if any(collect(e) for e, _ in exps):
        for e, r in exps:
            summarise(e, "final_acc")
        print("\n--- Sign consistency across noise rates (final_acc) ---")
        for other in ["afl_v1_matched", "afl_v2_matched", "bootstrap"]:
            sign_consistency([e for e, _ in exps], "ls_static", other)
        for other in ["ls_static", "ce"]:
            sign_consistency([e for e, _ in exps], "gce", other)
        plot_noise_curve(exps,
                         ["ce", "focal", "ls_static", "afl_v1_matched",
                          "afl_v2_matched", "afl_oracle_max", "gce", "sce", "nce_rce"],
                         "final_f1", "s2_noise_curve.png")

    # ---- Stage 3 -----------------------------------------------------------
    plot_eps_sweep("s3_eps_sweep.png")

    # ---- Stage 4 -----------------------------------------------------------
    for e in ["S4_asym20", "S4_asym40"]:
        r = summarise(e, "final_acc")
        if r:
            compare(r, "gce", ["ls_static", "sce", "ce", "nce_rce"],
                    label="(asymmetric noise)")

    # ---- Stage 5 -----------------------------------------------------------
    for e in ["S5_clean", "S5_bc0", "S5_bc30", "S5_ng0", "S5_ng30"]:
        summarise(e, "final_acc")

    export_csv()
    print("\n" + "=" * 92)


report()
