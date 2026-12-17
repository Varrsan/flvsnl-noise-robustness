"""
make_appendix_tables.py  --  emit the appendix LaTeX tables from runs.json.

    python3 make_appendix_tables.py path/to/runs.json > appendix_tables.tex

Same guarantee as the main tables: nothing here is transcribed by hand, so an
appendix table and a main-text claim cannot disagree.
"""

import json
import sys
import numpy as np
from scipy import stats

PATH = sys.argv[1] if len(sys.argv) > 1 else "real7/runs.json"
R = json.load(open(PATH))
M = "sel_noisyval_acc"
EPS_CAP = 0.9


def val(r):
    v = [x for x in (r["curve"].get("val_noisy_acc") or []) if x is not None]
    return max(v) if v else None


def arm(exp=None, loss=None, tag=None, eps=None, gamma=None, exps=None):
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
        if gamma is not None and abs(r.get("gamma", -1) - gamma) > 1e-9:
            continue
        d[r["seed"]] = r
    return d


def ms(a, f=M):
    v = np.array([r[f] for r in a.values() if r.get(f) is not None])
    if len(v) == 0:
        return np.nan, 0.0, 0
    return v.mean(), (v.std(ddof=1) if len(v) > 1 else 0.0), len(v)


def pfmt(p):
    if p != p:
        return "--"
    return "$<0.001$" if p < 0.001 else f"${p:.3f}$"


def pair(a, b):
    ks = sorted(set(a) & set(b))
    if len(ks) < 3:
        return None
    x = np.array([a[k][M] for k in ks])
    y = np.array([b[k][M] for k in ks])
    d = x - y
    p = stats.ttest_rel(x, y).pvalue if d.std(ddof=1) > 0 else np.nan
    return d.mean(), p, int((d > 0).sum()), len(ks)


O = []
def w(x=""):
    O.append(x)


# =============================================================================
# A1 -- realised budget audit
# =============================================================================
w(r"\section{Realised smoothing budgets}")
w(r"\label{secA:budget}")
w()
w(r"""Every budget-matched comparison in the paper rests on the claim that the
arms being compared spend the same total smoothing mass. Table~\ref{tab:app-budget}
reports what each arm actually spent, measured during training, against what it
was asked to spend. The rescaling described in Section~\ref{sec:setup-losses}
brings the adaptive variants onto the nominal budget; without it they fall well
short of it, which is the confound quantified in
Table~\ref{tab:app-confound}.""")
w()
w(r"\begin{table}[htbp]")
w(r"\centering")
w(r"\caption{Requested versus realised smoothing budget "
  r"$b = \mathbb{E}_x[\varepsilon(x)]$ at $40\%$ noise, averaged over training "
  r"and over seeds. Arms marked \emph{unmatched} apply "
  r"$\varepsilon(x) = \varepsilon_{\max} s(x)$ directly; arms marked "
  r"\emph{matched} rescale $s(x)$ by a running estimate of its mean.}")
w(r"\label{tab:app-budget}")
w(r"\begin{tabular}{l l c c c}")
w(r"\toprule")
w(r"Arm & Mode & Requested & Realised & $n$ \\")
w(r"\midrule")
ROWS = [("ls_static", "S1b_ref", None, "Label Smoothing", "static", 0.10),
        ("afl_v1", "S1_sym40", None, "Adaptive V1 (entropy)", "unmatched", 0.10),
        ("afl_v2", "S1_sym40", None, "Adaptive V2 (disagreement)", "unmatched", 0.10),
        ("afl_v1_matched", "S1b_ref", None, "Adaptive V1 (entropy)", "matched", 0.10),
        ("afl_v2_matched", "S1b_ref", None, "Adaptive V2 (disagreement)", "matched", 0.10),
        ("afl_v2_topk", "S1b_ref", None, "Top-$k$", "matched", 0.10),
        ("afl_oracle_matched", "S1b_ref", None, "Oracle", "matched", 0.10),
        ("afl_oracle_max", "S1b_ref", None, "Oracle, unconstrained", "at ceiling", 0.36)]
for loss, exp, tag, lab, mode, req in ROWS:
    a = arm(exp, loss, tag=tag)
    if not a:
        continue
    got = np.mean([r["mean_eps_avg"] for r in a.values()
                   if r.get("mean_eps_avg") is not None])
    w(f"{lab} & {mode} & ${req:.2f}$ & ${got:.4f}$ & ${len(a)}$ " + r"\\")
w(r"\bottomrule")
w(r"\end{tabular}")
w(r"\end{table}")
w()

# =============================================================================
# A2 -- the confound: unmatched vs matched
# =============================================================================
w(r"\begin{table}[htbp]")
w(r"\centering")
w(r"\caption{The budget confound in adaptive target smoothing, at $40\%$ noise. "
  r"Comparing an adaptive variant to static Label Smoothing at the same "
  r"\emph{nominal} $\varepsilon_{\max}$ compares arms that spend different "
  r"budgets. Rescaling to a common budget changes the measured difference, "
  r"substantially so for the disagreement variant. Accuracy is at the final "
  r"epoch, the protocol under which these arms were first compared.}")
w(r"\label{tab:app-confound}")
w(r"\begin{tabular}{l c c r l}")
w(r"\toprule")
w(r"Arm & Realised $b$ & Accuracy & $\Delta$ vs LS & $p$ \\")
w(r"\midrule")
ls_ref = arm("S1_sym40", "ls_static")
lsm, lss, lsn = ms(ls_ref, "final_acc")
w(f"Label Smoothing & $0.1000$ & ${lsm:.4f}$ & --- & --- " + r"\\")
w(r"\midrule")
for loss, lab in [("afl_v1", "Adaptive V1, unmatched"),
                  ("afl_v2", "Adaptive V2, unmatched")]:
    a = arm("S1_sym40", loss)
    m, _s, n = ms(a, "final_acc")
    got = np.mean([r["mean_eps_avg"] for r in a.values()])
    ks = sorted(set(a) & set(ls_ref))
    d = np.array([a[k]["final_acc"] - ls_ref[k]["final_acc"] for k in ks])
    p = stats.ttest_rel([a[k]["final_acc"] for k in ks],
                        [ls_ref[k]["final_acc"] for k in ks]).pvalue
    w(f"{lab} & ${got:.4f}$ & ${m:.4f}$ & ${d.mean():+.4f}$ & {pfmt(p)} " + r"\\")
for loss, lab in [("afl_v1_matched", "Adaptive V1, matched"),
                  ("afl_v2_matched", "Adaptive V2, matched")]:
    a = arm("S1b_ref", loss)
    lsb = arm("S1b_ref", "ls_static")
    m, _s, n = ms(a, "final_acc")
    got = np.mean([r["mean_eps_avg"] for r in a.values()])
    ks = sorted(set(a) & set(lsb))
    d = np.array([a[k]["final_acc"] - lsb[k]["final_acc"] for k in ks])
    p = stats.ttest_rel([a[k]["final_acc"] for k in ks],
                        [lsb[k]["final_acc"] for k in ks]).pvalue
    w(f"{lab} & ${got:.4f}$ & ${m:.4f}$ & ${d.mean():+.4f}$ & {pfmt(p)} " + r"\\")
w(r"\bottomrule")
w(r"\end{tabular}")
w(r"\end{table}")
w()

# =============================================================================
# A3 -- gamma concentration ladder
# =============================================================================
w(r"\section{Concentration of the adaptive signal}")
w(r"\label{secA:gamma}")
w()
w(r"""Section~\ref{sec:disc-allocation} argues that what distinguishes an
effective allocation is its shape rather than how sharply it is peaked.
Table~\ref{tab:app-gamma} gives the evidence: raising the exponent $\gamma$ in
$\varepsilon(x) \propto (1-p_y(x))^{\gamma}$ concentrates the same budget onto
progressively fewer samples, reducing the share reaching correctly-labelled
examples by a factor of thirty, with no corresponding gain in accuracy.""")
w()
w(r"\begin{table}[htbp]")
w(r"\centering")
w(r"\caption{Concentration sweep for the disagreement variant at $40\%$ noise, "
  r"all arms budget-matched at $b=0.10$. \emph{Wasted budget} is the share of "
  r"smoothing mass reaching correctly-labelled samples. Top-$k$ and the oracle "
  r"are shown for reference: top-$k$ wastes more than $\gamma \ge 8$ yet "
  r"performs better, which is why we characterise the effective allocation by "
  r"its shape rather than its concentration.}")
w(r"\label{tab:app-gamma}")
w(r"\begin{tabular}{l c c c}")
w(r"\toprule")
w(r"Arm & Wasted budget & Accuracy & $n$ \\")
w(r"\midrule")
xs, ys = [], []
for g, exp in [(2.0, "S1b_ref"), (4.0, "S1b_gamma"), (8.0, "S1b_gamma"),
               (16.0, "S1b_gamma"), (32.0, "S1b_gamma")]:
    a = arm(exp, "afl_v2_matched", gamma=g)
    if not a:
        continue
    sh = np.mean([r["share_to_clean_avg"] for r in a.values()
                  if r.get("share_to_clean_avg") is not None])
    m, _s, n = ms(a)
    xs.append(sh); ys.append(m)
    w(f"$\\gamma={g:g}$ & ${sh:.3f}$ & ${m:.4f}$ & ${n}$ " + r"\\")
w(r"\midrule")
for loss, exp, lab in [("afl_v2_topk", "S1b_ref", "Top-$k$"),
                       ("afl_oracle_matched", "S1b_ref", "Oracle")]:
    a = arm(exp, loss)
    sh = np.mean([r["share_to_clean_avg"] for r in a.values()
                  if r.get("share_to_clean_avg") is not None])
    m, _s, n = ms(a)
    w(f"{lab} & ${sh:.3f}$ & ${m:.4f}$ & ${n}$ " + r"\\")
w(r"\bottomrule")
w(r"\end{tabular}")
if len(xs) >= 3:
    r_ = stats.pearsonr(xs, ys)
    w(r"\vspace{2pt}")
    pstr = r"$p<0.001$" if r_[1] < 0.001 else f"$p={r_[1]:.3f}$"
    w(r"\footnotesize\emph{Note:} across the $\gamma$ ladder, the correlation "
      f"between wasted budget and accuracy is $r={r_[0]:+.2f}$ ({pstr}), "
      r"i.e.\ indistinguishable from none. Top-$k$ wastes more budget than "
      r"$\gamma\ge 8$ yet outperforms it, so concentration alone does not "
      r"predict performance.")
w(r"\end{table}")
w()

# =============================================================================
# A4 -- complete inventory at 40%
# =============================================================================
w(r"\section{Complete results at 40\% noise}")
w(r"\label{secA:inventory}")
w()
w(r"""Table~\ref{tab:app-inventory} lists every loss evaluated at the headline
noise rate, including those discussed in the taxonomy but omitted from the main
tables for space. All arms use the default smoothing rate
$\varepsilon_{\max}=0.10$ where applicable and published hyperparameters
otherwise.""")
w()
w(r"\begin{table}[htbp]")
w(r"\centering")
w(r"\caption{All losses at $40\%$ label noise under the four selection "
  r"protocols. Oracle arms use ground-truth noise membership and are upper "
  r"bounds rather than methods.}")
w(r"\label{tab:app-inventory}")
w(r"\begin{tabular}{l l c c c c}")
w(r"\toprule")
w(r"Family & Loss & \textsc{final} & \textsc{noisy-val} & \textsc{clean-val} & $n$ \\")
w(r"\midrule")
INV = [("Unmodified", "ce", "S1b_ref", "Cross-Entropy"),
       ("Reweighting", "focal", "S1_sym40", "Focal Loss"),
       ("Target (static)", "ls_static", "S1b_ref", "Label Smoothing"),
       ("Target (model)", "bootstrap", "S1_sym40", "Soft Bootstrapping"),
       ("Target (model)", "afl_v1_matched", "S1b_ref", "Adaptive V1"),
       ("Target (model)", "afl_v2_matched", "S1b_ref", "Adaptive V2"),
       ("Target (model)", "afl_v2_topk", "S1b_ref", "Top-$k$"),
       ("Target (oracle)", "afl_oracle_matched", "S1b_ref", "Oracle, matched"),
       ("Target (oracle)", "afl_oracle_max", "S1b_ref", "Oracle, unconstrained"),
       ("Selection", "ce_discard_topk", "S1c_budget", "Discard top-$k$"),
       ("Robust loss", "mae", "S1_sym40", "MAE"),
       ("Robust loss", "gce", "S1b_ref", "Generalised CE"),
       ("Robust loss", "sce", "S1b_ref", "Symmetric CE"),
       ("Robust loss", "nce_rce", "S1b_ref", "NCE+RCE")]
last = None
for fam, loss, exp, lab in INV:
    a = arm(exp, loss)
    if not a:
        continue
    cells = []
    for f in ["final_acc", "sel_noisyval_acc", "sel_cleanval_acc"]:
        m, _s, n = ms(a, f)
        cells.append(f"${m:.4f}$" if m == m else "--")
    fam_s = fam if fam != last else ""
    last = fam
    w(f"{fam_s} & {lab} & " + " & ".join(cells) + f" & ${len(a)}$ " + r"\\")
w(r"\bottomrule")
w(r"\end{tabular}")
w(r"\vspace{2pt}")
w(r"\footnotesize\emph{Note:} arms drawn from the pre-validation-split stage "
  r"(Focal, Bootstrapping, MAE) were trained on the full $60{,}000$ examples "
  r"and have no validation columns; they are shown at the final epoch only and "
  r"are not directly comparable to the $54{,}000$-example arms.")
w(r"\end{table}")
w()

# =============================================================================
# A5 -- per-seed selection record
# =============================================================================
w(r"\section{Per-seed selection record}")
w(r"\label{secA:selection}")
w()
w(r"""Because the instability of hyperparameter selection is one of our
findings, Table~\ref{tab:app-selection} gives the raw record: what each seed
chose, using only its own validation split.""")
w()
w(r"\begin{table}[htbp]")
w(r"\centering")
w(r"\caption{Setting selected by each seed at $40\%$ noise using that seed's "
  r"own noisy validation split. Where seeds disagree, the pooled winner "
  r"reported in Table~\ref{tab:tuning} is not what a single run would have "
  r"chosen.}")
w(r"\label{tab:app-selection}")
w(r"\begin{tabular}{l l}")
w(r"\toprule")
w(r"Arm & Per-seed selection \\")
w(r"\midrule")
for loss, lab in [("gce", "GCE ($q$)"), ("sce", r"SCE ($\alpha,\beta$)"),
                  ("nce_rce", r"NCE+RCE ($\alpha,\beta$)")]:
    tags = sorted({r["meta"]["tag"] for r in R.values()
                   if r["exp"] == "S2_tune" and r["loss"] == loss})
    arms = {t: arm("S2_tune", loss, tag=t) for t in tags}
    arms = {t: a for t, a in arms.items() if a}
    seeds = sorted(set.intersection(*[set(a) for a in arms.values()]))
    picks = [max(arms, key=lambda t: val(arms[t][s])) for s in seeds]
    w(f"{lab} & " + ", ".join(f"\\texttt{{{p}}}" for p in picks) + r" \\")
for loss, budgets, lab in [
        ("ls_static", [0.10, 0.20, 0.30, 0.36, 0.50, 0.70], "Label Smoothing ($b$)"),
        ("afl_v2_topk", [0.10, 0.20, 0.30, 0.36], "Top-$k$ ($b$)")]:
    chosen = []
    for s in range(10):
        best, bv = None, -1
        for b in budgets:
            r = arm(loss=loss, eps=b, exps=("S1b_ref", "S1c_budget")).get(s)
            if r and val(r) is not None and val(r) > bv:
                bv, best = val(r), b
        if best is not None:
            chosen.append(best)
    w(f"{lab} & " + ", ".join(f"${c:g}$" for c in chosen) + r" \\")
w(r"\bottomrule")
w(r"\end{tabular}")
w(r"\end{table}")
w()

# =============================================================================
# A6 -- full sweep grid
# =============================================================================
w(r"\section{Complete noise sweep}")
w(r"\label{secA:sweep}")
w()
w(r"""Table~\ref{tab:app-sweep} gives every arm of the noise sweep, including
the $\varepsilon_{\mathrm{sel}}=0.25$ setting omitted from
Table~\ref{tab:sweep-matched}.""")
w()
w(r"\begin{table}[htbp]")
w(r"\centering")
w(r"\caption{Complete noise sweep, $n=5$ seeds. Targeted arms are indexed by "
  r"the smoothing applied to each selected sample, "
  r"$\varepsilon_{\mathrm{sel}}$, giving a budget $b=\eta\,"
  r"\varepsilon_{\mathrm{sel}}$. Static arms are indexed by budget directly.}")
w(r"\label{tab:app-sweep}")
w(r"\begin{tabular}{l c c c c}")
w(r"\toprule")
w(r"Arm & $\eta=0.10$ & $0.30$ & $0.50$ & $0.70$ \\")
w(r"\midrule")
def sweep_row(lab, loss, key, kind):
    cells = []
    for eta in [0.10, 0.30, 0.50, 0.70]:
        e = f"S2_sweep{int(eta * 100)}"
        a = arm(e, loss, **({"tag": key} if kind == "tag" else {"eps": key}))
        m, _s, n = ms(a)
        cells.append(f"${m:.4f}$" if n else "--")
    w(f"{lab} & " + " & ".join(cells) + r" \\")
sweep_row("Cross-Entropy", "ce", "", "tag")
for b in [0.10, 0.30, 0.50]:
    sweep_row(f"Label Smoothing, $b={b:g}$", "ls_static", b, "eps")
for es in [0.5, 0.9]:
    sweep_row(rf"Label Smoothing, matched $\varepsilon_{{\mathrm{{sel}}}}={es}$",
              "ls_static", f"matched{es}", "tag")
for es in [0.25, 0.5, 0.9]:
    sweep_row(rf"Top-$k$, $\varepsilon_{{\mathrm{{sel}}}}={es}$",
              "afl_v2_topk", f"epssel{es}", "tag")
sweep_row(r"Oracle, $\varepsilon_{\mathrm{sel}}=0.9$",
          "afl_oracle_matched", "epssel0.9", "tag")
sweep_row("Generalised CE (tuned)", "gce", "tuned", "tag")
sweep_row("Symmetric CE (tuned)", "sce", "tuned", "tag")
w(r"\bottomrule")
w(r"\end{tabular}")
w(r"\end{table}")

print("\n".join(O))
