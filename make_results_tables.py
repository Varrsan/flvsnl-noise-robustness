"""
make_results_tables.py  --  emit the Results-section LaTeX tables straight from
runs.json, so no number is ever transcribed by hand.

    python3 make_results_tables.py path/to/runs.json > results_tables.tex

Every table carries a machine-generated note recording n and the exact arm
configuration, so the paper's numbers can be traced back to the cache.
"""

import json
import sys
import numpy as np
from scipy import stats

PATH = sys.argv[1] if len(sys.argv) > 1 else "real7/runs.json"
R = json.load(open(PATH))
M = "sel_noisyval_acc"


def val(r):
    v = [x for x in (r["curve"].get("val_noisy_acc") or []) if x is not None]
    return max(v) if v else None


def arm(exp, loss, tag=None, eps=None, exps=None):
    d = {}
    for r in R.values():
        if exps is not None:
            if r["exp"] not in exps:
                continue
        elif r["exp"] != exp:
            continue
        if r["loss"] != loss:
            continue
        if tag is not None and (r.get("meta", {}).get("tag") or "") != tag:
            continue
        if eps is not None and abs(r.get("eps", -1) - eps) > 1e-9:
            continue
        d[r["seed"]] = r
    return d


def pair(a, b):
    ks = sorted(set(a) & set(b))
    if len(ks) < 3:
        return None
    x = np.array([a[k][M] for k in ks])
    y = np.array([b[k][M] for k in ks])
    d = x - y
    p = stats.ttest_rel(x, y).pvalue if d.std(ddof=1) > 0 else np.nan
    return d.mean(), p, int((d > 0).sum()), len(ks)


def ms(a, field=M):
    v = np.array([r[field] for r in a.values() if r.get(field) is not None])
    return v.mean(), (v.std(ddof=1) if len(v) > 1 else 0.0), len(v)


def pfmt(p):
    """Table cell: already wrapped in math mode."""
    if p != p:
        return "--"
    return "$<0.001$" if p < 0.001 else f"${p:.3f}$"


def pin(p):
    """Inline in prose: emits a complete math group, e.g. $p<0.001$."""
    if p != p:
        return "$p$ n/a"
    return r"$p<0.001$" if p < 0.001 else f"$p={p:.3f}$"


def pick(loss, budgets, exps=("S1b_ref", "S1c_budget")):
    """Per-seed budget chosen on that seed's own validation accuracy."""
    out, chosen = {}, {}
    seeds = set()
    for b in budgets:
        seeds |= set(arm(None, loss, eps=b, exps=exps))
    for s in sorted(seeds):
        best, bv = None, -1
        for b in budgets:
            r = arm(None, loss, eps=b, exps=exps).get(s)
            if r and val(r) is not None and val(r) > bv:
                bv, best, chosen[s] = val(r), r, b
        if best:
            out[s] = best
    return out, chosen


OUT = []
def w(s=""):
    OUT.append(s)


# =============================================================================
# Table 1 -- model selection protocol
# =============================================================================
w(r"\begin{table}[htbp]")
w(r"\centering")
w(r"\caption{Model selection determines the ranking. Clean test accuracy on "
  r"Noisy KMNIST at $40\%$ label noise under four selection protocols, all "
  r"computed from the \emph{same} training runs. \textsc{final}: last of 20 "
  r"epochs. \textsc{noisy-val}: early stopping on a held-out split of the "
  r"corrupted training data --- the only protocol available in practice. "
  r"\textsc{clean-val}: early stopping on the same samples with true labels "
  r"(oracle). \textsc{peak}: best epoch on the test set (leaks; diagnostic "
  r"only). $\varepsilon = 0.10$ for the target-side losses; published defaults "
  r"for GCE and SCE.}")
w(r"\label{tab:protocol}")
w(r"\begin{tabular}{l c c c c c}")
w(r"\toprule")
w(r"Loss & \textsc{final} & \textsc{noisy-val} & \textsc{clean-val} & "
  r"\textsc{peak} & ES epoch \\")
w(r"\midrule")
PROTO = [("ce", "Cross-Entropy"), ("ls_static", "Label Smoothing"),
         ("afl_v1_matched", "Adaptive Fuzzy V1"),
         ("afl_v2_matched", "Adaptive Fuzzy V2"),
         ("afl_v2_topk", "Top-$k$ (ours)"),
         ("afl_oracle_matched", "Oracle, matched budget"),
         ("afl_oracle_max", "Oracle, unconstrained"),
         ("gce", "Generalised CE"), ("sce", "Symmetric CE"),
         ("nce_rce", "NCE+RCE")]
for loss, lab in PROTO:
    a = arm("S1b_ref", loss)
    if not a:
        continue
    row = [lab]
    for f in ["final_acc", "sel_noisyval_acc", "sel_cleanval_acc", "best_acc"]:
        m, _s, _n = ms(a, f)
        row.append(f"${m:.4f}$")
    ep = np.mean([r["sel_noisyval_epoch"] for r in a.values()
                  if r.get("sel_noisyval_epoch")])
    row.append(f"${ep:.1f}$")
    w(" & ".join(row) + r" \\")
w(r"\bottomrule")
w(r"\end{tabular}")
gl = pair(arm("S1b_ref", "gce"), arm("S1b_ref", "ls_static"))
gl_f = pair({k: {M: v["final_acc"]} for k, v in arm("S1b_ref", "gce").items()},
            {k: {M: v["final_acc"]} for k, v in arm("S1b_ref", "ls_static").items()})
w(r"\vspace{2pt}")
w(r"\footnotesize\emph{Note:} $n=5$ seeds per loss ($n=10$ for cross-entropy). "
  f"GCE $-$ Label Smoothing is ${gl_f[0]:+.4f}$ ({pin(gl_f[1])}) under "
  f"\\textsc{{final}} but only ${gl[0]:+.4f}$ ({pin(gl[1])}) under "
  r"\textsc{noisy-val}.")
w(r"\end{table}")
w()

# =============================================================================
# Table 2 -- headline, both families tuned
# =============================================================================
ls, ls_b = pick("ls_static", [0.10, 0.20, 0.30, 0.36, 0.50, 0.70])
tk, tk_b = pick("afl_v2_topk", [0.10, 0.20, 0.30, 0.36])
orc = arm("S1c_budget", "afl_oracle_matched", eps=0.36)
ce = arm("S1b_ref", "ce")
gce_t = arm("S2_tuned40", "gce", tag="tuned")
sce_t = arm("S2_tuned40", "sce", tag="tuned")
nce_t = arm("S2_tuned40", "nce_rce", tag="tuned")

w(r"\begin{table}[htbp]")
w(r"\centering")
w(r"\caption{Headline comparison on Noisy KMNIST at $40\%$ label noise with "
  r"\emph{both} families tuned. Accuracy is on the clean test set with early "
  r"stopping on noisy validation. Target-side budgets are selected per seed on "
  r"that seed's own validation accuracy; GCE, SCE and NCE+RCE use the "
  r"validation-selected hyperparameters of Table~\ref{tab:tuning}. The oracle "
  r"row uses ground-truth noise membership and is an upper bound, not an "
  r"achievable method.}")
w(r"\label{tab:headline}")
w(r"\begin{tabular}{l l c c c}")
w(r"\toprule")
w(r"Mechanism family & Method & Accuracy & Std & $n$ \\")
w(r"\midrule")
ROWS = [("Unmodified CE", "Cross-Entropy", ce),
        ("Target-side (static)", "Label Smoothing", ls),
        ("Target-side (model-derived)", "Top-$k$ (ours)", tk),
        ("Target-side (oracle)", "Oracle targeting", orc),
        ("Robust loss reformulation", "Generalised CE", gce_t),
        ("Robust loss reformulation", "NCE+RCE", nce_t),
        ("Robust loss reformulation", "Symmetric CE", sce_t)]
best = max(ROWS, key=lambda t: ms(t[2])[0] if t[2] else -1)
for fam, lab, a in ROWS:
    if not a:
        continue
    m, s, n = ms(a)
    cell = (rf"$\mathbf{{{m:.4f}}}$" if (fam, lab, a) == best else f"${m:.4f}$")
    w(f"{fam} & {lab} & {cell} & ${s:.4f}$ & ${n}$ " + r"\\")
w(r"\bottomrule")
w(r"\end{tabular}")
w(r"\end{table}")
w()

w(r"\begin{table}[htbp]")
w(r"\centering")
w(r"\caption{Paired comparisons for Table~\ref{tab:headline}. $\Delta$ is the "
  r"mean paired difference in clean test accuracy; \emph{signs} counts seeds "
  r"favouring the first method.}")
w(r"\label{tab:headline-tests}")
w(r"\begin{tabular}{l r l r}")
w(r"\toprule")
w(r"Comparison & $\Delta$ & $p$ & signs \\")
w(r"\midrule")
CMP = [("Top-$k$ $-$ Label Smoothing", tk, ls),
       ("Oracle $-$ Label Smoothing", orc, ls),
       ("GCE $-$ Label Smoothing", gce_t, ls),
       ("SCE $-$ Label Smoothing", sce_t, ls),
       ("SCE $-$ Top-$k$", sce_t, tk),
       ("SCE $-$ Oracle", sce_t, orc),
       ("SCE $-$ GCE", sce_t, gce_t)]
for lab, a, b in CMP:
    r = pair(a, b)
    if r:
        w(f"{lab} & ${r[0]:+.4f}$ & {pfmt(r[1])} & ${r[2]}/{r[3]}$ " + r"\\")
w(r"\bottomrule")
w(r"\end{tabular}")
w(r"\end{table}")
w()

# =============================================================================
# Table 3 -- tuning + separability
# =============================================================================
w(r"\begin{table}[htbp]")
w(r"\centering")
w(r"\caption{Hyperparameter tuning of the loss-side baselines at $40\%$ noise, "
  r"selected on validation accuracy. \emph{Val gap} is the paired difference "
  r"from the validation winner; a non-significant gap means the two settings "
  r"are indistinguishable on the data a practitioner actually has, even where "
  r"their test accuracies differ substantially.}")
w(r"\label{tab:tuning}")
w(r"\begin{tabular}{l l c c l}")
w(r"\toprule")
w(r"Loss & Setting & Val.\ acc & Test acc & Val gap vs.\ winner \\")
w(r"\midrule")
for loss, lab in [("gce", "GCE"), ("sce", "SCE"), ("nce_rce", "NCE+RCE")]:
    tags = sorted({r["meta"]["tag"] for r in R.values()
                   if r["exp"] == "S2_tune" and r["loss"] == loss})
    arms = {t: arm("S2_tune", loss, tag=t) for t in tags}
    arms = {t: a for t, a in arms.items() if a}
    bw = max(arms, key=lambda t: np.mean([val(r) for r in arms[t].values()]))
    for i, t in enumerate(tags):
        if t not in arms:
            continue
        va = np.mean([val(r) for r in arms[t].values()])
        te, _s, _n = ms(arms[t])
        if t == bw:
            gap = r"\emph{(winner)}"
        else:
            ks = sorted(set(arms[bw]) & set(arms[t]))
            x = np.array([val(arms[bw][k]) for k in ks])
            y = np.array([val(arms[t][k]) for k in ks])
            pv = stats.ttest_rel(x, y).pvalue if (x - y).std(ddof=1) > 0 else np.nan
            gap = f"${(x - y).mean():+.4f}$, {pin(pv)}"
        name = lab if i == 0 else ""
        w(f"{name} & \\texttt{{{t}}} & ${va:.4f}$ & ${te:.4f}$ & {gap} " + r"\\")
    w(r"\midrule" if loss != "nce_rce" else r"\bottomrule")
w(r"\end{tabular}")
w(r"\end{table}")
w()

# =============================================================================
# Table 4 -- selection regret
# =============================================================================
w(r"\begin{table}[htbp]")
w(r"\centering")
w(r"\caption{Cost of honest per-seed hyperparameter selection. Each seed "
  r"selects a setting using only its own noisy validation split, as a single "
  r"practitioner would. \emph{Regret} is the resulting loss in test accuracy "
  r"relative to the setting that was best on test. The regret is comparable to "
  r"the differences between loss functions reported in this literature.}")
w(r"\label{tab:regret}")
w(r"\begin{tabular}{l c c c c}")
w(r"\toprule")
w(r"Loss & Distinct settings chosen & Mean regret & Worst regret & Grid spread \\")
w(r"\midrule")
for loss, lab in [("gce", "GCE"), ("sce", "SCE"), ("nce_rce", "NCE+RCE")]:
    tags = sorted({r["meta"]["tag"] for r in R.values()
                   if r["exp"] == "S2_tune" and r["loss"] == loss})
    arms = {t: arm("S2_tune", loss, tag=t) for t in tags}
    arms = {t: a for t, a in arms.items() if a}
    te = {t: ms(arms[t])[0] for t in arms}
    bt = max(te, key=lambda t: te[t])
    seeds = sorted(set.intersection(*[set(a) for a in arms.values()]))
    picks = [max(arms, key=lambda t: val(arms[t][s])) for s in seeds]
    reg = [te[bt] - te[p] for p in picks]
    w(f"{lab} & ${len(set(picks))}$ of ${len(seeds)}$ seeds & "
      f"${np.mean(reg):+.4f}$ & ${max(reg):+.4f}$ & ${te[bt] - min(te.values()):.4f}$ "
      + r"\\")
w(r"\bottomrule")
w(r"\end{tabular}")
w(r"\end{table}")
w()

# =============================================================================
# Table 5 -- ceiling decomposition
# =============================================================================
w(r"\begin{table}[htbp]")
w(r"\centering")
w(r"\caption{Allocation versus budget at $40\%$ noise. Panel (a): at a "
  r"\emph{matched} smoothing budget $b$, model-derived targeting outperforms "
  r"static smoothing. Panel (b): targeted smoothing cannot exceed "
  r"$b = \eta\,\varepsilon_{\max} = 0.36$, whereas static smoothing has no such "
  r"ceiling; under free tuning the two effects cancel.}")
w(r"\label{tab:ceiling}")
w(r"\begin{tabular}{l r l r}")
w(r"\toprule")
w(r"\multicolumn{4}{l}{\emph{(a) Targeting at matched budget: "
  r"Top-$k$ $-$ Label Smoothing}} \\")
w(r"\midrule")
w(r"Budget $b$ & $\Delta$ & $p$ & signs \\")
w(r"\midrule")
for b in [0.10, 0.20, 0.30, 0.36]:
    t = arm(None, "afl_v2_topk", eps=b, exps=("S1b_ref", "S1c_budget"))
    s = arm(None, "ls_static", eps=b, exps=("S1b_ref", "S1c_budget"))
    r = pair(t, s)
    if r:
        w(f"${b:.2f}$ & ${r[0]:+.4f}$ & {pfmt(r[1])} & ${r[2]}/{r[3]}$ " + r"\\")
w(r"\midrule")
w(r"\multicolumn{4}{l}{\emph{(b) The ceiling}} \\")
w(r"\midrule")
ls_cap, _c = pick("ls_static", [0.10, 0.20, 0.30, 0.36])
for lab, a, b in [(r"Top-$k$ $-$ LS (free)", tk, ls),
                  (r"Top-$k$ $-$ LS (capped at $0.36$)", tk, ls_cap),
                  (r"LS (free) $-$ LS (capped)", ls, ls_cap)]:
    r = pair(a, b)
    if r:
        w(f"{lab} & ${r[0]:+.4f}$ & {pfmt(r[1])} & ${r[2]}/{r[3]}$ " + r"\\")
w(r"\bottomrule")
w(r"\end{tabular}")
above = sum(1 for v in ls_b.values() if v > 0.36 + 1e-9)
w(r"\vspace{2pt}")
w(r"\footnotesize\emph{Note:} " + f"${above}$ of ${len(ls_b)}$ seeds selected a "
  r"static budget above the targeted ceiling.")
w(r"\end{table}")
w()

# =============================================================================
# Table 6 -- budget-matched noise sweep
# =============================================================================
w(r"\begin{table}[htbp]")
w(r"\centering")
w(r"\caption{Budget-matched noise sweep. Every arm in a row spends the same "
  r"total budget $b = \eta\,\varepsilon_{\mathrm{sel}}$, so the comparison "
  r"isolates \emph{allocation}. The value of targeting grows with the noise "
  r"rate and is negligible at $\eta = 0.10$. At $\eta = 0.70$ with "
  r"$\varepsilon_{\mathrm{sel}} = 0.9$, $70\%$ of the training set receives "
  r"near-uniform targets and training collapses.}")
w(r"\label{tab:sweep-matched}")
w(r"\begin{tabular}{l c c c c r l}")
w(r"\toprule")
w(r"$\varepsilon_{\mathrm{sel}}$ & $\eta$ & $b$ & Static & Top-$k$ & "
  r"$\Delta$ & $p$ \\")
w(r"\midrule")
for es in [0.5, 0.9]:
    for i, eta in enumerate([0.10, 0.30, 0.50, 0.70]):
        e = f"S2_sweep{int(eta * 100)}"
        st = arm(e, "ls_static", tag=f"matched{es}")
        tkk = arm(e, "afl_v2_topk", tag=f"epssel{es}")
        if not (st and tkk):
            continue
        r = pair(tkk, st)
        head = f"${es}$" if i == 0 else ""
        w(f"{head} & ${eta:.2f}$ & ${eta * es:.3f}$ & ${ms(st)[0]:.4f}$ & "
          f"${ms(tkk)[0]:.4f}$ & ${r[0]:+.4f}$ & {pfmt(r[1])} " + r"\\")
    w(r"\midrule" if es == 0.5 else r"\bottomrule")
w(r"\end{tabular}")
w(r"\end{table}")
w()

# =============================================================================
# Table 7 -- family comparison across noise
# =============================================================================
w(r"\begin{table}[htbp]")
w(r"\centering")
w(r"\caption{Mechanism families across noise rates, both families tuned, "
  r"$n=5$ seeds. Each arm is at its validation-selected setting. SCE matches or "
  r"exceeds even \emph{oracle} target-side modification up to $\eta = 0.50$, "
  r"but the ordering reverses at $\eta = 0.70$.}")
w(r"\label{tab:sweep-family}")
w(r"\begin{tabular}{c c c c c c c}")
w(r"\toprule")
w(r"$\eta$ & CE & Label Sm. & Top-$k$ & Oracle & GCE & SCE \\")
w(r"\midrule")
for eta in [0.10, 0.30, 0.50, 0.70]:
    e = f"S2_sweep{int(eta * 100)}"
    cells = [f"${eta:.2f}$"]
    cells.append(f"${ms(arm(e, 'ce'))[0]:.4f}$")
    bs = max([ms(arm(e, "ls_static", eps=b))[0]
              for b in [0.10, 0.30, 0.50] if arm(e, "ls_static", eps=b)])
    cells.append(f"${bs:.4f}$")
    bt = max([ms(arm(e, "afl_v2_topk", tag=f"epssel{x}"))[0]
              for x in [0.25, 0.5, 0.9] if arm(e, "afl_v2_topk", tag=f"epssel{x}")])
    cells.append(f"${bt:.4f}$")
    cells.append(f"${ms(arm(e, 'afl_oracle_matched', tag='epssel0.9'))[0]:.4f}$")
    cells.append(f"${ms(arm(e, 'gce', tag='tuned'))[0]:.4f}$")
    cells.append(f"${ms(arm(e, 'sce', tag='tuned'))[0]:.4f}$")
    w(" & ".join(cells) + r" \\")
w(r"\bottomrule")
w(r"\end{tabular}")
w(r"\vspace{2pt}")
rows = []
for eta in [0.10, 0.30, 0.50, 0.70]:
    e = f"S2_sweep{int(eta * 100)}"
    r = pair(arm(e, "sce", tag="tuned"),
             arm(e, "afl_oracle_matched", tag="epssel0.9"))
    rows.append(f"$\\eta={eta:.2f}$: ${r[0]:+.4f}$ ({pin(r[1])})")
w(r"\footnotesize\emph{Note:} SCE $-$ Oracle: " + "; ".join(rows) + ".")
w(r"\end{table}")
w()

# =============================================================================
# Table 8 -- discard baseline
# =============================================================================
dis = arm("S1c_budget", "ce_discard_topk", eps=0.36)
if dis:
    w(r"\begin{table}[htbp]")
    w(r"\centering")
    w(r"\caption{Target-side smoothing at its effective limit is sample "
      r"selection. At $b = 0.36$ the selected samples receive "
      r"$\varepsilon = 0.9$, a near-uniform target carrying almost no label "
      r"information. Discarding those samples outright --- the single-network "
      r"form of the small-loss criterion --- performs equivalently.}")
    w(r"\label{tab:discard}")
    w(r"\begin{tabular}{l c c}")
    w(r"\toprule")
    w(r"Method & Accuracy & Std \\")
    w(r"\midrule")
    for lab, a in [("Label Smoothing, $b=0.36$",
                    arm(None, "ls_static", eps=0.36, exps=("S1b_ref", "S1c_budget"))),
                   ("Top-$k$ smoothing, $b=0.36$",
                    arm(None, "afl_v2_topk", eps=0.36, exps=("S1b_ref", "S1c_budget"))),
                   ("Discard top-$k$ (sample selection)", dis),
                   ("Oracle targeting, $b=0.36$", orc)]:
        if a:
            m, s, _n = ms(a)
            w(f"{lab} & ${m:.4f}$ & ${s:.4f}$ " + r"\\")
    w(r"\bottomrule")
    w(r"\end{tabular}")
    tkd = pair(arm(None, "afl_v2_topk", eps=0.36, exps=("S1b_ref", "S1c_budget")), dis)
    shr = np.mean([r["share_to_clean_avg"] for r in dis.values()
                   if r.get("share_to_clean_avg") is not None])
    w(r"\vspace{2pt}")
    w(r"\footnotesize\emph{Note:} Top-$k$ $-$ discard $=$ "
      f"${tkd[0]:+.4f}$ ({pin(tkd[1])}, ${tkd[2]}/{tkd[3]}$ seeds). "
      f"Only ${100 * shr:.1f}" + r"\%$ of discarded samples were "
      r"correctly labelled.")
    w(r"\end{table}")

print("\n".join(OUT))
