"""Emit the signal-diagnostics table for the Discussion, from the run cache."""
import json, sys, numpy as np
R = json.load(open(sys.argv[1] if len(sys.argv) > 1 else "real7/runs.json"))

rs = [r for r in R.values() if r["exp"] == "S1b_ref" and r["loss"] == "ls_static"
      and r.get("diagnostics")]
tk = [r for r in R.values() if r["exp"] == "S1b_ref" and r["loss"] == "afl_v2_topk"]
share = np.array([r["curve"]["share_to_clean"] for r in tk], dtype=float).mean(0)

EP = [1, 2, 4, 6, 8, 10, 14, 20]
rows = {}
for e in EP:
    ds = [d for r in rs for d in r["diagnostics"]
          if d["epoch"] == e and "auroc_entropy" in d]
    if ds:
        rows[e] = (np.mean([d["auroc_entropy"] for d in ds]),
                   np.mean([d["auroc_disagreement"] for d in ds]))

O = []
O.append(r"\begin{table}[htbp]")
O.append(r"\centering")
O.append(r"\caption{Quality of the model's own noise signal during training at "
         r"$40\%$ label noise. AUROC is for separating mislabelled from "
         r"correctly-labelled training samples. \emph{Disagreement} is "
         r"$1 - p_y(x)$, the signal used by our top-$k$ variant; it is "
         r"order-equivalent to the small-loss criterion and so shares its AUROC. "
         r"\emph{Wasted budget} is the share of top-$k$'s smoothing mass that "
         r"lands on correctly-labelled samples. Early stopping selects epoch "
         r"$4$--$6$ (Table~\ref{tab:protocol}).}")
O.append(r"\label{tab:signal}")
O.append(r"\begin{tabular}{c c c c}")
O.append(r"\toprule")
O.append(r"Epoch & AUROC (entropy) & AUROC (disagreement) & Wasted budget \\")
O.append(r"\midrule")
for e in EP:
    if e not in rows:
        continue
    ent, dis = rows[e]
    O.append(f"${e}$ & ${ent:.3f}$ & ${dis:.3f}$ & ${share[e-1]:.3f}$ " + r"\\")
O.append(r"\bottomrule")
O.append(r"\end{tabular}")
O.append(r"\end{table}")
print("\n".join(O))
