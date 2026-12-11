"""
flvsnl_stage1c.py  --  Stage 1c: separating ALLOCATION from BUDGET.

Run after:
    %run -i flvsnl_core.py
    %run -i flvsnl_sanity.py       # must be 45 passed, 0 failed
    %run -i flvsnl_stage1c.py
    %run -i flvsnl_analyze1c.py

WHY THIS STAGE EXISTS
---------------------
Stage 1b established that ALLOCATION SHAPE matters: top-k, using only the
model's own ranking, is statistically indistinguishable from the oracle at a
matched smoothing budget (delta = +0.0013, p = 0.59) and beats static Label
Smoothing by +0.0104 (p = 0.021).

It also produced one number we CANNOT yet interpret. The unconstrained oracle
beat the matched oracle by +0.0226 (p = 0.0005) -- but it was spending a mean
epsilon of 0.36 against everyone else's 0.10. That is the same confound that
sank the first draft, reappearing in the arm I designed. We do not know whether
the extra gain came from TARGETING or simply from a LARGER BUDGET, because
nobody has run flat Label Smoothing at 0.36.

Stage 1c runs the full grid: three allocation strategies x four budgets. That
turns a single ambiguous number into a two-factor decomposition.

  budget b   = mean epsilon over the training set (what is spent)
  allocation = how that budget is distributed (where it is spent)

    static  -- every sample gets b                     (no targeting)
    top-k   -- top 40% by disagreement get b/0.4       (model's own ranking)
    oracle  -- mislabelled samples get b/0.4           (ground truth)

At every budget, oracle - static is the value of perfect targeting, and
top-k - static is how much of it the model's own signal recovers.

THE CEILING, AND WHY THE GRID STOPS AT 0.36
  top-k and oracle place b/0.4 on each selected sample, and epsilon is capped
  at 0.9 (beyond that the target would be worse than uniform). So the largest
  budget they can honestly deliver is 0.4 x 0.9 = 0.36. Past it the clamp bites
  and the arm is no longer mean-matched. run_single prints a WARN if you ask for
  more; if you see that warning, check mean_eps_avg before trusting the point.
  Static has no such ceiling, so it is swept further to find its own turnover.

  A useful consistency check falls out of this: oracle at b = 0.36 is
  mathematically identical to Stage 1b's afl_oracle_max. Sanity check 17
  verifies it, and the two should land on top of each other in the results.

THE DISCARD BASELINE, AND WHY IT IS HERE
  At b = 0.36 the selected samples receive epsilon = 0.9, i.e. an almost
  uniform target carrying essentially no label information. That is
  functionally the same intervention as dropping the sample. So this stage also
  runs ce_discard_topk: plain cross-entropy with the top 40% by disagreement
  removed, which is the single-network form of the small-loss criterion behind
  Co-teaching and DivideMix.

  This is deliberate. If high-budget top-k matches the discard baseline, the
  honest reading is that target-side adaptivity, pushed to its effective limit,
  CONVERGES ON SAMPLE SELECTION. Stated plainly and cited, that unifies two of
  the paper's four mechanism families and is a genuine contribution. Left
  unstated, a reviewer will call it reinvention. Running the baseline is what
  gives us the right to make the claim.

WHAT COMES BACK FROM STAGE 1b IS REUSED
  The b = 0.10 points for static, top-k and oracle already exist in S1b_ref, and
  the analysis pulls them from the cache. Do not re-run them.

COST: 55 runs, roughly 4 GPU-hours at ~250 s/run.
"""

import numpy as np
import torch
from torchvision import datasets, transforms

# =============================================================================
# CONFIG
# =============================================================================

DRY_RUN = True          # leave True first: counts runs, trains nothing

SEEDS = [0, 1, 2, 3, 4]
EPOCHS = 20
LR = 1e-3
BATCH = 128
NOISE = 0.40
VAL_FRAC = 0.10
DIAG_EVERY = 2
NUM_WORKERS = 2
DATA_ROOT = "./data"

# b = 0.10 comes from Stage 1b; only the new budgets are run here.
BUDGETS_TARGETED = [0.20, 0.30, 0.36]        # top-k and oracle: ceiling is 0.36
BUDGETS_STATIC = [0.20, 0.30, 0.36, 0.50, 0.70]   # static has no ceiling

# =============================================================================

PLANNED.clear()
if DRY_RUN:
    print("\n*** DRY RUN: counting work, training nothing. "
          "Set DRY_RUN = False to execute. ***")

print("\n--- Setting up KMNIST ---")
kmnist_tf = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,)),
])
kmnist_train = datasets.KMNIST(root=DATA_ROOT, train=True, transform=kmnist_tf, download=True)
kmnist_test = datasets.KMNIST(root=DATA_ROOT, train=False, transform=kmnist_tf, download=True)

K_CLASSES = len(kmnist_train.classes)
K_CH = kmnist_train[0][0].shape[0]
K_DIM = kmnist_train[0][0].shape[1]

kmnist_test_ds = NoisyLabelDataset(
    kmnist_test, _base_labels(kmnist_test), _base_labels(kmnist_test),
    np.zeros(len(kmnist_test), dtype=np.int64))


def cnn_fn(num_classes):
    return CNNClassifier(K_CH, K_DIM, num_classes)


def _go(exp, loss, seed, tr, vn, vc, eps):
    return run_single(
        exp=exp, loss_name=loss, seed=seed,
        train_ds=tr, test_ds=kmnist_test_ds, num_classes=K_CLASSES,
        model_fn=cnn_fn, epochs=EPOCHS, lr=LR, batch_size=BATCH,
        eps=eps, gamma=2.0, diag_every=DIAG_EVERY, num_workers=NUM_WORKERS,
        val_noisy_ds=vn, val_clean_ds=vc, noise_rate=NOISE,
        meta={"noise": NOISE, "noise_type": "symmetric", "dataset": "kmnist",
              "val_frac": VAL_FRAC, "budget": eps},
    )


print("\n" + "=" * 70)
print("  STAGE 1c: allocation x budget grid")
print("=" * 70)

for seed in SEEDS:
    full = make_noisy_dataset(kmnist_train, NOISE, K_CLASSES, seed)
    tr, vn, vc = split_train_val(full, val_frac=VAL_FRAC, seed=seed)

    # --- the magnitude control the professor asked for ---
    for b in BUDGETS_STATIC:
        _go("S1c_budget", "ls_static", seed, tr, vn, vc, b)

    # --- same budgets, model-derived targeting ---
    for b in BUDGETS_TARGETED:
        _go("S1c_budget", "afl_v2_topk", seed, tr, vn, vc, b)

    # --- same budgets, ground-truth targeting (upper bound at each budget) ---
    for b in BUDGETS_TARGETED:
        _go("S1c_budget", "afl_oracle_matched", seed, tr, vn, vc, b)

    # --- sample selection, for the honest contrast at the top of the ladder ---
    _go("S1c_budget", "ce_discard_topk", seed, tr, vn, vc, 0.36)

if DRY_RUN:
    budget_report(sec_per_run=250)
    print("\n[stage1c] DRY RUN only. Set DRY_RUN = False and re-run.")
else:
    print("\n[stage1c] complete. Now: %run -i flvsnl_analyze1c.py")
