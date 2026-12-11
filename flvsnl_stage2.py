"""
flvsnl_stage2.py  --  Stage 2: fair baselines, then the noise sweep.

    %run -i flvsnl_core.py
    %run -i flvsnl_sanity.py       # must be 54 passed, 0 failed
    %run -i flvsnl_stage2.py
    %run -i flvsnl_analyze2.py

READ THIS BEFORE RUNNING ANYTHING
---------------------------------
This stage has THREE parts and a HARD GATE between A and B/C. Part A tunes the
loss-side baselines. Parts B and C use the winners. If you run B before A has
been looked at, the sweep bakes in the wrong hyperparameters and has to be
thrown away -- that is 8 GPU-hours, so please do not skip the gate.

  PART A  75 runs   ~5 h   tune GCE / SCE / NCE+RCE at 40% noise
                           (20 of these are the round-2 SCE grid extension;
                            round 1 is cached and will be skipped)
  ---- GATE: send the tuning table to the professor, fill in TUNED below ----
  PART B 120 runs   ~8 h   noise sweep 10-70% with tuned baselines
  PART C  90 runs   ~6 h   full budget grids for seeds 5-9, plus the tuned
                           arms for ALL ten seeds

WHY PART A EXISTS
  Stage 1c swept the smoothing budget for Label Smoothing and top-k and
  reported each at its best value, while GCE, SCE and NCE+RCE stayed at the
  defaults from their original papers (q = 0.7, alpha = 0.1, beta = 1.0). We
  fixed the first draft's unfairness and introduced its mirror image. The
  direction of the "loss-side wins" conclusion is safe -- the bias runs against
  it -- but the EFFECT SIZE is not defensible until both families are tuned on
  the same footing. A reviewer will notice this.

WHY PART B IS PARAMETERISED BY eps-PER-SELECTED-SAMPLE, NOT BY BUDGET
  top-k and oracle place eps = b / eta on each selected sample and eps is capped
  at 0.9, so the largest deliverable budget is eta * 0.9 -- a ceiling that MOVES
  with the noise rate. At eta = 0.1 it is 0.09; at eta = 0.7 it is 0.63. Fixing
  b across noise rates would therefore compare arms at wildly different
  intervention strengths and would silently saturate at low noise. So the sweep
  fixes EPS_SEL (the smoothing applied to each selected sample) and derives
  b = eta * EPS_SEL. Sanity check 21 verifies the ceiling behaviour.

  Static Label Smoothing has no such structure, so it is swept on b directly.

THE PREDICTION PART B TESTS
  Stage 1c found that top-k's selector precision stays roughly constant while
  the cost of a misallocated unit of budget scales with eps-per-selected-sample.
  If that mechanism is right, the BEST EPS_SEL FOR TOP-K SHOULD FALL AS THE
  NOISE RATE RISES -- more noisy samples means more selection errors in absolute
  terms, so the affordable per-sample intervention shrinks. The oracle, which
  makes no errors, should show no such decline. That is a real prediction with a
  direction attached, and confirming it is worth more than another descriptive
  table. If it fails, say so: the mechanism story needs weakening.

COST: 205 runs, roughly 14 GPU-hours in total.
"""

import numpy as np
import torch
from torchvision import datasets, transforms

# =============================================================================
# CONFIG
# =============================================================================

DRY_RUN = True

RUN_PART_A = True      # tuning
RUN_PART_B = False     # noise sweep      -- needs TUNED filled in
RUN_PART_C = False     # extra seeds      -- needs TUNED filled in

# ---- THE GATE ---------------------------------------------------------------
# After Part A, read the analysis table and paste the winning settings here.
# Leave as None until then; Parts B and C refuse to run otherwise.
TUNED = {
    "gce": None,        # e.g. {"q": 0.5}
    "sce": None,        # e.g. {"alpha": 1.0, "beta": 1.0}
    "nce_rce": None,    # e.g. {"alpha": 10.0, "beta": 1.0}
}
# -----------------------------------------------------------------------------

SEEDS = [0, 1, 2, 3, 4]
SEEDS_EXTRA = [5, 6, 7, 8, 9]      # Part C: takes the headline arms to n = 10
SEEDS_SWEEP = [0, 1, 2]            # Part B: 3 seeds, it is a wide grid
EPOCHS = 20
LR = 1e-3
BATCH = 128
VAL_FRAC = 0.10
DIAG_EVERY = 0                     # diagnostics already collected in Stage 1b
NUM_WORKERS = 2
DATA_ROOT = "./data"

# Part A grids
GCE_Q = [0.3, 0.5, 0.7, 0.9]
# Part A round 1 picked alpha=0.1, beta=0.5 -- the MINIMUM of both coordinates,
# i.e. a grid edge, so the grid was too narrow. beta > 1 was never tested at
# all. Round 2 extends upward in beta and downward in alpha. Already-completed
# settings are cached and will be skipped.
SCE_AB = [(0.1, 1.0), (0.5, 1.0), (1.0, 1.0), (0.1, 0.5),     # round 1
          (0.01, 1.0), (0.1, 2.0), (0.1, 4.0), (0.01, 2.0)]   # round 2
NCE_AB = [(1.0, 1.0), (10.0, 1.0), (1.0, 10.0)]

# Part B grids
NOISE_RATES = [0.10, 0.30, 0.50, 0.70]
LS_BUDGETS = [0.10, 0.30, 0.50]
EPS_SEL = [0.25, 0.50, 0.90]       # eps applied to each SELECTED sample

# Part C runs the FULL budget grids for the new seeds, not just the winning
# budget. Per-seed budget selection compares each seed's best choice, so every
# seed must have had the SAME candidate grid available -- otherwise seeds 0-4
# would be choosing from six budgets and seeds 5-9 from one. The analysis now
# refuses to report if the grids differ.
PARTC_LS_BUDGETS = [0.10, 0.20, 0.30, 0.36, 0.50, 0.70]
PARTC_TOPK_BUDGETS = [0.10, 0.20, 0.30, 0.36]

# =============================================================================

PLANNED.clear()
if DRY_RUN:
    print("\n*** DRY RUN: counting work, training nothing. ***")

if (RUN_PART_B or RUN_PART_C) and any(v is None for v in TUNED.values()):
    raise SystemExit(
        "\n[GATE] Parts B and C need TUNED filled in.\n"
        "       Run Part A, look at the tuning table, paste the winners into\n"
        "       TUNED at the top of this file, then re-run.\n"
        "       Running the sweep on default hyperparameters would waste ~8 GPU-hours.")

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


def _prepare(noise, seed):
    full = make_noisy_dataset(kmnist_train, noise, K_CLASSES, seed)
    return split_train_val(full, val_frac=VAL_FRAC, seed=seed)


def _go(exp, loss, seed, tr, vn, vc, noise, eps=0.10, hp=None, tag=""):
    return run_single(
        exp=exp, loss_name=loss, seed=seed,
        train_ds=tr, test_ds=kmnist_test_ds, num_classes=K_CLASSES,
        model_fn=cnn_fn, epochs=EPOCHS, lr=LR, batch_size=BATCH,
        eps=eps, gamma=2.0, diag_every=DIAG_EVERY, num_workers=NUM_WORKERS,
        val_noisy_ds=vn, val_clean_ds=vc, noise_rate=noise, hp=hp,
        meta={"noise": noise, "noise_type": "symmetric", "dataset": "kmnist",
              "val_frac": VAL_FRAC, "tag": tag},
    )


# =============================================================================
# PART A -- tune the loss-side baselines
# =============================================================================
if RUN_PART_A:
    print("\n" + "=" * 70)
    print("  PART A: tuning GCE / SCE / NCE+RCE at 40% noise")
    print("=" * 70)
    for seed in SEEDS:
        tr, vn, vc = _prepare(0.40, seed)
        for q in GCE_Q:
            _go("S2_tune", "gce", seed, tr, vn, vc, 0.40, hp={"q": q}, tag=f"q{q}")
        for a, b in SCE_AB:
            _go("S2_tune", "sce", seed, tr, vn, vc, 0.40,
                hp={"alpha": a, "beta": b}, tag=f"a{a}b{b}")
        for a, b in NCE_AB:
            _go("S2_tune", "nce_rce", seed, tr, vn, vc, 0.40,
                hp={"alpha": a, "beta": b}, tag=f"a{a}b{b}")

# =============================================================================
# PART B -- noise sweep with tuned baselines
# =============================================================================
if RUN_PART_B:
    print("\n" + "=" * 70)
    print("  PART B: noise sweep 10-70%, tuned baselines")
    print("=" * 70)
    for noise in NOISE_RATES:
        for seed in SEEDS_SWEEP:
            tr, vn, vc = _prepare(noise, seed)
            exp = f"S2_sweep{int(noise * 100)}"

            _go(exp, "ce", seed, tr, vn, vc, noise)
            _go(exp, "gce", seed, tr, vn, vc, noise, hp=TUNED["gce"], tag="tuned")
            _go(exp, "sce", seed, tr, vn, vc, noise, hp=TUNED["sce"], tag="tuned")

            for b in LS_BUDGETS:
                _go(exp, "ls_static", seed, tr, vn, vc, noise, eps=b)

            # budget derived from eps-per-selected-sample, so the intervention
            # strength is comparable across noise rates (see header)
            for es in EPS_SEL:
                _go(exp, "afl_v2_topk", seed, tr, vn, vc, noise,
                    eps=noise * es, tag=f"epssel{es}")

            _go(exp, "afl_oracle_matched", seed, tr, vn, vc, noise,
                eps=noise * 0.90, tag="epssel0.9")

# =============================================================================
# PART C -- seeds 5-9 at 40% for the headline comparisons
# =============================================================================
if RUN_PART_C:
    print("\n" + "=" * 70)
    print("  PART C: seeds 5-9 at 40% (takes headline arms to n = 10)")
    print("=" * 70)
    for seed in SEEDS_EXTRA:
        tr, vn, vc = _prepare(0.40, seed)
        _go("S1b_ref", "ce", seed, tr, vn, vc, 0.40)
        for b in PARTC_LS_BUDGETS:
            _go("S1c_budget", "ls_static", seed, tr, vn, vc, 0.40, eps=b)
        for b in PARTC_TOPK_BUDGETS:
            _go("S1c_budget", "afl_v2_topk", seed, tr, vn, vc, 0.40, eps=b)
        _go("S1c_budget", "afl_oracle_matched", seed, tr, vn, vc, 0.40, eps=0.36)
        _go("S2_tuned40", "gce", seed, tr, vn, vc, 0.40, hp=TUNED["gce"], tag="tuned")
        _go("S2_tuned40", "sce", seed, tr, vn, vc, 0.40, hp=TUNED["sce"], tag="tuned")
        _go("S2_tuned40", "nce_rce", seed, tr, vn, vc, 0.40,
            hp=TUNED["nce_rce"], tag="tuned")

        # seeds 0-4 need the tuned arms too, and they were never run: Part A
        # used exp="S2_tune" with per-setting tags, not exp="S2_tuned40".
        # Without these, Table H's tuned rows would have n=5 from seeds 5-9
        # only and could not be paired against the n=10 target-side arms.
    for seed in SEEDS:
        tr, vn, vc = _prepare(0.40, seed)
        _go("S2_tuned40", "gce", seed, tr, vn, vc, 0.40, hp=TUNED["gce"], tag="tuned")
        _go("S2_tuned40", "sce", seed, tr, vn, vc, 0.40, hp=TUNED["sce"], tag="tuned")
        _go("S2_tuned40", "nce_rce", seed, tr, vn, vc, 0.40,
            hp=TUNED["nce_rce"], tag="tuned")

if DRY_RUN:
    budget_report(sec_per_run=250)
    print("\n[stage2] DRY RUN only. Set DRY_RUN = False and re-run.")
else:
    print("\n[stage2] complete. Now: %run -i flvsnl_analyze2.py")
