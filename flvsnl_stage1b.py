"""
flvsnl_stage1b.py  --  Stage 1b: the two follow-up experiments from Stage 1.

Run after:
    %run -i flvsnl_core.py
    %run -i flvsnl_sanity.py        # must be 30 passed, 0 failed

Then:
    %run -i flvsnl_stage1b.py
    %run -i flvsnl_analyze1b.py

WHY THIS STAGE EXISTS
---------------------
Stage 1 produced two results that redirect the paper:

  (a) The model's own output identifies mislabelled samples almost perfectly
      (AUROC 0.997 for the disagreement signal), yet mean-matched V2 gains
      nothing over static Label Smoothing, while an oracle at the SAME mean
      epsilon gains +3.3 points. So the failure is not signal quality.
      The measured difference is ALLOCATION: V2 sends 22-33% of its smoothing
      budget to correctly-labelled samples; the oracle sends 0%.

  (b) Almost every loss peaks near 0.92 around epoch 5 and then decays. GCE's
      +13.4 point win over LS at epoch 20 shrinks to +1.5 at peak, and SCE
      overtakes GCE at peak. The fixed-20-epoch protocol is measuring
      memorisation resistance, not solution quality.

Stage 1b tests (a) directly with a concentration sweep, and puts (b) on a
defensible footing with a real validation split.

EXPERIMENT A -- concentration sweep
  afl_v2_matched at gamma in {2, 4, 8, 16, 32}. Raising gamma concentrates the
  same total smoothing budget onto the highest-disagreement samples. Under the
  allocation hypothesis, accuracy should rise toward the oracle as the clean
  share falls. `share_to_clean` is now measured directly per epoch, so the
  hypothesis and the outcome are recorded in the same run.

  Plus afl_v2_topk: binarises the model's own ranking at the known noise rate,
  which reproduces the ORACLE'S ALLOCATION SHAPE from the model's own signal.
  This is the sharpest single test. If topk approaches the oracle, the paper's
  mechanism claim becomes "ranking is fine, allocation is the bottleneck" and
  is fully evidenced. If it does not, the allocation hypothesis is wrong and we
  need a different explanation before writing.

EXPERIMENT B -- honest model selection
  A stratified 10% of the corrupted training set is held out for validation.
  Every run now records, on identical training data:
      final_acc         last epoch (the draft's protocol)
      sel_noisyval_acc  early stop on NOISY validation  <- realistic, headline
      sel_cleanval_acc  early stop on CLEAN validation  <- oracle upper bound
      best_acc          peak on test  <- leaks, diagnostic only
  Because all four come from the same runs, the protocol comparison has no
  train-set-size confound.

NOTE ON COMPARABILITY WITH STAGE 1
  Stage 1b trains on 54k images, Stage 1 on 60k, so absolute numbers will sit
  slightly below Stage 1. Do not compare across stages. Every claim in the
  paper should be made within Stage 1b, where all arms are matched.

COST: 100 runs, roughly 7 GPU-hours at ~250 s/run.
"""

import numpy as np
import torch
from torchvision import datasets, transforms

# =============================================================================
# CONFIG
# =============================================================================

DRY_RUN = True          # leave True first: counts runs, trains nothing

RUN_EXPERIMENT_A = True     # concentration sweep
RUN_EXPERIMENT_B = True     # protocol arm (the reference losses)

SEEDS = [0, 1, 2, 3, 4]
EPOCHS = 20
LR = 1e-3
BATCH = 128
EPS = 0.10
NOISE = 0.40
VAL_FRAC = 0.10
DIAG_EVERY = 2
NUM_WORKERS = 2
DATA_ROOT = "./data"

GAMMA_GRID = [2.0, 4.0, 8.0, 16.0, 32.0]

# Reference losses re-run under the validation protocol so that every
# comparison in the paper can be made on matched training data.
REFERENCE_LOSSES = [
    "ce", "ls_static",
    "afl_v1_matched", "afl_v2_matched",
    "afl_v2_topk",
    "afl_oracle_matched", "afl_oracle_max",
    "gce", "sce", "nce_rce",
]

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


def _prepare(seed):
    """Corrupt, then split off a stratified noisy validation set."""
    full = make_noisy_dataset(kmnist_train, NOISE, K_CLASSES, seed)
    return split_train_val(full, val_frac=VAL_FRAC, seed=seed)


def _go(exp, loss, seed, tr, vn, vc, gamma=2.0, eps=EPS):
    return run_single(
        exp=exp, loss_name=loss, seed=seed,
        train_ds=tr, test_ds=kmnist_test_ds, num_classes=K_CLASSES,
        model_fn=cnn_fn, epochs=EPOCHS, lr=LR, batch_size=BATCH,
        eps=eps, gamma=gamma, diag_every=DIAG_EVERY, num_workers=NUM_WORKERS,
        val_noisy_ds=vn, val_clean_ds=vc, noise_rate=NOISE,
        meta={"noise": NOISE, "noise_type": "symmetric", "dataset": "kmnist",
              "val_frac": VAL_FRAC, "gamma_arm": gamma},
    )


# --- Experiment B: reference losses under the validation protocol ------------
if RUN_EXPERIMENT_B:
    print("\n" + "=" * 70)
    print("  STAGE 1b-B: reference losses, 54k train / 6k noisy val")
    print("=" * 70)
    for seed in SEEDS:
        tr, vn, vc = _prepare(seed)
        for loss in REFERENCE_LOSSES:
            _go("S1b_ref", loss, seed, tr, vn, vc)

# --- Experiment A: concentration sweep ---------------------------------------
if RUN_EXPERIMENT_A:
    print("\n" + "=" * 70)
    print("  STAGE 1b-A: gamma concentration sweep on afl_v2_matched")
    print("=" * 70)
    for seed in SEEDS:
        tr, vn, vc = _prepare(seed)
        for g in GAMMA_GRID:
            if g == 2.0:
                continue        # already covered by afl_v2_matched in S1b_ref
            _go("S1b_gamma", "afl_v2_matched", seed, tr, vn, vc, gamma=g)

if DRY_RUN:
    budget_report(sec_per_run=250)
    print("\n[stage1b] DRY RUN only. Set DRY_RUN = False and re-run.")
else:
    print("\n[stage1b] complete. Now: %run -i flvsnl_analyze1b.py")
