"""
CsI waveform BDT classifier — xgboost training + conifer FPGA synthesis.

Pipeline:
  1. Load ml_ready_rfsoc_fake/ splits
  2. Train XGBoost binary classifier (signal vs background)
  3. Evaluate accuracy and AUC; plot feature importance
  4. Convert to conifer (Vitis HLS backend)
  5. Bit-accurate emulation (compile + predict)
  6. Compare xgboost vs conifer outputs
  7. HLS + Vivado synthesis
  8. Print synthesis report

Input features : 1250 z-score normalized waveform samples (flat)
Deployment     : standalone KV260 project or RFSoC4x2 integrated ADC kernel
Reference AUC  : ~0.94  (CNN from coherent_csi.py)
"""

import os
import sys
import json
import logging
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.metrics import (roc_curve, auc as sklearn_auc, accuracy_score,
                             confusion_matrix, ConfusionMatrixDisplay)

os.environ["PATH"] = os.environ.get("XILINX_VITIS", "") + "/bin:" + os.environ["PATH"]

import xgboost as xgb
import conifer

logging.basicConfig(stream=sys.stdout, level=logging.WARNING)
logging.getLogger("conifer").setLevel("DEBUG")

# ── Configuration ──────────────────────────────────────────────────────────────
ML_DIR          = os.environ.get("CSI_ML_DIR", "ml_ready_rfsoc_fake")
NORM_STATS_PATH = f"{ML_DIR}/norm_stats.npy"
OUTPUT_DIR      = os.environ.get("CSI_BDT_OUTPUT_DIR", "csi_bdt_prj")
SYNTHESIZE      = os.environ.get("CSI_BDT_SYNTHESIZE", "1").strip().lower() \
                  not in ("0", "false", "no")

# XGBoost hyperparameters — tune for accuracy vs FPGA resource trade-off:
#   more trees / greater depth → better AUC but more FPGA LUTs and longer latency
N_ESTIMATORS        = 50
MAX_DEPTH           = 5
LEARNING_RATE       = 0.3
EARLY_STOPPING      = 15   # stop if val AUC does not improve for this many rounds
SEED                = 42

# conifer target
FPGA_PART       = "xck26-sfvc784-2LV-c"
# The integrated RFSoC4x2 kernel, score metadata, and host decoder currently
# use ap_fixed<18,8> (10 fractional bits). Keep this precision for firmware
# copied into rfsoc4x2. A different value requires matching score/header/host
# changes in that project.
CONIFER_PRECISION = os.environ.get("CSI_CONIFER_PRECISION", "ap_fixed<18,8>")
# Feature selection for conifer model.
# With 1250 features, each tree node needs a 1250:1 MUX → ~278k LUTs for 50 trees,
# exceeding KV260's 117k. LUT count scales roughly linearly with N_TOP_FEATURES.
# PSD is the primary discriminator — individual bin amplitudes must be preserved
# (do NOT use charge-sum aggregation, which destroys pulse shape information).
# The signal window spans bins 125–375 (original samples 1000–3000, 250 bins total).
# 250 features covers the full signal window at ~56k LUTs — no timing jitter gaps.
# 100 features ≈ 22k LUTs but covers only ~40% of the window per event.
# Set to None to disable (uses all 1250 — will not fit KV260).
N_TOP_FEATURES  = 250
# Do not set ProjectName — conifer's bridge.cpp template hardcodes
# '#include "firmware/my_prj.h"' regardless of ProjectName, so changing
# it renames the firmware header but breaks compilation.

# PYNQ / RFSoC4x2 deployment
# KV260 is natively supported in conifer via AcceleratorConfig — no custom registration needed.
# Uses conifer.model.load_model() to reuse the trained JSON with a new PYNQ config,
# avoiding re-running HLS synthesis.
DEPLOY_PYNQ      = False
PYNQ_OUTPUT_DIR  = "csi_bdt_prj_kv260"
PYNQ_PROJECT_NAME = "csi_bdt_kv260"   # ZIP archive will be named <PYNQ_PROJECT_NAME>.zip
N_PYNQ           = 1000   # test samples to save for on-board validation


def plot_validation_truth(y_val, y_val_score, y_test, y_test_score,
                          fname="validation_truth_bdt.png"):
    fpr_t, tpr_t, _ = roc_curve(y_test, y_test_score)
    fpr_v, tpr_v, _ = roc_curve(y_val,  y_val_score)
    auc_t = sklearn_auc(fpr_t, tpr_t)
    auc_v = sklearn_auc(fpr_v, tpr_v)

    threshold = 0.5
    cm = confusion_matrix(y_val, (y_val_score >= threshold).astype(int))
    tn, fp, fn, tp = cm.ravel()
    se_at_05 = tp / (tp + fn)
    br_at_05 = tn / (tn + fp)

    thresholds = np.linspace(0, 1, 200)
    sig_eff = np.array([(y_val_score[y_val == 1] >= t).mean() for t in thresholds])
    bkg_rej = np.array([(y_val_score[y_val == 0] <  t).mean() for t in thresholds])

    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle("BDT Validation Output / Truth", fontsize=13, fontweight="bold")

    ax = axes[0, 0]
    ax.hist(y_val_score[y_val == 0], bins=50, range=(0, 1), color="steelblue",
            alpha=0.7, density=True, label="Background (truth=0)")
    ax.hist(y_val_score[y_val == 1], bins=50, range=(0, 1), color="tomato",
            alpha=0.7, density=True, label="Signal (truth=1)")
    ax.set_xlabel("BDT output score"); ax.set_ylabel("Density")
    ax.set_title("Score distribution"); ax.legend(fontsize=9)
    ax.grid(True, linestyle=":", alpha=0.4)

    ax = axes[0, 1]
    ax.hist(y_val_score[y_val == 0], bins=50, range=(0, 1), color="steelblue",
            alpha=0.7, density=True, label="Background")
    ax.hist(y_val_score[y_val == 1], bins=50, range=(0, 1), color="tomato",
            alpha=0.7, density=True, label="Signal")
    ax.set_yscale("log"); ax.set_xlabel("BDT output score"); ax.set_ylabel("Density (log)")
    ax.set_title("Score distribution (log scale)"); ax.legend(fontsize=9)
    ax.grid(True, linestyle=":", alpha=0.4)

    ax = axes[0, 2]
    ax.plot(fpr_v, tpr_v, color="tomato",    linewidth=2, label=f"Val  AUC={auc_v:.4f}")
    ax.plot(fpr_t, tpr_t, color="steelblue", linewidth=2, linestyle="--",
            label=f"Test AUC={auc_t:.4f}")
    ax.plot([0, 1], [0, 1], color="gray", linestyle=":", linewidth=1)
    ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC curve"); ax.legend(fontsize=9)
    ax.grid(True, linestyle=":", alpha=0.4)

    ax = axes[1, 0]
    ConfusionMatrixDisplay(cm, display_labels=["Background", "Signal"]).plot(
        ax=ax, colorbar=False, cmap="Blues")
    ax.set_title(f"Confusion matrix (threshold={threshold})")

    ax = axes[1, 1]
    ax.plot(thresholds, sig_eff, color="tomato",    linewidth=1.5, label="Signal efficiency")
    ax.plot(thresholds, bkg_rej, color="steelblue", linewidth=1.5, label="Background rejection")
    ax.axvline(threshold, color="gray", linestyle="--", linewidth=1)
    ax.scatter([threshold], [se_at_05], color="tomato",    zorder=5,
               label=f"Sig eff @ 0.5 = {se_at_05:.3f}")
    ax.scatter([threshold], [br_at_05], color="steelblue", zorder=5,
               label=f"Bkg rej @ 0.5 = {br_at_05:.3f}")
    ax.set_xlabel("Threshold"); ax.set_ylabel("Rate")
    ax.set_title("Signal efficiency & background rejection vs threshold")
    ax.legend(fontsize=8); ax.grid(True, linestyle=":", alpha=0.4)

    ax = axes[1, 2]
    ax.plot(1 - bkg_rej, sig_eff, color="tomato", linewidth=2)
    ax.scatter([1 - br_at_05], [se_at_05], color="black", zorder=5, s=60,
               label=f"threshold=0.5\nsig eff={se_at_05:.3f}\nbkg rej={br_at_05:.3f}")
    ax.set_xlabel("Background efficiency (FPR)"); ax.set_ylabel("Signal efficiency (TPR)")
    ax.set_title("Signal eff vs Background eff")
    ax.legend(fontsize=8, loc="lower right"); ax.grid(True, linestyle=":", alpha=0.4)

    plt.tight_layout()
    plt.savefig(fname, dpi=150, bbox_inches="tight")
    plt.close()

    print(f"\n  Saved → {fname}")
    print(f"    TP={tp}  FP={fp}  TN={tn}  FN={fn}")
    print(f"    Signal efficiency    : {se_at_05:.4f}  ({tp}/{tp+fn})")
    print(f"    Background rejection : {br_at_05:.4f}  ({tn}/{tn+fp})")
    print(f"    Precision            : {tp/(tp+fp):.4f}")
    print(f"    Val AUC              : {auc_v:.4f}")
    print(f"    Test AUC             : {auc_t:.4f}")


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 1 — Load and preprocess data
# ═══════════════════════════════════════════════════════════════════════════════

print("=" * 60)
print("STEP 1 — Loading and preprocessing data")
print("=" * 60)

mu, sig = np.load(NORM_STATS_PATH)
mu  = np.float32(mu)
sig = np.float32(sig)
print(f"  Normalization: mu={mu:.6f}  sig={sig:.6f}")
print(f"  (same norm_stats.npy as coherent_csi.py — ensures identical preprocessing)")


def load_split(name):
    """Load one data split, apply z-score, and flatten to (N, 1250)."""
    X = np.load(f"{ML_DIR}/X_{name}.npy")
    y = np.load(f"{ML_DIR}/y_{name}.npy").astype(np.int8)
    if X.ndim == 3 and X.shape[-1] == 1:
        X = X[..., 0]
    X = ((X.astype(np.float32) - mu) / (sig + 1e-8))
    return X, y


X_train, y_train = load_split("train")
X_val,   y_val   = load_split("val")
X_test,  y_test  = load_split("test")

n_features = X_train.shape[1]
for split, X, y in [("Train", X_train, y_train),
                     ("Val",   X_val,   y_val),
                     ("Test",  X_test,  y_test)]:
    print(f"  {split:5s}: X={X.shape}  y={y.shape}  "
          f"sig={int(y.sum()):,} ({100*y.mean():.1f}%)")

# Class imbalance: background is the minority class
# scale_pos_weight = n_negative / n_positive tells XGBoost how to weight classes
n_pos = int(y_train.sum())
n_neg = len(y_train) - n_pos
scale_pos_weight = n_neg / n_pos
print(f"\n  scale_pos_weight = {n_neg}/{n_pos} = {scale_pos_weight:.4f}  "
      f"(background upweighted to match CNN class_weight)")


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 2 — Train XGBoost BDT
# ═══════════════════════════════════════════════════════════════════════════════

print("\n" + "=" * 60)
print("STEP 2 — Training XGBoost BDT")
print(f"         n_estimators={N_ESTIMATORS}  max_depth={MAX_DEPTH}  "
      f"lr={LEARNING_RATE}")
print("=" * 60)

clf = xgb.XGBClassifier(
    n_estimators=N_ESTIMATORS,
    max_depth=MAX_DEPTH,
    learning_rate=LEARNING_RATE,
    objective="binary:logistic",
    scale_pos_weight=scale_pos_weight,
    eval_metric="auc",
    tree_method="hist",          # histogram-based for speed on large feature sets
    random_state=SEED,
    early_stopping_rounds=EARLY_STOPPING,
)
clf.fit(
    X_train, y_train,
    eval_set=[(X_val, y_val)],
    verbose=10,
)
best_n = clf.best_iteration + 1
print(f"\n  Best iteration: {clf.best_iteration}  "
      f"Best val AUC: {clf.best_score:.4f}  "
      f"Trees used by predict_proba: {best_n}")

# Retrain for exactly best_n iterations — no early stopping.
# This is required before conifer conversion: the booster passed to conifer
# contains ALL trained trees (up to N_ESTIMATORS), but predict_proba only
# uses best_iteration+1 trees. Without retraining, conifer gets overfit trees
# past the checkpoint, degrading accuracy.
print(f"  Retraining for exactly {best_n} trees (no early stopping) …")
clf = xgb.XGBClassifier(
    n_estimators=best_n,
    max_depth=MAX_DEPTH,
    learning_rate=LEARNING_RATE,
    objective="binary:logistic",
    scale_pos_weight=scale_pos_weight,
    eval_metric="auc",
    tree_method="hist",
    random_state=SEED,
).fit(X_train, y_train, verbose=False)
acc_retrain = clf.score(X_val, y_val)
print(f"  Retrained model val accuracy: {acc_retrain:.4f}  (should match above)")


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 3 — Evaluate and plot
# ═══════════════════════════════════════════════════════════════════════════════

print("\n" + "=" * 60)
print("STEP 3 — Evaluation on test set")
print("=" * 60)

y_prob = clf.predict_proba(X_test)[:, 1]
y_pred = (y_prob >= 0.5).astype(int)
acc    = accuracy_score(y_test, y_pred)
fpr, tpr, thr = roc_curve(y_test, y_prob)
auc_val        = sklearn_auc(fpr, tpr)

print(f"  XGBoost BDT  Accuracy={acc:.4f}  AUC={auc_val:.4f}")
print(f"  CNN reference Accuracy~0.86    AUC~0.94 (coherent_csi.py)")

# Signal efficiency and background rejection at threshold=0.5
se = float((y_prob[y_test == 1] >= 0.5).mean())
br = float((y_prob[y_test == 0] <  0.5).mean())
print(f"  Signal efficiency @ 0.5  : {se:.4f}")
print(f"  Background rejection @ 0.5: {br:.4f}")

# ROC curve
fig, ax = plt.subplots(figsize=(7, 6))
ax.plot(fpr, tpr, color="tomato", linewidth=2,
        label=f"XGBoost BDT  AUC={auc_val:.4f}")
ax.axvline(1 - br, color="tomato", linestyle=":", linewidth=1, alpha=0.6)
ax.axhline(se,     color="tomato", linestyle=":", linewidth=1, alpha=0.6,
           label=f"threshold=0.5  sig_eff={se:.3f}  bkg_rej={br:.3f}")
ax.plot([0, 1], [0, 1], color="gray", linestyle=":", linewidth=1)
ax.set_xlabel("False Positive Rate", fontsize=11)
ax.set_ylabel("True Positive Rate",  fontsize=11)
ax.set_title("CsI Classifier — XGBoost BDT ROC", fontsize=11, fontweight="bold")
ax.legend(fontsize=9)
ax.grid(True, linestyle=":", alpha=0.4)
plt.tight_layout()
plt.savefig("roc_bdt.png", dpi=150)
plt.close()
print("  Saved → roc_bdt.png")

# Feature importance — top-40 most discriminating waveform time bins
importances = clf.feature_importances_
top_n  = min(40, n_features)
top_idx = np.argsort(importances)[::-1][:top_n]

fig, ax = plt.subplots(figsize=(12, 4))
ax.bar(range(top_n), importances[top_idx], color="steelblue", edgecolor="none")
ax.set_xticks(range(top_n))
ax.set_xticklabels([f"t{i}" for i in top_idx], rotation=90, fontsize=7)
ax.set_xlabel("Downsampled waveform time bin (1250 total)")
ax.set_ylabel("Feature importance (gain)")
ax.set_title(f"Top-{top_n} most important waveform samples — XGBoost BDT")
plt.tight_layout()
plt.savefig("feature_importance_bdt.png", dpi=150)
plt.close()
print("  Saved → feature_importance_bdt.png")
print(f"  Top-3 time bins: {top_idx[:3]}  "
      f"(importance: {importances[top_idx[:3]]})")

y_val_prob = clf.predict_proba(X_val)[:, 1]
plot_validation_truth(y_val, y_val_prob, y_test, y_prob)

# ── Feature selection for conifer model ───────────────────────────────────────
if N_TOP_FEATURES is not None and N_TOP_FEATURES < n_features:
    top_feat_idx = np.argsort(importances)[::-1][:N_TOP_FEATURES]
    top_feat_idx = np.sort(top_feat_idx)   # preserve temporal order
    X_train_sel  = X_train[:, top_feat_idx]
    X_val_sel    = X_val[:,   top_feat_idx]
    X_test_sel   = X_test[:,  top_feat_idx]
    print(f"\n  Feature selection: top {N_TOP_FEATURES} of {n_features} features by XGBoost gain")
    print(f"  Selected indices range: [{top_feat_idx.min()}, {top_feat_idx.max()}]  "
          f"(time bins {top_feat_idx.min()*8}–{top_feat_idx.max()*8} original samples)")
    print(f"  Estimated LUT reduction: {n_features}/{N_TOP_FEATURES}× "
          f"→ ~{277838 * N_TOP_FEATURES // n_features:,} LUTs  "
          f"(KV260 budget: 117,120)")
else:
    top_feat_idx = np.arange(n_features)
    X_train_sel  = X_train
    X_val_sel    = X_val
    X_test_sel   = X_test
    print(f"\n  N_TOP_FEATURES=None — using all {n_features} features (will exceed KV260 capacity)")

# ═══════════════════════════════════════════════════════════════════════════════
# STEP 4 — conifer configuration and conversion
# ═══════════════════════════════════════════════════════════════════════════════

print("\n" + "=" * 60)
print("STEP 4 — conifer configuration and conversion")
print("=" * 60)

# ── Part / board support check ─────────────────────────────────────────────────
# conifer has two separate concepts:
#   1. XilinxPart  — part string written into the Vitis HLS TCL script.
#                    Any part known to Vitis HLS works; conifer does NOT
#                    validate it against a list for synthesis-only builds.
#   2. Board config — required only for bitfile/pynq deployment (bitfile=True).
#                    Listed in conifer.backends.boards; KV260 is natively supported.
print(f"  conifer supported boards : {conifer.backends.boards.get_available_boards()}")
print(f"  PYNQ deployment uses AcceleratorConfig['Board']='kv260' — no manual registration needed.")

cfg = conifer.backends.xilinxhls.auto_config()
print("\nDefault configuration:")
print(json.dumps(cfg, indent=2))

cfg["OutputDir"]  = OUTPUT_DIR
cfg["XilinxPart"] = FPGA_PART
# Match the fixed-point type compiled into the target acquisition kernel.
cfg["Precision"] = CONIFER_PRECISION

print("\nModified configuration:")
print(json.dumps(cfg, indent=2))

# ── sklearn model for conifer conversion ───────────────────────────────────────
# convert_from_xgboost reports n_classes=2 for binary:logistic and splits trees
# across classes, halving the effective logit scale and compressing scores toward
# 0.5. convert_from_sklearn has no such ambiguity for binary classification.
# We train a sklearn GradientBoostingClassifier with identical hyperparameters
# only for the conifer path; XGBoost is still used for accuracy evaluation.
from sklearn.ensemble import GradientBoostingClassifier

# Replicate class weighting: sklearn uses sample_weight, not scale_pos_weight
sample_weight = np.where(
    y_train == 1,
    len(y_train) / (2.0 * n_pos),   # signal weight
    len(y_train) / (2.0 * n_neg),   # background weight (upweighted)
)
n_conifer_features = len(top_feat_idx)
print(f"\n  Training sklearn GBT for conifer ({best_n} trees, depth {MAX_DEPTH}, "
      f"{n_conifer_features} features) …")
clf_sk = GradientBoostingClassifier(
    n_estimators=best_n,
    max_depth=MAX_DEPTH,
    learning_rate=LEARNING_RATE,
    random_state=SEED,
)
clf_sk.fit(X_train_sel, y_train, sample_weight=sample_weight)

y_prob_sk = clf_sk.predict_proba(X_test_sel)[:, 1]
fpr_sk, tpr_sk, _ = roc_curve(y_test, y_prob_sk)
print(f"  sklearn GBT  AUC={sklearn_auc(fpr_sk, tpr_sk):.4f}  "
      f"(reference: XGBoost AUC={auc_val:.4f}  features: {n_conifer_features}/{n_features})")

conifer_model = conifer.converters.convert_from_sklearn(clf_sk, cfg)
conifer_model.write()
clf.save_model(f"{OUTPUT_DIR}/xgboost_model.json")
np.save(f"{OUTPUT_DIR}/top_feat_idx.npy", top_feat_idx)
print(f"  Written → {OUTPUT_DIR}/")
print(f"  Selected feature indices saved → {OUTPUT_DIR}/top_feat_idx.npy")


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 5 — Bit-accurate emulation
# ═══════════════════════════════════════════════════════════════════════════════

print("\n" + "=" * 60)
print("STEP 5 — Bit-accurate emulation (compile + predict)")
print("=" * 60)

conifer_model.compile()

# decision_function returns raw decision scores (logits) for the sklearn model
y_hls_logit = np.asarray(conifer_model.decision_function(X_test_sel)).ravel()

# sklearn GBT decision_function for binary: positive = class 1
y_hls_prob = 1.0 / (1.0 + np.exp(-y_hls_logit))
y_hls_pred = (y_hls_prob >= 0.5).astype(int)

# Primary comparison: sklearn GBT (the model converted to conifer) vs conifer HLS
acc_hls  = accuracy_score(y_test, y_hls_pred)
fpr_h, tpr_h, _ = roc_curve(y_test, y_hls_prob)
auc_hls  = sklearn_auc(fpr_h, tpr_h)
mae      = float(np.abs(y_prob_sk - y_hls_prob).mean())
corr     = float(np.corrcoef(y_prob_sk, y_hls_prob)[0, 1])

# Logit ratio diagnostic — median near 1.0 means scores are faithful.
# Median near 0.5 would indicate the old n_classes=2 halving bug (XGBoost path).
sk_logit  = np.log(y_prob_sk / (1 - y_prob_sk + 1e-9))
logit_ratio = np.where(np.abs(sk_logit) > 0.3, y_hls_logit / sk_logit, np.nan)
print(f"\n  Logit ratio (conifer / sklearn): {np.nanmedian(logit_ratio):.3f}  "
      f"(target ≈ 1.0; was ≈ 0.5 with convert_from_xgboost)")

print(f"\n  XGBoost     Accuracy={acc:.4f}  AUC={auc_val:.4f}")
print(f"  sklearn GBT Accuracy={accuracy_score(y_test,(y_prob_sk>=0.5).astype(int)):.4f}  "
      f"AUC={sklearn_auc(fpr_sk, tpr_sk):.4f}")
print(f"  conifer HLS Accuracy={acc_hls:.4f}  AUC={auc_hls:.4f}")
print(f"  MAE(sklearn vs conifer) : {mae:.6f}")
print(f"  Corr(sklearn vs conifer): {corr:.6f}")
if CONIFER_PRECISION == "ap_fixed<18,8>" and np.max(np.abs(y_hls_logit)) >= 127:
    print("  WARNING: conifer logits approach the ap_fixed<18,8> range limit")

# Comparison plot
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
fig.suptitle("XGBoost BDT vs conifer HLS emulation", fontsize=12, fontweight="bold")

ax = axes[0]
ax.plot(fpr,   tpr,   color="steelblue", linewidth=2,
        label=f"XGBoost     AUC={auc_val:.4f}")
ax.plot(fpr_h, tpr_h, color="tomato",    linewidth=2, linestyle="--",
        label=f"conifer HLS AUC={auc_hls:.4f}")
ax.plot([0, 1], [0, 1], color="gray", linestyle=":", linewidth=1)
ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
ax.set_title("ROC curve"); ax.legend(fontsize=9)
ax.grid(True, linestyle=":", alpha=0.4); ax.set_xlim(0, 1); ax.set_ylim(0, 1.05)

ax = axes[1]
ax.scatter(y_prob_sk, y_hls_prob, s=3, alpha=0.3, color="steelblue")
lims = [min(y_prob_sk.min(), y_hls_prob.min()),
        max(y_prob_sk.max(), y_hls_prob.max())]
ax.plot(lims, lims, color="tomato", linewidth=1.5, linestyle="--", label="y = x")
ax.set_xlabel("sklearn GBT probability"); ax.set_ylabel("conifer HLS probability")
ax.set_title(f"Output scatter  MAE={mae:.6f}")
ax.legend(fontsize=9); ax.grid(True, linestyle=":", alpha=0.4)

plt.tight_layout()
plt.savefig("comparison_bdt_hls.png", dpi=150)
plt.close()
print("  Saved → comparison_bdt_hls.png")


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 6 — HLS + Vivado synthesis
# ═══════════════════════════════════════════════════════════════════════════════

print("\n" + "=" * 60)
print("STEP 6 — HLS + Vivado synthesis")
print("=" * 60)

report = {}
if SYNTHESIZE:
    conifer_model.build(synth=True, vsynth=True)
    report = conifer_model.read_report()
    print("\nFull synthesis report (raw):")
    print(json.dumps(report, indent=2))
else:
    print("  SYNTHESIZE=False — skipping synthesis.")

# ── Latency extraction ─────────────────────────────────────────────────────────
# Report files written by conifer synthesis (all under OUTPUT_DIR/):
#
#   my_prj/solution1/syn/report/my_prj_csynth.rpt   ← TOP-LEVEL LATENCY HERE
#   my_prj/solution1/syn/report/csynth.rpt           ← solution summary
#   my_prj/solution1/syn/report/decision_function_N_csynth.rpt  ← per-tree
#   vivado_synth.rpt                                 ← Vivado resource estimates
#
# For BDTs all trees evaluate in parallel; latency = critical-path depth
# through the decision tree comparisons (typically 3–15 cycles), completely
# independent of waveform length — unlike the CNN streaming implementation.

def _get(d, *keys, default="N/A"):
    for k in keys:
        if not isinstance(d, dict) or k not in d:
            return default
        d = d[k]
    return d

def _parse_csynth_latency(rpt_path):
    """Extract min/max latency cycles from a Vitis HLS my_prj_csynth.rpt.

    The Latency summary section looks like:
        + Latency:
            * Summary:
            +---------+---------+----------+...
            |   min   |   max   |   min    |...   ← header (skip)
            +---------+---------+----------+...
            |        X|        X|  X.XXX ns|...   ← data row
            +---------+---------+----------+...
    """
    try:
        with open(rpt_path) as f:
            lines = f.readlines()
        in_latency = False
        header_seen = False
        for line in lines:
            s = line.strip()
            if "+ Latency:" in s:
                in_latency = True
                header_seen = False
                continue
            if not in_latency:
                continue
            # Once we leave the latency section (next major section starts)
            if s.startswith("+ ") and "Latency" not in s:
                break
            # The header row contains "min" and "max" text
            if "min" in s and "max" in s and s.startswith("|"):
                header_seen = True
                continue
            # The data row follows the header row and contains only numbers / ns
            if header_seen and s.startswith("|") and "min" not in s:
                parts = [p.strip() for p in s.split("|")]
                nums = []
                for p in parts:
                    try:
                        nums.append(int(p))
                    except ValueError:
                        pass
                if len(nums) >= 2:
                    return nums[0], nums[1]   # min cycles, max cycles
    except Exception:
        pass
    return None, None

clk_ns  = float(cfg.get("ClockPeriod", 5))

# 1. Try conifer's parsed report dict
lat_cyc = _get(report, "hls", "latency")
ii_cyc  = _get(report, "hls", "ii")
for section in report.values():
    if isinstance(section, dict):
        if lat_cyc == "N/A" and "latency" in section:
            lat_cyc = section["latency"]
        if ii_cyc  == "N/A" and "ii"      in section:
            ii_cyc  = section["ii"]

# 2. Fall back to direct file parse if conifer dict didn't have it
if lat_cyc == "N/A":
    rpt = Path(OUTPUT_DIR) / "my_prj" / "solution1" / "syn" / "report" / "my_prj_csynth.rpt"
    lat_min, lat_max = _parse_csynth_latency(rpt)
    if lat_max is not None:
        lat_cyc = lat_max   # use worst-case latency

lat_ns = float(lat_cyc) * clk_ns if isinstance(lat_cyc, (int, float)) else "N/A"
lat_us = float(lat_ns) / 1000    if isinstance(lat_ns, float) else "N/A"

print(f"\n  Latency summary  (source: {OUTPUT_DIR}/my_prj/solution1/syn/report/my_prj_csynth.rpt):")
print(f"    Clock period  : {clk_ns} ns  ({1000/clk_ns:.0f} MHz)")
print(f"    HLS latency   : {lat_cyc} cycles"
      + (f"  = {lat_ns:.1f} ns  = {lat_us:.4f} μs" if isinstance(lat_ns, float) else ""))
print(f"    HLS II        : {ii_cyc} cycles")
print(f"    CNN reference : 18.9 μs  (QKeras, wide precision, from coherent_csi.py)")
if isinstance(lat_us, float) and lat_us > 0:
    print(f"    BDT speedup   : {18.9 / lat_us:.0f}×  faster than CNN")


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 7 — PYNQ deployment data
# ═══════════════════════════════════════════════════════════════════════════════

print("\n" + "=" * 60)
print("STEP 7 — PYNQ / KV260 deployment")
print("=" * 60)

if DEPLOY_PYNQ:
    # Load the already-trained conifer model JSON with a new PYNQ-specific config.
    # This avoids re-running HLS synthesis — the model structure is preserved.
    pynq_cfg = conifer.backends.xilinxhls.auto_config()
    pynq_cfg["OutputDir"]    = PYNQ_OUTPUT_DIR
    pynq_cfg["ProjectName"]  = PYNQ_PROJECT_NAME
    pynq_cfg["XilinxPart"]   = FPGA_PART   # overridden by board, but set for clarity
    pynq_cfg["AcceleratorConfig"] = {
        "Board": "kv260",
        "InterfaceType": "float",   # float32 I/O — matches z-score normalized inputs
    }

    print(f"  Loading trained model from {OUTPUT_DIR}/my_prj.json with KV260 AcceleratorConfig …")
    pynq_model = conifer.model.load_model(
        f"{OUTPUT_DIR}/my_prj.json", new_config=pynq_cfg
    )
    pynq_model.write()

    print(f"  Building bitstream → {PYNQ_OUTPUT_DIR}/")
    print(f"  Monitor: tail -f {PYNQ_OUTPUT_DIR}/build.log")
    print("  (Warning: HLS + Vivado implementation takes ~20 minutes)")
    pynq_model.build(synth=True, bitfile=True, package=True)

    # Save test data alongside the project for on-board validation
    pynq_data_dir = Path(PYNQ_OUTPUT_DIR) / "pynq_data"
    pynq_data_dir.mkdir(exist_ok=True)
    n_save = min(N_PYNQ, len(X_test))
    # Save feature-selected test inputs — conifer model expects (N, N_TOP_FEATURES)
    np.save(pynq_data_dir / "X_test.npy",        X_test_sel[:n_save].astype(np.float32))
    np.save(pynq_data_dir / "y_test.npy",        y_test[:n_save])
    np.save(pynq_data_dir / "y_xgboost_ref.npy", y_prob[:n_save].astype(np.float32))
    np.save(pynq_data_dir / "y_sklearn_ref.npy",  y_prob_sk[:n_save].astype(np.float32))
    np.save(pynq_data_dir / "top_feat_idx.npy",  top_feat_idx)
    print(f"  Saved {n_save} test samples ({n_conifer_features} features) → {pynq_data_dir}/")

    print(f"\n  Deployment files:")
    print(f"    {PYNQ_OUTPUT_DIR}/{PYNQ_PROJECT_NAME}.zip  ← transfer this to KV260")
    print(f"\n  On the KV260 board:")
    print(f"    unzip {PYNQ_PROJECT_NAME}.zip")
    print(f"    # then in Python:")
    print(f"    import conifer, numpy as np")
    print(f"    feat_idx = np.load('top_feat_idx.npy')          # shape ({n_conifer_features},)")
    print(f"    accelerator = conifer.backends.xilinxhls.runtime.ZynqDriver(")
    print(f"        '{PYNQ_PROJECT_NAME}.bit', batch_size=1)")
    print(f"    # X_raw: z-score normalized waveform, shape (N, 1250)")
    print(f"    y_pynq = accelerator.decision_function(X_raw[:, feat_idx])")
    print(f"    # sigmoid(y_pynq) > 0.5 → signal")
else:
    print("  DEPLOY_PYNQ=False — skipping PYNQ deployment.")
    print(f"  Set DEPLOY_PYNQ=True to build a packaged bitstream for KV260.")
    print(f"  Requires {OUTPUT_DIR}/my_prj.json (produced by STEP 4 above).")

# ═══════════════════════════════════════════════════════════════════════════════
# FINAL SUMMARY
# ═══════════════════════════════════════════════════════════════════════════════

print("\n" + "=" * 60)
print("FINAL SUMMARY")
print("=" * 60)

print(f"\n  Model config:")
print(f"    n_estimators : {best_n}  max_depth={MAX_DEPTH}  lr={LEARNING_RATE}")
print(f"    n_features   : {n_features}  (1250 z-score normalized waveform samples)")

print(f"\n  Test-set performance:")
print(f"    {'Model':<22} {'Accuracy':>10} {'AUC':>8}")
print(f"    {'-'*42}")
print(f"    {'XGBoost':22} {acc:>10.4f} {auc_val:>8.4f}")
print(f"    {'sklearn GBT (→ conifer)':22} {accuracy_score(y_test,(y_prob_sk>=0.5).astype(int)):>10.4f} {sklearn_auc(fpr_sk,tpr_sk):>8.4f}")
print(f"    {'conifer HLS emul':22} {acc_hls:>10.4f} {auc_hls:>8.4f}")
print(f"    {'CNN reference':22} {'~0.86':>10} {'~0.94':>8}")

cnn_us = 18.9
lat_str = f"{lat_us:.4f} μs = {lat_ns:.1f} ns" if isinstance(lat_us, float) else "see my_prj_csynth.rpt"
print(f"\n  FPGA latency comparison:")
print(f"    BDT (conifer)  : {lat_cyc} cycles  II=1 (pipelined)  →  {lat_str}")
print(f"    CNN (hls4ml)   : 3780 cycles  II=3772              →  18.9 μs")
if isinstance(lat_us, float) and lat_us > 0:
    print(f"    Speedup        : {cnn_us / lat_us:,.0f}×  (BDT is {cnn_us / lat_us:,.0f}× faster)")

print(f"\n  Target board  : KV260  ({FPGA_PART})")
print(f"  Output dir    : {OUTPUT_DIR}/")

# Parse Vivado resource report for comparison
vsynth_rpt = Path(OUTPUT_DIR) / "vivado_synth.rpt"
res = {"lut": "N/A", "ff": "N/A", "dsp": "N/A", "bram": "N/A"}
try:
    with open(vsynth_rpt) as f:
        for line in f:
            for key, pattern in [("lut",  "CLB LUTs*"),
                                  ("ff",   "CLB Registers"),
                                  ("dsp",  "DSPs"),
                                  ("bram", "Block RAM Tile")]:
                if pattern in line and "|" in line:
                    parts = [p.strip() for p in line.split("|")]
                    if len(parts) >= 3:
                        try:
                            res[key] = int(parts[2].replace(",", ""))
                        except ValueError:
                            pass
except Exception:
    pass

print(f"\n  Vivado resource comparison (BDT vs CNN):")
print(f"    {'Resource':<8} {'BDT':>12} {'CNN (QKeras)':>14}  {'BDT advantage'}")
print(f"    {'-'*55}")
cnn = {"lut": 204669, "ff": 56744, "dsp": 948, "bram": 144}
for key, label in [("lut","LUT"), ("ff","FF"), ("dsp","DSP"), ("bram","BRAM")]:
    bdt_v = res[key]
    cnn_v = cnn[key]
    if isinstance(bdt_v, int) and cnn_v > 0:
        ratio = cnn_v / bdt_v if bdt_v > 0 else float("inf")
        adv = f"{ratio:.0f}× fewer" if bdt_v > 0 else "none used"
    else:
        adv = ""
    print(f"    {label:<8} {str(bdt_v):>12} {str(cnn_v):>14}  {adv}")

print(f"\n  Saved plots:")
print(f"    roc_bdt.png")
print(f"    feature_importance_bdt.png")
print(f"    validation_truth_bdt.png")
print(f"    comparison_bdt_hls.png")
print("\nDone.")
