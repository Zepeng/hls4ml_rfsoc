"""
plot_04_bdt.py — BDT training results: feature importance with signal window,
                 ROC curves, score distributions, working point.

Reads from csi_bdt_prj/ (produced by csi_bdt.py with SYNTHESIZE=True).

Outputs:
  plot_04a_feature_importance.png
  plot_04b_bdt_roc.png
  plot_04c_bdt_scores.png
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

ML_DIR   = "ml_ready"
BDT_DIR  = "csi_bdt_prj"
DOWNSAMPLE = 8
DS_LEN     = 1250
SIG_WIN_LO = 1000
SIG_WIN_HI = 3000

def roc_curve_np(y_true, y_score):
    order  = np.argsort(-y_score)
    y_true = np.asarray(y_true, dtype=float)[order]
    tp = np.cumsum(y_true);  fp = np.cumsum(1 - y_true)
    tpr = np.concatenate([[0], tp / tp[-1]])
    fpr = np.concatenate([[0], fp / fp[-1]])
    return fpr, tpr, float(np.trapz(tpr, fpr))

# ── Load BDT project outputs ───────────────────────────────────────────────────
xgb_model_path = f"{BDT_DIR}/xgboost_model.json"
feat_idx_path  = f"{BDT_DIR}/top_feat_idx.npy"

if not Path(xgb_model_path).is_file():
    print(f"  {xgb_model_path} not found — run csi_bdt.py first")
    exit(1)

import xgboost as xgb
clf = xgb.XGBClassifier()
clf.load_model(xgb_model_path)
importances = clf.feature_importances_

top_feat_idx = np.load(feat_idx_path) if Path(feat_idx_path).is_file() else None

# Load test data
mu, sig_stat = np.load(f"{ML_DIR}/norm_stats.npy")
X_test = np.load(f"{ML_DIR}/X_test.npy").astype(np.float32)
y_test = np.load(f"{ML_DIR}/y_test.npy")
X_z    = (X_test - mu) / (sig_stat + 1e-8)

y_prob_xgb = clf.predict_proba(X_z)[:, 1]

# ── 04a — Feature importance with signal window ────────────────────────────────
top_n   = min(60, len(importances))
top_idx = np.argsort(importances)[::-1][:top_n]
top_idx_sorted = top_idx[np.argsort(top_idx)]   # sort by time bin index

t_ds    = np.arange(DS_LEN) * DOWNSAMPLE
win_lo  = SIG_WIN_LO // DOWNSAMPLE
win_hi  = SIG_WIN_HI // DOWNSAMPLE

fig, axes = plt.subplots(2, 1, figsize=(14, 7))
fig.suptitle("XGBoost Feature Importance — Waveform Time Bins", fontsize=13, fontweight="bold")

ax = axes[0]
colors = ["tomato" if (win_lo <= i <= win_hi) else "steelblue" for i in top_idx]
ax.bar(range(top_n), importances[top_idx], color=colors, edgecolor="none")
ax.set_xticks(range(top_n))
ax.set_xticklabels([f"t{i}" for i in top_idx], rotation=90, fontsize=6)
ax.set_ylabel("Feature importance (gain)")
ax.set_title(f"Top-{top_n} features by importance  (red = in signal window bins {win_lo}–{win_hi})")
ax.grid(True, ls=":", alpha=0.4, axis="y")

ax = axes[1]
ax.bar(range(DS_LEN), importances, color="steelblue", alpha=0.5, edgecolor="none")
ax.axvspan(win_lo, win_hi, color="gold", alpha=0.3, label="Signal window")
if top_feat_idx is not None:
    for idx in top_feat_idx:
        ax.axvline(idx, color="tomato", lw=0.4, alpha=0.6)
    ax.axvline(-1, color="tomato", lw=1.5, label=f"Top {len(top_feat_idx)} selected features")
ax.set_xlabel("Downsampled time bin index")
ax.set_ylabel("Feature importance (gain)")
ax.set_title("All 1250 features — importance vs time position")
ax.legend(fontsize=9)
ax.grid(True, ls=":", alpha=0.4, axis="y")

plt.tight_layout()
plt.savefig("plot_04a_feature_importance.png", dpi=150, bbox_inches="tight")
plt.close()
print("  Saved → plot_04a_feature_importance.png")

# ── 04b — ROC curves ──────────────────────────────────────────────────────────
from sklearn.ensemble import GradientBoostingClassifier

# Reload sklearn GBT on selected features if available
if top_feat_idx is not None:
    X_sel = X_z[:, top_feat_idx]
    n_pos = int((y_test == 1).sum())
    n_neg = len(y_test) - n_pos
    sample_weight = np.where(
        y_test == 1,
        len(y_test) / (2.0 * n_pos),
        len(y_test) / (2.0 * n_neg),
    )
    clf_sk = GradientBoostingClassifier(
        n_estimators=clf.n_estimators, max_depth=5,
        learning_rate=0.3, random_state=42
    )
    # Try loading from saved JSON if re-training is too slow
    X_train = np.load(f"{ML_DIR}/X_train.npy").astype(np.float32)
    y_train = np.load(f"{ML_DIR}/y_train.npy")
    X_train_z = (X_train - mu) / (sig_stat + 1e-8)
    n_pos_tr = int(y_train.sum()); n_neg_tr = len(y_train) - n_pos_tr
    sw_tr = np.where(y_train==1, len(y_train)/(2*n_pos_tr), len(y_train)/(2*n_neg_tr))
    clf_sk.fit(X_train_z[:, top_feat_idx], y_train, sample_weight=sw_tr)
    y_prob_sk = clf_sk.predict_proba(X_sel)[:, 1]
else:
    y_prob_sk = y_prob_xgb  # fallback

fig, axes = plt.subplots(1, 2, figsize=(13, 5))
fig.suptitle("BDT Classifier Performance", fontsize=13, fontweight="bold")

ax = axes[0]
for label, yp, ls, col in [
    ("XGBoost (1250 feat)",        y_prob_xgb, "-",  "tomato"),
    ("sklearn GBT (250 feat→FPGA)", y_prob_sk,  "--", "steelblue"),
]:
    fpr, tpr, auc = roc_curve_np(y_test, yp)
    ax.plot(fpr, tpr, color=col, ls=ls, lw=2, label=f"{label}  AUC={auc:.4f}")
ax.plot([0,1],[0,1],"gray",ls=":",lw=1)
ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
ax.set_title("ROC Curve"); ax.legend(fontsize=9)
ax.grid(True, ls=":", alpha=0.4)
ax.set_xlim(0, 1); ax.set_ylim(0, 1.02)

# Working point
ax = axes[1]
thresholds = np.linspace(0, 1, 300)
sig_eff_xgb = [(y_prob_xgb[y_test==1] >= t).mean() for t in thresholds]
bkg_rej_xgb = [(y_prob_xgb[y_test==0] <  t).mean() for t in thresholds]
sig_eff_sk  = [(y_prob_sk[y_test==1]  >= t).mean() for t in thresholds]
bkg_rej_sk  = [(y_prob_sk[y_test==0]  <  t).mean() for t in thresholds]

ax.plot(thresholds, sig_eff_xgb, "tomato",    lw=1.5, label="XGBoost sig eff")
ax.plot(thresholds, bkg_rej_xgb, "tomato",    lw=1.5, ls="--", label="XGBoost bkg rej")
ax.plot(thresholds, sig_eff_sk,  "steelblue", lw=1.5, label="sklearn sig eff")
ax.plot(thresholds, bkg_rej_sk,  "steelblue", lw=1.5, ls="--", label="sklearn bkg rej")
ax.axvline(0.5, color="gray", ls=":", lw=1)
ax.set_xlabel("Threshold"); ax.set_ylabel("Rate")
ax.set_title("Signal efficiency & background rejection")
ax.legend(fontsize=8); ax.grid(True, ls=":", alpha=0.4)

plt.tight_layout()
plt.savefig("plot_04b_bdt_roc.png", dpi=150, bbox_inches="tight")
plt.close()
print("  Saved → plot_04b_bdt_roc.png")

# ── 04c — Score distributions ─────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
fig.suptitle("BDT Output Score Distributions", fontsize=13, fontweight="bold")

for ax, yp, title in [(axes[0], y_prob_xgb, "XGBoost (1250 features)"),
                       (axes[1], y_prob_sk,  "sklearn GBT (250 features → FPGA)")]:
    bins = np.linspace(0, 1, 50)
    ax.hist(yp[y_test==0], bins=bins, density=True, color="steelblue",
            alpha=0.7, label="Background", edgecolor="none")
    ax.hist(yp[y_test==1], bins=bins, density=True, color="tomato",
            alpha=0.7, label="Signal",     edgecolor="none")
    ax.axvline(0.5, color="black", ls="--", lw=1, label="threshold=0.5")
    ax.set_xlabel("Output probability"); ax.set_ylabel("Density")
    ax.set_title(title); ax.legend(fontsize=8)
    ax.grid(True, ls=":", alpha=0.4)

plt.tight_layout()
plt.savefig("plot_04c_bdt_scores.png", dpi=150, bbox_inches="tight")
plt.close()
print("  Saved → plot_04c_bdt_scores.png")
