"""
plot_06_combined_roc.py — Combined ROC: BDT (XGBoost + conifer FPGA) vs
                           CNN (float + QKeras + hls4ml) on one plot.

Reads pre-computed scores from:
  ml_ready/          — test labels
  csi_bdt_prj/       — BDT models
  fpga_results.npz   — KV260 on-board scores (from run_inference.py)
  roc_all_models.png is replaced by this script's output.

Outputs:
  plot_06_combined_roc.png
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

ML_DIR  = "ml_ready"
BDT_DIR = "csi_bdt_prj"

def roc_np(y_true, y_score):
    order  = np.argsort(-y_score)
    y_true = np.asarray(y_true, dtype=float)[order]
    tp = np.cumsum(y_true); fp = np.cumsum(1 - y_true)
    tpr = np.concatenate([[0], tp / tp[-1]])
    fpr = np.concatenate([[0], fp / fp[-1]])
    return fpr, tpr, float(np.trapz(tpr, fpr))

print("Loading test data …")
mu, sig_stat = np.load(f"{ML_DIR}/norm_stats.npy")
X_test = np.load(f"{ML_DIR}/X_test.npy").astype(np.float32)
y_test = np.load(f"{ML_DIR}/y_test.npy")
X_z    = (X_test - mu) / (sig_stat + 1e-8)

curves = []   # list of (label, fpr, tpr, auc, linestyle, color)

# ── BDT: XGBoost ──────────────────────────────────────────────────────────────
xgb_path = Path(f"{BDT_DIR}/xgboost_model.json")
if xgb_path.is_file():
    import xgboost as xgb
    clf = xgb.XGBClassifier(); clf.load_model(str(xgb_path))
    y_prob = clf.predict_proba(X_z)[:, 1]
    fpr, tpr, auc = roc_np(y_test, y_prob)
    curves.append(("XGBoost BDT (1250 feat)", fpr, tpr, auc, "-",  "tomato"))
    print(f"  XGBoost AUC = {auc:.4f}")

# ── BDT: sklearn GBT (250 features, conifer source model) ─────────────────────
feat_path = Path(f"{BDT_DIR}/top_feat_idx.npy")
if feat_path.is_file():
    top_feat_idx = np.load(str(feat_path))
    X_sel = X_z[:, top_feat_idx]
    from sklearn.ensemble import GradientBoostingClassifier
    X_train = np.load(f"{ML_DIR}/X_train.npy").astype(np.float32)
    y_train = np.load(f"{ML_DIR}/y_train.npy")
    X_tr_z  = (X_train - mu) / (sig_stat + 1e-8)
    n_pos = int(y_train.sum()); n_neg = len(y_train) - n_pos
    sw = np.where(y_train==1, len(y_train)/(2*n_pos), len(y_train)/(2*n_neg))
    clf_sk = GradientBoostingClassifier(n_estimators=50, max_depth=5,
                                         learning_rate=0.3, random_state=42)
    clf_sk.fit(X_tr_z[:, top_feat_idx], y_train, sample_weight=sw)
    y_prob_sk = clf_sk.predict_proba(X_sel)[:, 1]
    fpr, tpr, auc = roc_np(y_test, y_prob_sk)
    curves.append(("sklearn GBT (250 feat, → FPGA)", fpr, tpr, auc, "--", "tomato"))
    print(f"  sklearn GBT AUC = {auc:.4f}")

# ── BDT: KV260 on-board FPGA scores ───────────────────────────────────────────
fpga_path = Path("fpga_results.npz")
if fpga_path.is_file():
    d = np.load(str(fpga_path))
    y_fpga = d["y_prob"]
    fpr, tpr, auc = roc_np(y_test[:len(y_fpga)], y_fpga)
    curves.append(("BDT on KV260 FPGA", fpr, tpr, auc, ":", "tomato"))
    print(f"  KV260 FPGA AUC = {auc:.4f}")

# ── CNN: load from hls4ml comparison file if exists ───────────────────────────
for tag, label, ls, col in [
    ("csi_hls4ml_prj_float_logit_wide_zscore",
     "CNN Float (hls4ml)", "-", "steelblue"),
    ("csi_hls4ml_prj_q_logit_wide_zscore",
     "CNN QKeras 8-bit (hls4ml)", "--", "steelblue"),
]:
    # Try to load saved CNN scores (would need to be saved separately)
    score_path = Path(f"{tag}_test_scores.npy")
    if score_path.is_file():
        y_cnn = np.load(str(score_path))
        fpr, tpr, auc = roc_np(y_test, y_cnn)
        curves.append((label, fpr, tpr, auc, ls, col))
        print(f"  {label} AUC = {auc:.4f}")

# ── Plot ──────────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 6))
fig.suptitle("CsI Classifier — Combined ROC Comparison", fontsize=13, fontweight="bold")

# Full ROC
ax = axes[0]
for label, fpr, tpr, auc, ls, col in curves:
    ax.plot(fpr, tpr, color=col, ls=ls, lw=2, label=f"{label}  AUC={auc:.4f}")
ax.plot([0,1],[0,1],"gray",ls=":",lw=1)
ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
ax.set_title("ROC Curve (full)"); ax.legend(fontsize=8, loc="lower right")
ax.grid(True, ls=":", alpha=0.4); ax.set_xlim(0,1); ax.set_ylim(0,1.02)

# Low FPR zoom
ax = axes[1]
for label, fpr, tpr, auc, ls, col in curves:
    ax.plot(fpr, tpr, color=col, ls=ls, lw=2, label=f"{label}  AUC={auc:.4f}")
ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
ax.set_title("ROC Curve (low FPR zoom)"); ax.legend(fontsize=8)
ax.grid(True, ls=":", alpha=0.4)
ax.set_xlim(0, 0.3); ax.set_ylim(0.5, 1.02)

plt.tight_layout()
plt.savefig("plot_06_combined_roc.png", dpi=150, bbox_inches="tight")
plt.close()
print("  Saved → plot_06_combined_roc.png")
print("\n  Note: CNN curves require *_test_scores.npy files.")
print("  Add to coherent_csi.py after Step 10:")
print("    np.save(f'{OUTPUT_DIR}_test_scores.npy', y_hls_float)")
print("    np.save(f'{OUTPUT_DIR_Q}_test_scores.npy', y_hls_qkeras)")
