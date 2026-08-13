"""
plot_07_inference.py — On-board KV260 inference results.

Reads fpga_results.npz (saved by run_inference.py on the board and SCP'd back).
Also reads pynq_data/ scores if available.

Outputs:
  plot_07a_inference_roc.png
  plot_07b_inference_scores.png
  plot_07c_inference_scatter.png
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

ML_DIR = "ml_ready"

def roc_np(y_true, y_score):
    order  = np.argsort(-y_score)
    y_true = np.asarray(y_true, dtype=float)[order]
    tp = np.cumsum(y_true); fp = np.cumsum(1 - y_true)
    tpr = np.concatenate([[0], tp / tp[-1]])
    fpr = np.concatenate([[0], fp / fp[-1]])
    return fpr, tpr, float(np.trapz(tpr, fpr))

# ── Load data ─────────────────────────────────────────────────────────────────
fpga_path = Path("fpga_results.npz")
pynq_path = Path("pynq_data")

if fpga_path.is_file():
    d = np.load(str(fpga_path))
    y_prob_fpga = d["y_prob"]
    y_sk_ref    = d["y_sk_ref"]
    y_xgb_ref   = d["y_xgb_ref"]
    y_test      = d["y_test"]
    print(f"  Loaded fpga_results.npz  N={len(y_test)}")
elif (pynq_path / "y_sklearn_ref.npy").is_file():
    y_prob_fpga = None
    y_sk_ref    = np.load(str(pynq_path / "y_sklearn_ref.npy"))
    y_xgb_ref   = np.load(str(pynq_path / "y_xgboost_ref.npy"))
    y_test      = np.load(str(pynq_path / "y_test.npy"))
    print("  fpga_results.npz not found — plotting float references only")
else:
    print("  No inference results found.")
    print("  Run run_inference.py on the board and SCP fpga_results.npz back.")
    exit(0)

sig = y_test == 1
bkg = y_test == 0

# ── 07a — ROC ─────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
fig.suptitle("KV260 FPGA Inference — ROC Comparison", fontsize=13, fontweight="bold")

for ax, xlim, title in [(axes[0], (0.0, 1.0), "Full ROC"),
                          (axes[1], (0.0, 0.3), "Low FPR zoom")]:
    if y_prob_fpga is not None:
        fpr, tpr, auc = roc_np(y_test, y_prob_fpga)
        ax.plot(fpr, tpr, "tomato", lw=2.5, ls="-",
                label=f"KV260 FPGA  AUC={auc:.4f}")
    fpr_sk,  tpr_sk,  auc_sk  = roc_np(y_test, y_sk_ref)
    fpr_xgb, tpr_xgb, auc_xgb = roc_np(y_test, y_xgb_ref)
    ax.plot(fpr_sk,  tpr_sk,  "steelblue", lw=2, ls="--",
            label=f"sklearn GBT (float)  AUC={auc_sk:.4f}")
    ax.plot(fpr_xgb, tpr_xgb, "seagreen",  lw=2, ls=":",
            label=f"XGBoost (float)  AUC={auc_xgb:.4f}")
    ax.plot([0,1],[0,1],"gray",ls=":",lw=1)
    ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
    ax.set_title(title); ax.legend(fontsize=8); ax.grid(True, ls=":", alpha=0.4)
    ax.set_xlim(*xlim)
    ax.set_ylim(0.5 if xlim[0] > 0 else 0, 1.02)

plt.tight_layout()
plt.savefig("plot_07a_inference_roc.png", dpi=150, bbox_inches="tight")
plt.close()
print("  Saved → plot_07a_inference_roc.png")

# ── 07b — Score distributions ─────────────────────────────────────────────────
scores = []
if y_prob_fpga is not None:
    scores.append(("KV260 FPGA", y_prob_fpga, "tomato"))
scores += [("sklearn GBT (float)", y_sk_ref, "steelblue"),
           ("XGBoost (float)",     y_xgb_ref, "seagreen")]

ncols = len(scores)
fig, axes = plt.subplots(1, ncols, figsize=(5*ncols, 4), sharey=True)
fig.suptitle("Output Score Distributions — Signal vs Background",
             fontsize=13, fontweight="bold")
if ncols == 1: axes = [axes]

bins = np.linspace(0, 1, 50)
for ax, (label, yp, col) in zip(axes, scores):
    ax.hist(yp[bkg], bins=bins, density=True, color="steelblue",
            alpha=0.65, label="Background", edgecolor="none")
    ax.hist(yp[sig], bins=bins, density=True, color="tomato",
            alpha=0.65, label="Signal",     edgecolor="none")
    ax.axvline(0.5, color="black", ls="--", lw=1)
    se = float((yp[sig] >= 0.5).mean())
    br = float((yp[bkg]  < 0.5).mean())
    ax.set_xlabel("Output probability"); ax.set_ylabel("Density")
    ax.set_title(f"{label}\nSigEff={se:.3f}  BkgRej={br:.3f}")
    ax.legend(fontsize=8); ax.grid(True, ls=":", alpha=0.4)

plt.tight_layout()
plt.savefig("plot_07b_inference_scores.png", dpi=150, bbox_inches="tight")
plt.close()
print("  Saved → plot_07b_inference_scores.png")

# ── 07c — Scatter: FPGA vs float references ────────────────────────────────────
if y_prob_fpga is None:
    print("  Skipping 07c — no FPGA scores available")
else:
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle("FPGA Score vs Float Reference", fontsize=13, fontweight="bold")

    for ax, y_ref, ref_label in [
        (axes[0], y_sk_ref,  "sklearn GBT probability"),
        (axes[1], y_xgb_ref, "XGBoost probability"),
    ]:
        ax.scatter(y_ref[bkg], y_prob_fpga[bkg], s=5, alpha=0.35,
                   color="steelblue", label="Background")
        ax.scatter(y_ref[sig], y_prob_fpga[sig], s=5, alpha=0.35,
                   color="tomato",    label="Signal")
        ax.plot([0,1],[0,1],"k--",lw=1,label="y = x (perfect)")
        mae  = float(np.abs(y_ref - y_prob_fpga).mean())
        corr = float(np.corrcoef(y_ref, y_prob_fpga)[0, 1])
        ax.set_xlabel(ref_label); ax.set_ylabel("KV260 FPGA probability")
        ax.set_title(f"MAE={mae:.4f}  Corr={corr:.4f}")
        ax.legend(fontsize=8); ax.grid(True, ls=":", alpha=0.4)

    plt.tight_layout()
    plt.savefig("plot_07c_inference_scatter.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  Saved → plot_07c_inference_scatter.png")
