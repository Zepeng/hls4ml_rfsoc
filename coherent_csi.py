"""
CsI waveform signal/background classifier — Option B training + hls4ml synthesis.

Pipeline:
  1.  Load RFSoC-ready splits (X_train, X_val, X_test, y_train, y_val, y_test)
  2.  Build float model (3-conv architecture, INPUT_LENGTH=1250)
  3.  Train float model to convergence
  4.  Build QKeras 8-bit model, transfer float weights, QAT fine-tune
  5.  Weight distributions
  6.  Keras inference + test-set evaluation
  7.  Precision profiling — weight & activation range → ap_fixed recommendations
  8.  hls4ml conversion — float model  (Vitis backend, io_stream)
  9.  hls4ml conversion — QKeras model
  10. Bit-accurate emulation + Keras vs hls4ml comparison
  11. C synthesis + Vivado logic synthesis
  12. Parse reports + final summary table

Target board : KV260  (xck26-sfvc784-2LV-c)
Clock period : 5 ns  (200 MHz)
"""

import os
import pprint
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.metrics import roc_curve, auc as sklearn_auc, accuracy_score

os.environ["PATH"] = os.environ.get("XILINX_VITIS", "") + "/bin:" + os.environ["PATH"]

import tensorflow as tf
from tensorflow.keras.layers import (
    Input, Activation, GlobalAveragePooling1D, Dense
)
from tensorflow.keras.regularizers import l1
from tensorflow.keras.models import Model
import tensorflow.keras.callbacks as kc

import qkeras
from qkeras import QConv1D, QDense, QActivation

import hls4ml

# ── Configuration ──────────────────────────────────────────────────────────────
ML_DIR         = os.environ.get("CSI_ML_DIR", "ml_ready_rfsoc_fake")
INPUT_LENGTH   = 1250
# The higher-AUC reference training script uses z-score normalized inputs,
# no BatchNorm, no L1 regularization, and trainable biases.
L1_REG         = 0.0
SYNTHESIZE     = os.environ.get("CSI_CNN_SYNTHESIZE", "1").strip().lower() \
                 not in ("0", "false", "no")

# Preprocessing options:
#   "zscore" : use ml_ready/norm_stats.npy exactly as in the reference script
#   "scale"  : divide by INPUT_SCALE
#   "none"   : only cast to float32
# For best accuracy, keep this as "zscore". Apply the same preprocessing in
# the deployed data path before feeding the HLS block.
PREPROCESS_MODE = "zscore"
NORM_STATS_PATH = f"{ML_DIR}/norm_stats.npy"
INPUT_SCALE    = 64.0
SCALE_TAG      = "zscore" if PREPROCESS_MODE == "zscore" else (f"scale{int(INPUT_SCALE)}" if PREPROCESS_MODE == "scale" and INPUT_SCALE != 1.0 else "raw")

# hls4ml export mode. Logit export avoids sigmoid LUT distortion; use threshold 0.
EXPORT_LOGITS  = True
HLS_OUTPUT_LAYER = "output_dense" if EXPORT_LOGITS else "output_sigmoid"
HLS_SCORE_THRESHOLD = 0.0 if EXPORT_LOGITS else 0.5
HLS_OUTPUT_KIND = "logit" if EXPORT_LOGITS else "sigmoid"

# hls4ml precision mode: start with "wide" until Keras ≈ hls4ml, then try "profile".
HLS_PRECISION_MODE = "wide"
WIDE_RESULT_PRECISION = "ap_fixed<32,16>"
WIDE_ACCUM_PRECISION  = "ap_fixed<40,20>"
WIDE_DEFAULT_PRECISION = "ap_fixed<32,16>"
PROFILE_DEFAULT_PRECISION = "ap_fixed<24,10>"

# Input precision for waveform_in: range [-64, +64), 9 fractional bits.
# Verified against actual data: z-score max=42.3, p99.9=6.5, fraction clipped=0.
# 16-bit total keeps Conv1 multiply in a single DSP48E2 (same II benefit as narrower widths).
# Applied in both wide and profile modes — set WAVEFORM_IN_PRECISION = None to disable.
WAVEFORM_IN_PRECISION = "ap_fixed<16,7>"
WAVEFORM_IN_RANGE_MAX = 64.0  # runtime range check threshold

# Optional layer tracing. Turn on only for small N_EMULATE because traces are slow.
ENABLE_HLS_TRACE = False
N_TRACE = 32

OUTPUT_DIR     = f"csi_hls4ml_prj_float_{HLS_OUTPUT_KIND}_{HLS_PRECISION_MODE}_{SCALE_TAG}"
OUTPUT_DIR_Q   = f"csi_hls4ml_prj_q_{HLS_OUTPUT_KIND}_{HLS_PRECISION_MODE}_{SCALE_TAG}"

# PYNQ / KV260 deployment
# Requires hls4ml PR #1134: pip install git+https://github.com/steltze/hls4ml.git@vitis_accelerator_ip_flow
# and kv260 entries in supported_boards.json + TCL/driver templates (see README).
DEPLOY_PYNQ       = False
PYNQ_OUTPUT_DIR_Q = f"csi_hls4ml_prj_kv260_{HLS_OUTPUT_KIND}_{HLS_PRECISION_MODE}_{SCALE_TAG}"
N_PYNQ            = 1000   # test samples to save for on-board validation

# Training flags. Model paths include SCALE_TAG because input scaling changes the model.
TRAIN_FLOAT    = True
TRAIN_QAT      = True
FLOAT_MODEL_PATH  = f"{ML_DIR}/float_model_{SCALE_TAG}.keras"
QKERAS_MODEL_PATH = f"{ML_DIR}/qkeras_model_{SCALE_TAG}.keras"

BATCH_SIZE       = 256
FLOAT_LR         = 1e-3
FLOAT_EPOCHS     = 200
FLOAT_PATIENCE   = 15

# QAT LR can be closer to the float LR now because the model has no BatchNorm
# and activations are no longer clipped to <1.
QAT_LR           = 5e-5
QAT_EPOCHS       = 120
QAT_PATIENCE     = 20
FREEZE_BN_DURING_QAT = False

# QKeras quantization. With z-score inputs, the activation ranges are much
# smaller than in the raw-input version, but keep several integer bits to avoid
# activation clipping during QAT.
Q_WEIGHT_BITS    = 8
Q_WEIGHT_INT     = 0
Q_BIAS_BITS      = 16
Q_BIAS_INT       = 6
Q_ACT_BITS       = 8
Q_ACT_INT_1      = 4
Q_ACT_INT_MID    = 4
Q_ACT_INT_FC     = 4

N_PROFILE        = 1000
N_FRAC_BITS      = 12

# ═══════════════════════════════════════════════════════════════════════════════
# Helpers
# Helpers
# ═══════════════════════════════════════════════════════════════════════════════

def print_environment():
    import sys
    print("\nEnvironment:")
    print("  Python      :", sys.version.replace("\n", " "))
    print("  TensorFlow  :", tf.__version__)
    print("  hls4ml      :", getattr(hls4ml, "__version__", "unknown"))
    print("  qkeras      :", getattr(qkeras, "__version__", "unknown"))
    print("  XILINX_VITIS:", os.environ.get("XILINX_VITIS", "not set"))


def print_array_stats(name, x):
    x = np.asarray(x).ravel()
    print(f"\n  {name} stats:")
    print(f"    shape       : {x.shape}")
    print(f"    min/max     : {x.min():.6g} / {x.max():.6g}")
    print(f"    mean/std    : {x.mean():.6g} / {x.std():.6g}")
    print(f"    percentiles : p0.1={np.percentile(x,0.1):.6g}, "
          f"p1={np.percentile(x,1):.6g}, "
          f"p50={np.percentile(x,50):.6g}, "
          f"p99={np.percentile(x,99):.6g}, "
          f"p99.9={np.percentile(x,99.9):.6g}")



def ensure_channel_dim(x):
    """Return array with shape (N, INPUT_LENGTH, 1)."""
    x = np.asarray(x)
    if x.ndim == 2:
        if x.shape[1] != INPUT_LENGTH:
            raise ValueError(f"Expected waveform length {INPUT_LENGTH}, got {x.shape}")
        return x[..., np.newaxis]
    if x.ndim == 3 and x.shape[1] == INPUT_LENGTH and x.shape[2] == 1:
        return x
    raise ValueError(f"Unexpected X shape {x.shape}; expected (N,{INPUT_LENGTH}) or (N,{INPUT_LENGTH},1)")


def preprocess_waveforms(x, name="X"):
    """Apply the selected preprocessing and return float32 (N, INPUT_LENGTH, 1)."""
    x = np.asarray(x)
    if x.ndim == 3 and x.shape[-1] == 1:
        x2 = x[..., 0]
    elif x.ndim == 2:
        x2 = x
    else:
        raise ValueError(f"Unexpected {name} shape {x.shape}")

    x2 = x2.astype(np.float32)

    if PREPROCESS_MODE == "zscore":
        mu, sig = np.load(NORM_STATS_PATH)
        mu = np.asarray(mu, dtype=np.float32).squeeze()
        sig = np.asarray(sig, dtype=np.float32).squeeze()
        print(f"\n  Applying z-score normalization to {name}: ({name} - mu) / (sig + 1e-8)")
        print(f"    mu shape={mu.shape}, sig shape={sig.shape}")
        x2 = (x2 - mu) / (sig + 1e-8)
        if WAVEFORM_IN_PRECISION is not None:
            amax = float(np.abs(x2).max())
            p999 = float(np.percentile(np.abs(x2), 99.9))
            clip_frac = float(np.mean(np.abs(x2) >= WAVEFORM_IN_RANGE_MAX))
            print(f"    Range check for {WAVEFORM_IN_PRECISION} (max={WAVEFORM_IN_RANGE_MAX}):")
            print(f"      abs max={amax:.4f}  p99.9={p999:.4f}  "
                  f"fraction clipped={clip_frac:.6f}")
            if amax >= WAVEFORM_IN_RANGE_MAX:
                print(f"    WARNING: {amax:.4f} >= {WAVEFORM_IN_RANGE_MAX} — "
                      f"increase WAVEFORM_IN_PRECISION integer bits before synthesis")
            else:
                print(f"    OK: all values fit in {WAVEFORM_IN_PRECISION}")
    elif PREPROCESS_MODE == "scale":
        print(f"\n  Applying input normalization to {name}: {name} /= {INPUT_SCALE:g}")
        x2 = x2 / INPUT_SCALE
    elif PREPROCESS_MODE == "none":
        print(f"\n  No amplitude preprocessing applied to {name}; only casting to float32")
    else:
        raise ValueError(f"Unknown PREPROCESS_MODE={PREPROCESS_MODE}")

    return x2[..., np.newaxis].astype(np.float32)


def check_layer_sizes(model):
    print(f"\n  Layer size check for {model.name}:")
    for layer in model.layers:
        if layer.__class__.__name__ in ["Conv1D", "Dense", "QConv1D", "QDense"]:
            if len(layer.get_weights()) > 0:
                w    = layer.get_weights()[0]
                size = np.prod(w.shape)
                flag = ("✗ TOO LARGE — use Resource strategy"
                        if size > 4096 else "✓")
                print(f"    {layer.name:25s}: {size:>6,} weights  {flag}")


def get_effective_kernel_weights(layer):
    """Return effective kernel weights. For QKeras, prefer quantized weights."""
    if hasattr(layer, "get_quantized_weights"):
        try:
            qw = layer.get_quantized_weights()
            if len(qw) > 0:
                return np.asarray(qw[0]).flatten()
        except Exception:
            pass
    if len(layer.get_weights()) > 0:
        return np.asarray(layer.get_weights()[0]).flatten()
    return None


def do_weights(model):
    all_weights = {}
    for layer in model.layers:
        if isinstance(layer, tf.keras.layers.BatchNormalization):
            continue
        w = get_effective_kernel_weights(layer)
        if w is None:
            continue
        all_weights[layer.name] = w
        print(f"  Layer {layer.name}: % zeros = "
              f"{100 * np.sum(w == 0) / np.size(w):.1f}%  "
              f"min/max={w.min():.5g}/{w.max():.5g}")

    labels_w = list(reversed(sorted(all_weights.keys())))
    histos_w = [all_weights[k] for k in labels_w]
    if not histos_w:
        print("  No kernel weights to plot.")
        return

    fig, ax = plt.subplots(figsize=(10, 5))
    bins = np.linspace(-1.5, 1.5, 50)
    ax.hist(histos_w, bins, histtype="stepfilled", stacked=True,
            label=labels_w, edgecolor="black")
    ax.legend(frameon=False, loc="upper left", fontsize=8)
    ax.set_ylabel("Number of Weights")
    ax.set_xlabel("Weights")
    ax.set_title(f"Effective kernel weight distribution — {model.name}")
    plt.tight_layout()
    fname = f"weights_{model.name}.png"
    plt.savefig(fname, dpi=150)
    plt.close()
    print(f"  Saved → {fname}")


class BestModelSaver(kc.Callback):
    """
    ModelCheckpoint replacement that avoids the SaveOptions / native-keras
    format conflict present in some TF/Keras version combinations.
    Calls model.save() directly without passing SaveOptions.
    """
    def __init__(self, filepath, monitor="val_auc", mode="max", verbose=1):
        super().__init__()
        self.filepath = filepath
        self.monitor  = monitor
        self.verbose  = verbose
        self._cmp     = (lambda a, b: a > b) if mode == "max" \
                        else (lambda a, b: a < b)
        self.best     = -np.inf if mode == "max" else np.inf

    def on_epoch_end(self, epoch, logs=None):
        current = (logs or {}).get(self.monitor)
        if current is None:
            return
        if self._cmp(current, self.best):
            if self.verbose:
                print(f"\nEpoch {epoch + 1}: {self.monitor} improved "
                      f"{self.best:.5f} → {current:.5f}  "
                      f"saving → {self.filepath}")
            self.best = current
            self.model.save(self.filepath)


def plot_training_history(history, title, fname):
    """Plot loss / accuracy / AUC training curves."""
    has_auc = "auc" in history.history
    ncols   = 3 if has_auc else 2
    fig, axes = plt.subplots(1, ncols, figsize=(6 * ncols, 4))
    fig.suptitle(title, fontsize=12, fontweight="bold")

    for ax, metric, ylabel in zip(
        axes,
        ["loss", "accuracy"] + (["auc"] if has_auc else []),
        ["Loss", "Accuracy"] + (["AUC"] if has_auc else []),
    ):
        ax.plot(history.history[metric],          label="Train",
                color="steelblue", linewidth=1.5)
        ax.plot(history.history[f"val_{metric}"], label="Val",
                color="tomato",    linewidth=1.5)
        ax.set_xlabel("Epoch")
        ax.set_ylabel(ylabel)
        ax.set_title(ylabel)
        ax.legend(fontsize=9)
        ax.grid(True, linestyle=":", alpha=0.4)

    plt.tight_layout()
    plt.savefig(fname, dpi=150)
    plt.close()
    print(f"  Saved → {fname}")


def transfer_weights(float_model, qmodel):
    """
    Transfer trained weights from float model into QKeras model for QAT.

    Layer names are identical between the two models.  In the z-score/baseline
    architecture, Conv/Dense layers use trainable biases and no BatchNorm, so
    most layers copy directly. Shape-matching fallback is kept for robustness.
    """
    float_dict = {l.name: l for l in float_model.layers}
    transferred, skipped = [], []

    for qlayer in qmodel.layers:
        name = qlayer.name
        if name not in float_dict:
            skipped.append(name)
            continue

        flayer   = float_dict[name]
        f_w      = flayer.get_weights()
        q_w      = qlayer.get_weights()

        if len(f_w) == 0 or len(q_w) == 0:
            skipped.append(f"{name} (no weights)")
            continue

        if len(f_w) == len(q_w):
            # Identical structure — direct copy
            qlayer.set_weights(f_w)
            transferred.append(name)

        elif len(f_w) < len(q_w):
            # QKeras layer has extra tensors (e.g. bias added to QConv1D).
            # Copy by shape match; initialise unmatched tensors to zero.
            new_w = []
            fi    = 0
            for qw in q_w:
                if fi < len(f_w) and f_w[fi].shape == qw.shape:
                    new_w.append(f_w[fi])
                    fi += 1
                else:
                    new_w.append(np.zeros_like(qw))
            qlayer.set_weights(new_w)
            transferred.append(f"{name} (partial — {len(q_w) - len(f_w)} zero-init)")

        else:
            skipped.append(f"{name} (shape mismatch f={len(f_w)} q={len(q_w)})")

    print(f"\n  Transferred ({len(transferred)}):")
    for t in transferred:
        print(f"    {t}")
    if skipped:
        print(f"  Skipped ({len(skipped)}): {skipped}")


def plot_keras_vs_hls4ml(y_true, y_keras, y_hls, label="Model",
                        score_threshold=0.5, score_name="output score"):
    y_true  = np.asarray(y_true).ravel()
    y_keras = np.asarray(y_keras).ravel()
    y_hls   = np.asarray(y_hls).ravel()

    acc_k = accuracy_score(y_true, y_keras >= score_threshold)
    acc_h = accuracy_score(y_true, y_hls   >= score_threshold)
    fpr_k, tpr_k, _ = roc_curve(y_true, y_keras)
    fpr_h, tpr_h, _ = roc_curve(y_true, y_hls)
    auc_k = sklearn_auc(fpr_k, tpr_k)
    auc_h = sklearn_auc(fpr_h, tpr_h)
    mae   = np.abs(y_keras - y_hls).mean()
    corr  = np.corrcoef(y_keras, y_hls)[0, 1]

    print(f"\n  [{label}]")
    print(f"    Accuracy Keras  : {acc_k:.4f}   AUC: {auc_k:.4f}")
    print(f"    Accuracy hls4ml : {acc_h:.4f}   AUC: {auc_h:.4f}")
    print(f"    MAE (Keras vs hls4ml): {mae:.6f}")
    print(f"    Corr(Keras,hls4ml): {corr:.6f}")

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle(f"{label}: Keras vs hls4ml emulation", fontsize=12, fontweight="bold")

    ax = axes[0]
    ax.plot(fpr_k, tpr_k, color="steelblue", linewidth=2, label=f"Keras  AUC={auc_k:.4f}")
    ax.plot(fpr_h, tpr_h, color="tomato", linewidth=2, linestyle="--", label=f"hls4ml AUC={auc_h:.4f}")
    ax.plot([0, 1], [0, 1], color="gray", linestyle=":", linewidth=1)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC curve")
    ax.legend(fontsize=9)
    ax.grid(True, linestyle=":", alpha=0.4)
    ax.set_xlim(0.0, 1.0); ax.set_ylim(0.0, 1.05)
    ax.text(0.05, 0.95, f"Acc Keras={acc_k:.3f}\nAcc hls4ml={acc_h:.3f}",
            transform=ax.transAxes, fontsize=9, verticalalignment="top",
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.7))

    ax = axes[1]
    ax.scatter(y_keras, y_hls, s=3, alpha=0.4, color="steelblue")
    lims = [min(y_keras.min(), y_hls.min()), max(y_keras.max(), y_hls.max())]
    ax.plot(lims, lims, color="tomato", linewidth=1.5, linestyle="--", label="y = x (perfect)")
    ax.set_xlabel(f"Keras {score_name}")
    ax.set_ylabel(f"hls4ml {score_name}")
    ax.set_title(f"Output scatter  MAE={mae:.6f}")
    ax.legend(fontsize=9)
    ax.grid(True, linestyle=":", alpha=0.4)

    plt.tight_layout()
    fname = f"comparison_{label.replace(' ', '_')}.png"
    plt.savefig(fname, dpi=150)
    plt.close()
    print(f"    Saved → {fname}")
    return acc_k, acc_h, auc_k, auc_h, mae


def score_debug(name, y_true, y_keras, y_hls, threshold):
    y_true  = np.asarray(y_true).ravel()
    y_keras = np.asarray(y_keras).ravel()
    y_hls   = np.asarray(y_hls).ravel()
    diff    = y_hls - y_keras
    print(f"\nScore diagnostics — {name}")
    for tag, y in [("Keras", y_keras), ("hls4ml", y_hls)]:
        print(f"  {tag:6s}: min/max={y.min():.6g}/{y.max():.6g}  "
              f"p1/p50/p99={np.percentile(y,1):.6g}/"
              f"{np.percentile(y,50):.6g}/{np.percentile(y,99):.6g}  "
              f"frac >= threshold={np.mean(y >= threshold):.4f}")
    print(f"  hls-Keras: mean/std={diff.mean():.6g}/{diff.std():.6g}  "
          f"MAE/maxabs={np.mean(np.abs(diff)):.6g}/{np.max(np.abs(diff)):.6g}")
    print(f"  corrcoef : {np.corrcoef(y_keras, y_hls)[0,1]:.6f}")



def plot_validation_truth(y_val, y_val_score, y_test, y_test_score, fname="validation_truth_hls_script.png"):
    from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

    fpr_t, tpr_t, _ = roc_curve(y_test, y_test_score)
    auc_t = sklearn_auc(fpr_t, tpr_t)
    fpr_v, tpr_v, _ = roc_curve(y_val, y_val_score)
    auc_v = sklearn_auc(fpr_v, tpr_v)

    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle("Validation Output / Truth", fontsize=13, fontweight="bold")

    ax = axes[0, 0]
    ax.hist(y_val_score[y_val == 0], bins=50, range=(0, 1), color="steelblue", alpha=0.7, density=True, label="Background (truth=0)")
    ax.hist(y_val_score[y_val == 1], bins=50, range=(0, 1), color="tomato", alpha=0.7, density=True, label="Signal (truth=1)")
    ax.set_xlabel("Model output score"); ax.set_ylabel("Density"); ax.set_title("Score distribution")
    ax.legend(fontsize=9); ax.grid(True, linestyle=":", alpha=0.4)

    ax = axes[0, 1]
    ax.hist(y_val_score[y_val == 0], bins=50, range=(0, 1), color="steelblue", alpha=0.7, density=True, label="Background")
    ax.hist(y_val_score[y_val == 1], bins=50, range=(0, 1), color="tomato", alpha=0.7, density=True, label="Signal")
    ax.set_yscale("log"); ax.set_xlabel("Model output score"); ax.set_ylabel("Density (log)"); ax.set_title("Score distribution (log scale)")
    ax.legend(fontsize=9); ax.grid(True, linestyle=":", alpha=0.4)

    ax = axes[0, 2]
    ax.plot(fpr_v, tpr_v, color="tomato", linewidth=2, label=f"Val  AUC = {auc_v:.4f}")
    ax.plot(fpr_t, tpr_t, color="steelblue", linewidth=2, linestyle="--", label=f"Test AUC = {auc_t:.4f}")
    ax.plot([0, 1], [0, 1], color="gray", linestyle=":", linewidth=1)
    ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate"); ax.set_title("ROC Curve")
    ax.legend(fontsize=9); ax.grid(True, linestyle=":", alpha=0.4)

    threshold = 0.5
    y_val_pred = (y_val_score >= threshold).astype(int)
    cm = confusion_matrix(y_val, y_val_pred)
    ax = axes[1, 0]
    ConfusionMatrixDisplay(cm, display_labels=["Background", "Signal"]).plot(ax=ax, colorbar=False, cmap="Blues")
    ax.set_title(f"Confusion matrix (threshold={threshold})")

    thresholds = np.linspace(0, 1, 200)
    sig_eff = np.array([(y_val_score[y_val == 1] >= t).mean() for t in thresholds])
    bkg_rej = np.array([(y_val_score[y_val == 0] < t).mean() for t in thresholds])
    se_at_05 = float((y_val_score[y_val == 1] >= threshold).mean())
    br_at_05 = float((y_val_score[y_val == 0] < threshold).mean())

    ax = axes[1, 1]
    ax.plot(thresholds, sig_eff, color="tomato", linewidth=1.5, label="Signal efficiency")
    ax.plot(thresholds, bkg_rej, color="steelblue", linewidth=1.5, label="Background rejection")
    ax.axvline(threshold, color="gray", linestyle="--", linewidth=1)
    ax.scatter([threshold], [se_at_05], color="tomato", zorder=5, label=f"Sig eff @ 0.5 = {se_at_05:.3f}")
    ax.scatter([threshold], [br_at_05], color="steelblue", zorder=5, label=f"Bkg rej @ 0.5 = {br_at_05:.3f}")
    ax.set_xlabel("Threshold"); ax.set_ylabel("Rate"); ax.set_title("Signal efficiency & background rejection vs threshold")
    ax.legend(fontsize=8); ax.grid(True, linestyle=":", alpha=0.4)

    ax = axes[1, 2]
    ax.plot(1 - bkg_rej, sig_eff, color="tomato", linewidth=2)
    ax.scatter([1 - br_at_05], [se_at_05], color="black", zorder=5, s=60,
               label=f"threshold=0.5\nsig eff={se_at_05:.3f}\nbkg rej={br_at_05:.3f}")
    ax.set_xlabel("Background efficiency (FPR)"); ax.set_ylabel("Signal efficiency (TPR)"); ax.set_title("Signal eff vs Background eff")
    ax.legend(fontsize=8, loc="lower right"); ax.grid(True, linestyle=":", alpha=0.4)

    plt.tight_layout()
    plt.savefig(fname, dpi=150, bbox_inches="tight")
    plt.close()

    tn, fp, fn, tp = cm.ravel()
    print(f"\n  Saved → {fname}")
    print("\n  Working point summary (threshold=0.5, validation):")
    print(f"    TP={tp}  FP={fp}  TN={tn}  FN={fn}")
    print(f"    Signal efficiency    : {se_at_05:.4f}  ({tp}/{tp+fn})")
    print(f"    Background rejection : {br_at_05:.4f}  ({tn}/{tn+fp})")
    print(f"    Precision            : {tp/(tp+fp):.4f}")
    print(f"    Val AUC              : {auc_v:.4f}")
    print(f"    Test AUC             : {auc_t:.4f}")



def plot_combined_roc(y_true,
                      y_float, y_hls_float,
                      y_qkeras, y_hls_qkeras):
    fpr_f,  tpr_f,  _ = roc_curve(y_true, y_float)
    fpr_hf, tpr_hf, _ = roc_curve(y_true, y_hls_float)
    fpr_q,  tpr_q,  _ = roc_curve(y_true, y_qkeras)
    fpr_hq, tpr_hq, _ = roc_curve(y_true, y_hls_qkeras)

    auc_f  = sklearn_auc(fpr_f,  tpr_f)
    auc_hf = sklearn_auc(fpr_hf, tpr_hf)
    auc_q  = sklearn_auc(fpr_q,  tpr_q)
    auc_hq = sklearn_auc(fpr_hq, tpr_hq)

    fig, ax = plt.subplots(figsize=(8, 7))
    ax.plot(fpr_f,  tpr_f,  color="steelblue", linewidth=2, linestyle="-",
            label=f"Float  Keras  AUC={auc_f:.4f}")
    ax.plot(fpr_hf, tpr_hf, color="steelblue", linewidth=2, linestyle="--",
            label=f"Float  hls4ml AUC={auc_hf:.4f}")
    ax.plot(fpr_q,  tpr_q,  color="tomato",    linewidth=2, linestyle="-",
            label=f"QKeras Keras  AUC={auc_q:.4f}")
    ax.plot(fpr_hq, tpr_hq, color="tomato",    linewidth=2, linestyle="--",
            label=f"QKeras hls4ml AUC={auc_hq:.4f}")
    ax.plot([0, 1], [0, 1], color="gray", linestyle=":", linewidth=1)
    ax.set_xlabel("False Positive Rate", fontsize=11)
    ax.set_ylabel("True Positive Rate",  fontsize=11)
    ax.set_title("CsI Classifier — Float vs QKeras, Keras vs hls4ml",
                 fontsize=11, fontweight="bold")
    ax.legend(fontsize=9, loc="lower right")
    ax.grid(True, linestyle=":", alpha=0.4)
    ax.set_xlim(0.0, 1.0); ax.set_ylim(0.0, 1.05)
    plt.tight_layout()
    plt.savefig("roc_all_models.png", dpi=150)
    plt.close()
    print("  Saved → roc_all_models.png")


def get_reports(indir: str) -> dict:
    data = {}
    report_vsynth = Path(f"{indir}/vivado_synth.rpt")
    report_csynth = Path(
        f"{indir}/myproject_prj/solution1/syn/report/csynth.rpt"
    )

    if report_vsynth.is_file():
        with report_vsynth.open() as f:
            lines = np.array(f.readlines())
        try:
            # UltraScale+ columns: Name | Used | Fixed | Prohibited | Available | Util%
            data["lut"]  = int(lines[np.array(["CLB LUTs*"       in l for l in lines])][0].split("|")[2].strip())
            data["ff"]   = int(lines[np.array(["CLB Registers"   in l for l in lines])][0].split("|")[2].strip())
            data["bram"] = float(lines[np.array(["Block RAM Tile" in l for l in lines])][0].split("|")[2].strip())
            data["dsp"]  = int(lines[np.array(["DSPs"            in l for l in lines])][0].split("|")[2].strip())

            data["lut_avail"]  = int(lines[np.array(["CLB LUTs*"       in l for l in lines])][0].split("|")[5].strip())
            data["ff_avail"]   = int(lines[np.array(["CLB Registers"   in l for l in lines])][0].split("|")[5].strip())
            data["bram_avail"] = int(lines[np.array(["Block RAM Tile"  in l for l in lines])][0].split("|")[5].strip())
            data["dsp_avail"]  = int(lines[np.array(["DSPs"            in l for l in lines])][0].split("|")[5].strip())

            data["lut_pct"]  = 100.0 * data["lut"]  / data["lut_avail"]  if data["lut_avail"]  else float("nan")
            data["ff_pct"]   = 100.0 * data["ff"]   / data["ff_avail"]   if data["ff_avail"]   else float("nan")
            data["bram_pct"] = 100.0 * data["bram"] / data["bram_avail"] if data["bram_avail"] else float("nan")
            data["dsp_pct"]  = 100.0 * data["dsp"]  / data["dsp_avail"]  if data["dsp_avail"]  else float("nan")
        except (IndexError, ValueError) as e:
            print(f"  Warning parsing vsynth report: {e}")
    else:
        print(f"  vsynth report not found: {report_vsynth}")

    if report_csynth.is_file():
        with report_csynth.open() as f:
            lines = f.readlines()
        try:
            # Find the top-level myproject row in the Vitis HLS schedule table
            for line in lines:
                if ("myproject" in line and
                        "Modules" not in line and "Loops" not in line and
                        line.strip().startswith("|")):
                    parts = line.split("|")
                    if len(parts) >= 8:
                        data["latency_cycles"] = int(parts[4].strip())
                        data["latency_us"]     = data["latency_cycles"] * 5.0 / 1000.0
                        ii_str = parts[7].strip().lstrip("-") or "0"
                        data["ii_cycles"]      = int(ii_str) if ii_str.isdigit() else 0
                        break
        except (IndexError, ValueError) as e:
            print(f"  Warning parsing csynth report: {e}")
    else:
        print(f"  csynth report not found: {report_csynth}")

    return data


def _safe_int_bits(a_max, guard=1):
    """Integer bits needed to represent ±a_max, plus guard bits."""
    return max(2, int(np.ceil(np.log2(abs(a_max) + 1e-8))) + 1 + guard)


def profile_precision(keras_model, X_profile, label="model", n_frac=8):
    """
    Analyse weight and activation ranges of a trained Keras model.

    Returns
    -------
    accum_profile : dict  layer_name → accum/weight recommendation dicts
    result_prec   : dict  layer_name → ap_fixed<W,I> string for layer result

    Root-cause addressed:
      - Computes result precision for EVERY layer (input, BN, activation, GAP,
        compute) from actual forward-pass output maxima so that hls4ml 'auto'
        entries that resolve to the global default cannot overflow.
    """
    COMPUTE_CLASSES = ('Conv1D', 'QConv1D', 'Dense', 'QDense')
    TRACK_CLASSES   = COMPUTE_CLASSES + (
        'Activation', 'QActivation', 'BatchNormalization',
        'GlobalAveragePooling1D',
    )

    # ── Forward pass: collect per-layer output maxima ─────────────────────────
    layer_amaxes = {}
    for layer in keras_model.layers:
        if layer.__class__.__name__ not in TRACK_CLASSES:
            continue
        try:
            m   = tf.keras.Model(inputs=keras_model.input, outputs=layer.output)
            out = m.predict(X_profile, verbose=0)
            layer_amaxes[layer.name] = float(np.abs(out).max())
        except Exception:
            pass

    # ── Accumulator profile (compute layers only) ─────────────────────────────
    accum_profile = {}
    a_max_in      = float(np.abs(X_profile).max())

    for layer in keras_model.layers:
        lname  = layer.name
        lclass = layer.__class__.__name__

        if lclass not in COMPUTE_CLASSES:
            if lname in layer_amaxes:
                a_max_in = layer_amaxes[lname]
            continue

        weights = layer.get_weights()
        if not weights:
            continue

        kernel = weights[0]
        w_max  = float(np.abs(kernel).max())
        w_int  = max(1, int(np.ceil(np.log2(w_max + 1e-8))) + 1)

        if lclass in ('Conv1D', 'QConv1D'):
            k_size, in_ch, _ = kernel.shape
            n_mac = k_size * in_ch
        else:
            n_mac = kernel.shape[0]

        accum_max      = n_mac * w_max * a_max_in
        accum_int_safe = _safe_int_bits(accum_max, guard=1)
        w_total        = w_int + n_frac
        accum_total    = accum_int_safe + n_frac

        accum_profile[lname] = {
            'w_max':      w_max,
            'w_int':      w_int,
            'a_max_in':   a_max_in,
            'n_mac':      n_mac,
            'accum_max':  accum_max,
            'accum_int':  accum_int_safe,
            'weight_str': f"ap_fixed<{w_total},{w_int}>",
            'accum_str':  f"ap_fixed<{accum_total},{accum_int_safe}>",
        }

        if lname in layer_amaxes:
            a_max_in = layer_amaxes[lname]

    # ── Result precision for every layer (input, BN, act, GAP, compute) ───────
    result_prec = {}

    # Input layer — must represent raw data range
    inp_max = float(np.abs(X_profile).max())
    inp_int = _safe_int_bits(inp_max, guard=1)
    result_prec['waveform_in'] = f"ap_fixed<{inp_int + n_frac},{inp_int}>"

    # All tracked layers — from observed output maxima
    for lname, a_max in layer_amaxes.items():
        r_int = _safe_int_bits(a_max, guard=1)
        result_prec[lname] = f"ap_fixed<{r_int + n_frac},{r_int}>"

    # ── Print accumulator table ────────────────────────────────────────────────
    col = (f"  {'Layer':<22} {'w_max':>8} {'w_I':>5} {'a_in_max':>9} "
           f"{'n_mac':>6} {'accum_max':>10} {'accum_I':>8}  "
           f"{'Recommended accum precision'}")
    print(f"\n  Accumulator profile — {label}:")
    print(col)
    print("  " + "-" * (len(col) - 2))
    for lname, r in accum_profile.items():
        print(f"  {lname:<22} {r['w_max']:>8.4f} {r['w_int']:>5} "
              f"{r['a_max_in']:>9.4f} {r['n_mac']:>6} "
              f"{r['accum_max']:>10.3f} {r['accum_int']:>8}  "
              f"{r['accum_str']}")

    # ── Print result precision table ───────────────────────────────────────────
    print(f"\n  Result precision profile — {label}:")
    print(f"  {'Layer':<22} {'out_max':>10}  {'Recommended result precision'}")
    print("  " + "-" * 60)
    all_layers = {l.name: l for l in keras_model.layers}
    for lname, prec_str in result_prec.items():
        a_max = inp_max if lname == 'waveform_in' else layer_amaxes.get(lname, 0.0)
        print(f"  {lname:<22} {a_max:>10.4f}  {prec_str}")

    return accum_profile, result_prec


def apply_profiling_to_hls_config(hls_config, accum_profile,
                                   result_prec=None,
                                   accum_layers=None,
                                   result_layers=None):
    """
    Write profiling-derived precisions into an hls4ml config dict.

    accum_layers : layer names to update 'accum' (default: all in accum_profile)
    result_layers: layer names to update 'result' (default: all in result_prec)
    """
    # ── Accumulator precisions ─────────────────────────────────────────────────
    a_targets = accum_layers or list(accum_profile.keys())
    updated_a = []
    for lname in a_targets:
        if lname not in accum_profile:
            continue
        if lname not in hls_config.get("LayerName", {}):
            continue
        hls_config["LayerName"][lname].setdefault("Precision", {})
        hls_config["LayerName"][lname]["Precision"]["accum"] = \
            accum_profile[lname]["accum_str"]
        updated_a.append(
            f"    {lname:22s} → accum  = {accum_profile[lname]['accum_str']}"
        )

    # ── Result precisions ──────────────────────────────────────────────────────
    updated_r = []
    if result_prec:
        r_targets = result_layers or list(result_prec.keys())
        for lname in r_targets:
            if lname not in result_prec:
                continue
            if lname not in hls_config.get("LayerName", {}):
                continue
            hls_config["LayerName"][lname].setdefault("Precision", {})
            # Don't overwrite an already explicitly set result (e.g. output_dense)
            if "result" not in hls_config["LayerName"][lname]["Precision"] or \
               hls_config["LayerName"][lname]["Precision"]["result"] in ("auto",):
                hls_config["LayerName"][lname]["Precision"]["result"] = \
                    result_prec[lname]
                updated_r.append(
                    f"    {lname:22s} → result = {result_prec[lname]}"
                )

    total = len(updated_a) + len(updated_r)
    print(f"  Applied profiling to {total} precision field(s):")
    for u in updated_a + updated_r:
        print(u)


# ═══════════════════════════════════════════════════════════════════════════════
def make_hls_export_model(model, output_layer_name, name_suffix):
    return tf.keras.Model(
        inputs=model.input,
        outputs=model.get_layer(output_layer_name).output,
        name=f"{model.name}_{name_suffix}",
    )


def apply_wide_precision_to_hls_config(hls_config, preserve_qactivations=False):
    qactivation_names = {"act1", "act2", "act3", "act_fc1"}
    compute_names = {"conv1", "conv2", "conv3", "fc1", "output_dense"}
    for lname, lcfg in hls_config.get("LayerName", {}).items():
        lcfg.setdefault("Precision", {})
        prec = lcfg["Precision"]
        if not (preserve_qactivations and lname in qactivation_names):
            prec["result"] = WIDE_RESULT_PRECISION
        if lname in compute_names:
            prec["accum"] = WIDE_ACCUM_PRECISION
            lcfg["Strategy"] = "Latency"
            lcfg["ReuseFactor"] = 1
        if ENABLE_HLS_TRACE:
            lcfg["Trace"] = True
    hls_config.setdefault("Model", {})["TraceOutput"] = ENABLE_HLS_TRACE
    return hls_config


def build_hls_config(model, accum_profile, result_prec, label, preserve_qactivations=False):
    default_precision = WIDE_DEFAULT_PRECISION if HLS_PRECISION_MODE == "wide" else PROFILE_DEFAULT_PRECISION
    cfg = hls4ml.utils.config_from_keras_model(
        model, granularity="name", backend="Vitis", default_precision=default_precision,
    )
    if HLS_PRECISION_MODE == "wide":
        print(f"\n  Applying WIDE debug precision to {label} hls config")
        apply_wide_precision_to_hls_config(cfg, preserve_qactivations=preserve_qactivations)
    elif HLS_PRECISION_MODE == "profile":
        print(f"\n  Applying profiling results to {label} hls config")
        apply_profiling_to_hls_config(
            cfg, accum_profile=accum_profile, result_prec=result_prec,
            accum_layers=["conv1", "conv2", "conv3", "fc1", "output_dense"],
            result_layers=["waveform_in", "conv1", "bn_conv1", "act1",
                           "conv2", "bn_conv2", "act2", "conv3", "bn_conv3",
                           "act3", "gap", "fc1", "bn_fc1", "act_fc1", "output_dense"],
        )
        for name in ["conv1", "conv2", "conv3", "fc1", "output_dense"]:
            if name in cfg.get("LayerName", {}):
                cfg["LayerName"][name]["Strategy"] = "Latency"
                cfg["LayerName"][name]["ReuseFactor"] = 1
                cfg["LayerName"][name]["Trace"] = ENABLE_HLS_TRACE
        cfg.setdefault("Model", {})["TraceOutput"] = ENABLE_HLS_TRACE
    else:
        raise ValueError(f"Unknown HLS_PRECISION_MODE={HLS_PRECISION_MODE}")

    if WAVEFORM_IN_PRECISION is not None and "waveform_in" in cfg.get("LayerName", {}):
        cfg["LayerName"]["waveform_in"].setdefault("Precision", {})
        cfg["LayerName"]["waveform_in"]["Precision"]["result"] = WAVEFORM_IN_PRECISION
        print(f"  waveform_in result precision → {WAVEFORM_IN_PRECISION}")

    if "output_sigmoid" in cfg.get("LayerName", {}):
        cfg["LayerName"]["output_sigmoid"].setdefault("Precision", {})
        cfg["LayerName"]["output_sigmoid"]["Precision"]["result"] = "ap_fixed<18,2,RND,SAT>"
        cfg["LayerName"]["output_sigmoid"]["Precision"]["table"] = "ap_fixed<18,8>"
        cfg["LayerName"]["output_sigmoid"]["TableSize"] = 4096
    return cfg


def trace_compare(model, hls_model, X, label):
    if not ENABLE_HLS_TRACE:
        return
    X_dbg = np.ascontiguousarray(X[:N_TRACE])
    y_hls, hls_trace = hls_model.trace(X_dbg)
    keras_trace = hls4ml.model.profiling.get_ymodel_keras(model, X_dbg)
    print(f"\nLayer trace comparison — {label}")
    print(f"{'Layer':24s} {'Keras max':>12s} {'hls max':>12s} {'MAE':>12s} {'Max abs err':>14s}")
    for lname in hls_trace:
        if lname not in keras_trace:
            print(f"{lname:24s}  not found in Keras trace")
            continue
        a = np.asarray(keras_trace[lname]).ravel()
        b = np.asarray(hls_trace[lname]).ravel()
        n = min(len(a), len(b))
        a, b = a[:n], b[:n]
        print(f"{lname:24s} {np.max(np.abs(a)):12.5g} {np.max(np.abs(b)):12.5g} "
              f"{np.mean(np.abs(a-b)):12.5g} {np.max(np.abs(a-b)):14.5g}")


# Model definitions
# ═══════════════════════════════════════════════════════════════════════════════

def _reg():
    return l1(L1_REG) if L1_REG and L1_REG > 0 else None


def build_float_model(input_length: int = 1250) -> Model:
    """
    Match the higher-performing reference script:
      Conv1D(8,k=8,s=4,relu) -> Conv1D(16,k=4,s=4,relu)
      -> Conv1D(32,k=4,s=2,relu) -> GAP -> Dense(32,relu) -> Dense(1,sigmoid)

    Differences from the older hls4ml script:
      * z-score normalized input, not raw/64
      * no BatchNorm
      * no L1 by default
      * trainable biases enabled
      * conv2 kernel_size=4 instead of 8
    """
    inp = Input(shape=(input_length, 1), name="waveform_in")

    x = tf.keras.layers.Conv1D(
        8, kernel_size=8, strides=4, padding="same",
        activation="relu", kernel_initializer="glorot_uniform",
        kernel_regularizer=_reg(), use_bias=True, name="conv1",
    )(inp)

    x = tf.keras.layers.Conv1D(
        16, kernel_size=4, strides=4, padding="same",
        activation="relu", kernel_initializer="glorot_uniform",
        kernel_regularizer=_reg(), use_bias=True, name="conv2",
    )(x)

    x = tf.keras.layers.Conv1D(
        32, kernel_size=4, strides=2, padding="same",
        activation="relu", kernel_initializer="glorot_uniform",
        kernel_regularizer=_reg(), use_bias=True, name="conv3",
    )(x)

    x = GlobalAveragePooling1D(name="gap")(x)

    x = Dense(
        32, activation="relu", kernel_initializer="glorot_uniform",
        kernel_regularizer=_reg(), use_bias=True, name="fc1",
    )(x)

    x = Dense(1, name="output_dense")(x)
    out = Activation("sigmoid", name="output_sigmoid")(x)

    return Model(inp, out, name="csi_float")


def build_qmodel(input_length: int = 1250) -> Model:
    inp = Input(shape=(input_length, 1), name="waveform_in")
    qkernel = f"quantized_bits({Q_WEIGHT_BITS},{Q_WEIGHT_INT},alpha=1)"
    qbias   = f"quantized_bits({Q_BIAS_BITS},{Q_BIAS_INT},alpha=1)"

    x = QConv1D(
        8, kernel_size=8, strides=4, padding="same",
        kernel_quantizer=qkernel, bias_quantizer=qbias,
        kernel_initializer="glorot_uniform", kernel_regularizer=_reg(),
        use_bias=True, name="conv1",
    )(inp)
    x = QActivation(f"quantized_relu({Q_ACT_BITS},{Q_ACT_INT_1})", name="act1")(x)

    x = QConv1D(
        16, kernel_size=4, strides=4, padding="same",
        kernel_quantizer=qkernel, bias_quantizer=qbias,
        kernel_initializer="glorot_uniform", kernel_regularizer=_reg(),
        use_bias=True, name="conv2",
    )(x)
    x = QActivation(f"quantized_relu({Q_ACT_BITS},{Q_ACT_INT_MID})", name="act2")(x)

    x = QConv1D(
        32, kernel_size=4, strides=2, padding="same",
        kernel_quantizer=qkernel, bias_quantizer=qbias,
        kernel_initializer="glorot_uniform", kernel_regularizer=_reg(),
        use_bias=True, name="conv3",
    )(x)
    x = QActivation(f"quantized_relu({Q_ACT_BITS},{Q_ACT_INT_MID})", name="act3")(x)

    x = GlobalAveragePooling1D(name="gap")(x)

    x = QDense(
        32, kernel_quantizer=qkernel, bias_quantizer=qbias,
        kernel_initializer="glorot_uniform", kernel_regularizer=_reg(),
        use_bias=True, name="fc1",
    )(x)
    x = QActivation(f"quantized_relu({Q_ACT_BITS},{Q_ACT_INT_FC})", name="act_fc1")(x)

    # Keep the final logit layer floating in QAT by default. It is small, and
    # hls4ml fixed-point precision for output_dense is controlled separately.
    x = Dense(1, name="output_dense")(x)
    out = Activation("sigmoid", name="output_sigmoid")(x)
    return Model(inp, out, name="csi_qkeras")


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 1 — Load all data splits
# ═══════════════════════════════════════════════════════════════════════════════

print("=" * 60)
print("STEP 1 — Loading ml_ready/ data splits")
print("=" * 60)
print_environment()

X_train = np.load(f"{ML_DIR}/X_train.npy")
y_train = np.load(f"{ML_DIR}/y_train.npy")
X_val   = np.load(f"{ML_DIR}/X_val.npy")
y_val   = np.load(f"{ML_DIR}/y_val.npy")
X_test  = np.load(f"{ML_DIR}/X_test.npy")
y_test  = np.load(f"{ML_DIR}/y_test.npy")

print_array_stats("X_train raw", X_train)
print_array_stats("X_val raw", X_val)
print_array_stats("X_test raw", X_test)

X_train = preprocess_waveforms(X_train, "X_train")
X_val   = preprocess_waveforms(X_val,   "X_val")
X_test  = preprocess_waveforms(X_test,  "X_test")

print_array_stats(f"X_train {SCALE_TAG}", X_train)
print_array_stats(f"X_val {SCALE_TAG}", X_val)
print_array_stats(f"X_test {SCALE_TAG}", X_test)

for name, X, y in [("Train", X_train, y_train),
                    ("Val",   X_val,   y_val),
                    ("Test",  X_test,  y_test)]:
    print(f"  {name:5s}: X={X.shape}  y={y.shape}  "
          f"sig={int(y.sum()):,} ({100*y.mean():.1f}%)")

assert X_train.shape[1] == INPUT_LENGTH, \
    f"Waveform length mismatch: got {X_train.shape[1]}, expected {INPUT_LENGTH}"

# Class weights (sklearn balanced formula)
n_total  = len(y_train)
n_sig    = int(y_train.sum())
n_bkg    = n_total - n_sig
class_weight = {0: n_total / (2.0 * n_bkg),
                1: n_total / (2.0 * n_sig)}
print(f"\n  Class weights: bkg={class_weight[0]:.4f}  sig={class_weight[1]:.4f}")

print(f"\n  GPU devices: {tf.config.list_physical_devices('GPU')}")

# ═══════════════════════════════════════════════════════════════════════════════
# STEP 2 — Build float model
# ═══════════════════════════════════════════════════════════════════════════════

print("\n" + "=" * 60)
print("STEP 2 — Float model architecture")
print("=" * 60)

float_model = build_float_model(INPUT_LENGTH)
float_model.summary()
check_layer_sizes(float_model)

# ═══════════════════════════════════════════════════════════════════════════════
# STEP 3 — Train float model (or load if pre-trained)
# ═══════════════════════════════════════════════════════════════════════════════

print("\n" + "=" * 60)
print("STEP 3 — Float model training")
print("=" * 60)

if not TRAIN_FLOAT and Path(FLOAT_MODEL_PATH).is_file():
    print(f"  Loading pre-trained float model from {FLOAT_MODEL_PATH}")
    float_model = tf.keras.models.load_model(FLOAT_MODEL_PATH)
else:
    float_model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=FLOAT_LR),
        loss="binary_crossentropy",
        metrics=["accuracy", tf.keras.metrics.AUC(name="auc")],
    )

    float_callbacks = [
        kc.EarlyStopping(
            monitor="val_auc", patience=FLOAT_PATIENCE,
            mode="max", restore_best_weights=True, verbose=1,
        ),
        kc.ReduceLROnPlateau(
            monitor="val_auc", factor=0.5,
            patience=FLOAT_PATIENCE // 2, mode="max",
            min_lr=1e-6, verbose=1,
        ),
        BestModelSaver(
            filepath=FLOAT_MODEL_PATH, monitor="val_auc", mode="max", verbose=1,
        ),
    ]

    print(f"  Training for up to {FLOAT_EPOCHS} epochs "
          f"(early stop patience={FLOAT_PATIENCE}) …")
    float_history = float_model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=FLOAT_EPOCHS,
        batch_size=BATCH_SIZE,
        class_weight=class_weight,
        callbacks=float_callbacks,
        verbose=1,
    )
    plot_training_history(
        float_history,
        title="Float model — training history",
        fname="history_float.png",
    )

# Evaluate float model on test set
loss_f, acc_f, auc_f = float_model.evaluate(X_test, y_test, verbose=0)
print(f"\n  Float model — Test  loss={loss_f:.4f}  acc={acc_f:.4f}  auc={auc_f:.4f}")

# ═══════════════════════════════════════════════════════════════════════════════
# STEP 4 — Build QKeras model + weight transfer + QAT fine-tuning
# ═══════════════════════════════════════════════════════════════════════════════

print("\n" + "=" * 60)
print("STEP 4 — QKeras model + weight transfer + QAT fine-tuning")
print("=" * 60)

qmodel = build_qmodel(INPUT_LENGTH)
qmodel.summary()
check_layer_sizes(qmodel)

if not TRAIN_QAT and Path(QKERAS_MODEL_PATH).is_file():
    print(f"\n  Loading pre-trained QKeras model from {QKERAS_MODEL_PATH}")
    qmodel = tf.keras.models.load_model(
        QKERAS_MODEL_PATH,
        custom_objects=qkeras.get_custom_objects(),
    )
else:
    print("\n  Transferring weights: float → QKeras …")
    transfer_weights(float_model, qmodel)

    # Verify transfer — QKeras model should score close to float before QAT
    y_tmp_f = float_model.predict(X_val[:500], verbose=0).ravel()
    y_tmp_q = qmodel.predict(X_val[:500], verbose=0).ravel()
    mae_pre_qat = np.abs(y_tmp_f - y_tmp_q).mean()
    print(f"\n  Pre-QAT MAE (float vs QKeras on 500 val samples): {mae_pre_qat:.6f}")

    if FREEZE_BN_DURING_QAT:
        print("\n  Freezing BatchNormalization layers during QAT fine-tuning …")
        for layer in qmodel.layers:
            if isinstance(layer, tf.keras.layers.BatchNormalization):
                layer.trainable = False

    qmodel.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=QAT_LR),
        loss="binary_crossentropy",
        metrics=["accuracy", tf.keras.metrics.AUC(name="auc")],
    )

    qat_callbacks = [
        kc.EarlyStopping(
            monitor="val_auc", patience=QAT_PATIENCE,
            mode="max", restore_best_weights=True, verbose=1,
        ),
        kc.ReduceLROnPlateau(
            monitor="val_auc", factor=0.5,
            patience=QAT_PATIENCE // 2, mode="max",
            min_lr=1e-7, verbose=1,
        ),
        BestModelSaver(
            filepath=QKERAS_MODEL_PATH, monitor="val_auc", mode="max", verbose=1,
        ),
    ]

    print(f"\n  QAT fine-tuning for up to {QAT_EPOCHS} epochs "
          f"(LR={QAT_LR}, patience={QAT_PATIENCE}) …")
    qat_history = qmodel.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=QAT_EPOCHS,
        batch_size=BATCH_SIZE,
        class_weight=class_weight,
        callbacks=qat_callbacks,
        verbose=1,
    )
    plot_training_history(
        qat_history,
        title="QKeras model — QAT fine-tuning history",
        fname="history_qat.png",
    )

# Evaluate QKeras model on test set
loss_q, acc_q, auc_q = qmodel.evaluate(X_test, y_test, verbose=0)
print(f"\n  QKeras model — Test  loss={loss_q:.4f}  acc={acc_q:.4f}  auc={auc_q:.4f}")

auc_delta = auc_f - auc_q
print(f"  AUC degradation (float → QKeras): {auc_delta:+.4f}")
if auc_delta > 0.02:
    print("  ⚠ AUC delta > 0.02 — consider increasing QAT_EPOCHS, increasing bit width, or adding activation integer bits")
else:
    print("  ✓ AUC degradation within acceptable range")

# ═══════════════════════════════════════════════════════════════════════════════
# STEP 5 — Weight distributions
# ═══════════════════════════════════════════════════════════════════════════════

print("\n" + "=" * 60)
print("STEP 5 — Weight distributions")
print("=" * 60)

print("\n  Float model:")
do_weights(float_model)
print("\n  QKeras model:")
do_weights(qmodel)

# ═══════════════════════════════════════════════════════════════════════════════
# STEP 6 — Keras inference on test set
# ═══════════════════════════════════════════════════════════════════════════════

print("\n" + "=" * 60)
print("STEP 6 — Keras inference on test set")
print("=" * 60)

y_pred_float  = float_model.predict(X_test, verbose=0).ravel()
y_pred_qkeras = qmodel.predict(X_test, verbose=0).ravel()

fpr_f, tpr_f, _ = roc_curve(y_test, y_pred_float)
fpr_q, tpr_q, _ = roc_curve(y_test, y_pred_qkeras)

print(f"  Float  — Acc: {accuracy_score(y_test, y_pred_float>=0.5):.4f}  "
      f"AUC: {sklearn_auc(fpr_f, tpr_f):.4f}")
print(f"  QKeras — Acc: {accuracy_score(y_test, y_pred_qkeras>=0.5):.4f}  "
      f"AUC: {sklearn_auc(fpr_q, tpr_q):.4f}")

# Reference-style validation plot for the float model. This helps compare this
# hls4ml-oriented training script directly against the standalone training script.
y_val_score_float = float_model.predict(X_val, verbose=0).ravel()
plot_validation_truth(y_val, y_val_score_float, y_test, y_pred_float,
                      fname="validation_truth_float_hls_script.png")

float_hls_ref_model = make_hls_export_model(float_model, HLS_OUTPUT_LAYER, f"hls_{HLS_OUTPUT_KIND}")
q_hls_ref_model = make_hls_export_model(qmodel, HLS_OUTPUT_LAYER, f"hls_{HLS_OUTPUT_KIND}")

N_EMULATE   = min(2000, len(X_test))
X_test_em   = np.ascontiguousarray(X_test[:N_EMULATE])
y_test_em   = y_test[:N_EMULATE]
y_pred_f_em = float_hls_ref_model.predict(X_test_em, verbose=0).ravel()
y_pred_q_em = q_hls_ref_model.predict(X_test_em, verbose=0).ravel()

score_name = "logit" if EXPORT_LOGITS else "output score"
print_array_stats(f"Float Keras {score_name} reference", y_pred_f_em)
print_array_stats(f"QKeras Keras {score_name} reference", y_pred_q_em)

# ═══════════════════════════════════════════════════════════════════════════════
# STEP 7 — Precision profiling
# ═══════════════════════════════════════════════════════════════════════════════

print("\n" + "=" * 60)
print("STEP 7 — Precision profiling")
print("=" * 60)

X_profile = np.ascontiguousarray(X_val[:N_PROFILE])

print("\n  Float model:")
prof_float,  rprec_float  = profile_precision(float_hls_ref_model, X_profile,
                                               label="float_hls_ref",  n_frac=N_FRAC_BITS)

print("\n  QKeras model:")
prof_qkeras, rprec_qkeras = profile_precision(q_hls_ref_model, X_profile,
                                               label="qkeras_hls_ref", n_frac=N_FRAC_BITS)

# ═══════════════════════════════════════════════════════════════════════════════
# STEP 8 — hls4ml conversion: float model
# ═══════════════════════════════════════════════════════════════════════════════

print("\n" + "=" * 60)
print(f"STEP 8 — hls4ml conversion: float model ({HLS_OUTPUT_KIND}, {HLS_PRECISION_MODE})")
print("=" * 60)
hls_config = build_hls_config(float_hls_ref_model, prof_float, rprec_float, "float", preserve_qactivations=False)
print("\nhls4ml config (float):")
pprint.pprint(hls_config, depth=None, width=160)
hls_model = hls4ml.converters.convert_from_keras_model(
    float_hls_ref_model, hls_config=hls_config, output_dir=OUTPUT_DIR,
    backend="Vitis", io_type="io_stream", part="xck26-sfvc784-2LV-c")
hls_model.compile()

# ═══════════════════════════════════════════════════════════════════════════════
# STEP 9 — hls4ml conversion: QKeras model
# ═══════════════════════════════════════════════════════════════════════════════

print("\n" + "=" * 60)
print(f"STEP 9 — hls4ml conversion: QKeras model ({HLS_OUTPUT_KIND}, {HLS_PRECISION_MODE})")
print("=" * 60)
hls_config_q = build_hls_config(q_hls_ref_model, prof_qkeras, rprec_qkeras, "QKeras", preserve_qactivations=True)
print("\nhls4ml config (QKeras):")
pprint.pprint(hls_config_q, depth=None, width=160)
hls_model_q = hls4ml.converters.convert_from_keras_model(
    q_hls_ref_model, hls_config=hls_config_q, output_dir=OUTPUT_DIR_Q,
    backend="Vitis", io_type="io_stream", part="xck26-sfvc784-2LV-c")
hls_model_q.compile()

# ═══════════════════════════════════════════════════════════════════════════════
# STEP 10 — Bit-accurate emulation + comparison
# ═══════════════════════════════════════════════════════════════════════════════

print("\n" + "=" * 60)
print("STEP 10 — Bit-accurate emulation + Keras vs hls4ml comparison")
print("=" * 60)
y_hls_float  = hls_model.predict(X_test_em).ravel()
y_hls_qkeras = hls_model_q.predict(X_test_em).ravel()
score_debug("Float", y_test_em, y_pred_f_em, y_hls_float, HLS_SCORE_THRESHOLD)
score_debug("QKeras", y_test_em, y_pred_q_em, y_hls_qkeras, HLS_SCORE_THRESHOLD)
trace_compare(float_hls_ref_model, hls_model, X_test_em, "Float")
trace_compare(q_hls_ref_model, hls_model_q, X_test_em, "QKeras")

res_f = plot_keras_vs_hls4ml(y_test_em, y_pred_f_em, y_hls_float,
                             label=f"Float model {HLS_OUTPUT_KIND}",
                             score_threshold=HLS_SCORE_THRESHOLD, score_name=score_name)
res_q = plot_keras_vs_hls4ml(y_test_em, y_pred_q_em, y_hls_qkeras,
                             label=f"QKeras {Q_WEIGHT_BITS}-bit model {HLS_OUTPUT_KIND}",
                             score_threshold=HLS_SCORE_THRESHOLD, score_name=score_name)
plot_combined_roc(y_test_em, y_pred_f_em, y_hls_float, y_pred_q_em, y_hls_qkeras)

acc_k_f, acc_h_f, auc_k_f, auc_h_f, mae_f = res_f
acc_k_q, acc_h_q, auc_k_q, auc_h_q, mae_q = res_q

print(f"\n  {'Model':<20} {'Keras Acc':>10} {'hls4ml Acc':>11} {'Keras AUC':>10} {'hls4ml AUC':>11} {'MAE':>10}")
print("  " + "-" * 75)
print(f"  {'Float':20} {acc_k_f:>10.4f} {acc_h_f:>11.4f} {auc_k_f:>10.4f} {auc_h_f:>11.4f} {mae_f:>10.6f}")
print(f"  {f'QKeras {Q_WEIGHT_BITS}-bit':20} {acc_k_q:>10.4f} {acc_h_q:>11.4f} {auc_k_q:>10.4f} {auc_h_q:>11.4f} {mae_q:>10.6f}")

# ═══════════════════════════════════════════════════════════════════════════════
# STEP 11 — C synthesis + Vivado logic synthesis
# ═══════════════════════════════════════════════════════════════════════════════

print("\n" + "=" * 60)
print("STEP 11 — C synthesis + Vivado logic synthesis")
print("=" * 60)

if SYNTHESIZE:
    print("  Synthesizing float model …")
    print("  Monitor: tail -f csi_hls4ml_prj/vitis_hls.log")
    hls_model.build(csim=False, synth=True, vsynth=True)

    print("  Synthesizing QKeras model …")
    print("  Monitor: tail -f csi_hls4ml_prj_q/vitis_hls.log")
    hls_model_q.build(csim=False, synth=True, vsynth=True)
else:
    print("  SYNTHESIZE=False — reading existing reports.")

# ═══════════════════════════════════════════════════════════════════════════════
# STEP 12 — Parse reports + final summary
# ═══════════════════════════════════════════════════════════════════════════════

print("\n" + "=" * 60)
print("STEP 12 — Synthesis reports")
print("=" * 60)

data_float  = get_reports(OUTPUT_DIR)
data_qkeras = get_reports(OUTPUT_DIR_Q)

print("\n  Float model:")
pprint.pprint(data_float)
print(f"\n  QKeras {Q_WEIGHT_BITS}-bit model:")
pprint.pprint(data_qkeras)

print("\n" + "=" * 60)
print("FINAL SUMMARY")
print("=" * 60)

print(f"\n  Model performance (test set, N={len(X_test):,}):")
print(f"    Float   — AUC: {sklearn_auc(fpr_f, tpr_f):.4f}  "
      f"Acc: {accuracy_score(y_test, y_pred_float>=0.5):.4f}")
print(f"    QKeras  — AUC: {sklearn_auc(fpr_q, tpr_q):.4f}  "
      f"Acc: {accuracy_score(y_test, y_pred_qkeras>=0.5):.4f}")

print(f"\n  hls4ml emulation fidelity ({HLS_OUTPUT_KIND}, N={N_EMULATE}):")
print(f"    Float   MAE: {mae_f:.6f}  hls4ml AUC: {auc_h_f:.4f}")
print(f"    QKeras  MAE: {mae_q:.6f}  hls4ml AUC: {auc_h_q:.4f}")

print(f"\n  {'Metric':<22} {'Float':>12} {'QKeras 8-bit':>14}")
print("  " + "-" * 52)
for key, label in [
    ("latency_cycles", "Latency (cycles) "),
    ("latency_us",     "Latency (us)     "),
    ("ii_cycles",      "II (cycles)      "),
    ("lut",            "LUT              "),
    ("lut_pct",        "LUT (%)          "),
    ("ff",             "FF               "),
    ("ff_pct",         "FF (%)           "),
    ("bram",           "BRAM             "),
    ("bram_pct",       "BRAM (%)         "),
    ("dsp",            "DSP              "),
    ("dsp_pct",        "DSP (%)          "),
]:
    vf  = data_float.get(key,  "N/A")
    vq  = data_qkeras.get(key, "N/A")
    fmt = ".2f" if isinstance(vf, float) else "d" if isinstance(vf, int) else ""
    sf  = f"{vf:{fmt}}" if fmt else str(vf)
    sq  = f"{vq:{fmt}}" if fmt else str(vq)
    print(f"  {label:<22} {sf:>12} {sq:>14}")

print(f"\n  Target board  : KV260  (xck26-sfvc784-2LV-c)")
print(f"  Preprocessing : {PREPROCESS_MODE}  (tag={SCALE_TAG})")
print(f"  HLS output    : {HLS_OUTPUT_KIND}  threshold={HLS_SCORE_THRESHOLD}")
print(f"  HLS precision : {HLS_PRECISION_MODE}")
print(f"  Clock period  : 5 ns  (200 MHz)")
print(f"  IO type       : io_stream")
print(f"  Strategy      : Latency / RF=1  (compute layers)")
print(f"\n  Saved models:")
print(f"    {FLOAT_MODEL_PATH}")
print(f"    {QKERAS_MODEL_PATH}")
print(f"\n  Saved plots:")
print(f"    history_float.png")
print(f"    history_qat.png")
print(f"    weights_csi_float.png")
print(f"    weights_csi_qkeras.png")
print(f"    comparison_Float_model.png")
print(f"    comparison_QKeras_{Q_WEIGHT_BITS}-bit_model_{HLS_OUTPUT_KIND}.png")
print(f"    roc_all_models.png")

# ═══════════════════════════════════════════════════════════════════════════════
# STEP 13 — VitisAcceleratorIPFlow: bitstream generation for PYNQ on KV260
# ═══════════════════════════════════════════════════════════════════════════════

print("\n" + "=" * 60)
print("STEP 13 — PYNQ / KV260 bitstream generation")
print("=" * 60)

if not DEPLOY_PYNQ:
    print("  DEPLOY_PYNQ=False — skipping bitstream generation.")
    print("\n  To enable, set DEPLOY_PYNQ=True and ensure the following prerequisites:")
    print("  1. Install hls4ml PR #1134 (VitisAcceleratorIPFlow backend):")
    print("       git clone --recursive -b vitis_accelerator_ip_flow \\")
    print("           https://github.com/steltze/hls4ml.git")
    print("       pip install .")
    print("  2. Add KV260 board files to Vivado (SLAC cluster — no write access):")
    print("       mkdir -p ~/.Xilinx/Vivado/")
    print("       # Download board files from https://www.xilinx.com/products/boards-and-kits/kv260.html")
    print("       # Extract to ~/vivado_board_files/kv260/")
    print("       # In ~/.Xilinx/Vivado/Vivado_init.tcl:")
    print('       set_param board.repoPaths [list "/home/$USER/vivado_board_files"]')
    print("  3. Add kv260 to hls4ml VitisAcceleratorIPFlow backend:")
    print("       # Edit hls4ml/backends/vivado_accelerator/supported_boards.json")
    print("       #   (add kv260 entry based on zcu104, set part=xck26-sfvc784-2LV-c)")
    print("       # Copy hls4ml/templates/vivado_accelerator/zcu104/ → kv260/")
    print("       #   update part/board strings in axi_stream_design.tcl")
    print("       # Reinstall: pip install .")
else:
    print("  Deploying QKeras model with VitisAcceleratorIPFlow backend …")

    hls_model_pynq = hls4ml.converters.convert_from_keras_model(
        q_hls_ref_model,
        hls_config=hls_config_q,
        output_dir=PYNQ_OUTPUT_DIR_Q,
        backend='VitisAcceleratorIPFlow',
        board='kv260',
    )

    print(f"  Building bitstream → {PYNQ_OUTPUT_DIR_Q}/")
    print(f"  Monitor: tail -f {PYNQ_OUTPUT_DIR_Q}/vitis_hls.log")
    hls_model_pynq.build(csim=False, synth=True, export=True, bitfile=True)

    # Save z-score-preprocessed test samples for on-board validation
    pynq_data_dir = Path(PYNQ_OUTPUT_DIR_Q) / "pynq_data"
    pynq_data_dir.mkdir(exist_ok=True)
    n_save = min(N_PYNQ, len(X_test))
    np.save(pynq_data_dir / "X_test.npy",   X_test[:n_save].astype(np.float32))
    np.save(pynq_data_dir / "y_test.npy",   y_test[:n_save])
    y_ref = q_hls_ref_model.predict(X_test[:n_save], verbose=0).ravel().astype(np.float32)
    np.save(pynq_data_dir / "y_keras_ref.npy", y_ref)
    print(f"  Saved {n_save} test samples for on-board validation → {pynq_data_dir}/")
    print(f"    X_test.npy       : z-score normalized waveforms, shape {X_test[:n_save].shape}")
    print(f"    y_test.npy       : ground-truth labels")
    print(f"    y_keras_ref.npy  : QKeras {HLS_OUTPUT_KIND} reference scores (threshold={HLS_SCORE_THRESHOLD})")

    print("\n  Transfer to KV260 via SCP, then on the board:")
    print("    from pynq import Overlay")
    print(f"    import numpy as np")
    print(f"    ol = Overlay('/home/ubuntu/csi_deploy/myproject.bit')")
    print(f"    # Load AXI-stream driver (generated in {PYNQ_OUTPUT_DIR_Q}/python_drivers/)")
    print(f"    # Follow hls4ml-tutorial (vitis branch) part7a / part7b for full inference loop")
    print(f"    # Decision threshold: {HLS_SCORE_THRESHOLD}  (logit, {'>' if EXPORT_LOGITS else '>='} 0 = signal)")

print("\nDone.")
