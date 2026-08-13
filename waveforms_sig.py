import uproot
import numpy as np
import awkward as ak
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import os

from rfsoc_fake_preprocessing import (
    CHANNEL_NAMES,
    NOMINAL_RFSOC_ADC_SCALE,
    parse_trigger_phase_samples,
    SOURCE_BINS,
    single_channel_waveform_to_bdt_features,
    write_preprocessing_metadata,
)

# ── Configuration ──────────────────────────────────────────────────────────────
ROOT_FILE             = os.environ.get("CSI_SIG_BKG_ROOT", "MCBkg5000_10stats_0.root")
DIST_DIR              = os.environ.get("CSI_SIGNAL_DIST_DIR", "PeakDis_Sig")
BASELINE_LIBRARY_FILE = os.environ.get("CSI_BASELINE_LIBRARY", "baseline_library.npy")
PULSE_LIBRARY_FILE    = os.environ.get("CSI_PULSE_LIBRARY", "pulse_library.npy")
PRE_SAMPLES           = 10   # must match build_pulse_library.py
POST_SAMPLES          = 45   # must match build_pulse_library.py
PULSE_LEN             = PRE_SAMPLES + 1 + POST_SAMPLES
WAVEFORM_LEN          = 10_000
PULSE_SCALE           = float(os.environ.get("CSI_PULSE_SCALE", "6"))
SIG_RATE       = 1.0
SIGNAL_TIME_OFFSET_NS = float(os.environ.get("CSI_SIGNAL_TIME_OFFSET_NS", "2000"))
MAX_T          = 35_000
MIN_TOTAL_Q    = 5.0
MIN_SIG_HITS   = 5
DS_LEN         = SOURCE_BINS
# DT5751-count -> RFSoC-count calibration. The default assumes a 1 Vpp DT5751
# range and the nominal RFSoC4x2 input mapping. Override after bench calibration.
RFSOC_ADC_SCALE  = float(os.environ.get("RFSOC_ADC_SCALE", str(NOMINAL_RFSOC_ADC_SCALE)))
RFSOC_ADC_OFFSET = float(os.environ.get("RFSOC_ADC_OFFSET", "0.0"))
RFSOC_POLARITY   = int(os.environ.get("RFSOC_POLARITY", "1"))
RFSOC_ACTIVE_CHANNEL = os.environ.get("RFSOC_ACTIVE_CHANNEL", "ADC_D")
RFSOC_TRIGGER_PHASES = parse_trigger_phase_samples(
    os.environ.get("RFSOC_TRIGGER_PHASE_SAMPLES", "all")
)
CHUNK_SIZE     = 500
SAVE_FILE      = os.environ.get("CSI_SIG_OUTPUT", "waveforms_sig_rfsoc.npy")
SAVE_LABELS    = os.environ.get("CSI_SIG_LABEL_OUTPUT", "labels_sig_rfsoc.npy")
SAVE_GROUPS    = os.environ.get("CSI_SIG_GROUP_OUTPUT", "groups_sig_rfsoc.npy")
N_VALIDATE     = 10
MAX_TRIES      = 1000
SEED           = 42

rng = np.random.default_rng(SEED)

if RFSOC_ACTIVE_CHANNEL not in CHANNEL_NAMES:
    raise ValueError(f"RFSOC_ACTIVE_CHANNEL must be one of {CHANNEL_NAMES}")
if RFSOC_POLARITY not in (-1, 1):
    raise ValueError("RFSOC_POLARITY must be +1 or -1")
if not np.isfinite(RFSOC_ADC_SCALE) or RFSOC_ADC_SCALE <= 0:
    raise ValueError("RFSOC_ADC_SCALE must be finite and positive")
if not np.isfinite(RFSOC_ADC_OFFSET):
    raise ValueError("RFSOC_ADC_OFFSET must be finite")

# ── Load libraries ─────────────────────────────────────────────────────────────
print("Loading libraries …")
_baseline_lib  = np.load(BASELINE_LIBRARY_FILE, mmap_mode="r")
_pulse_lib_raw = np.load(PULSE_LIBRARY_FILE)
n_baseline     = len(_baseline_lib)
n_pulse        = len(_pulse_lib_raw)
_pulse_mins     = np.abs(_pulse_lib_raw[:, PRE_SAMPLES])
pulse_templates = (_pulse_lib_raw / _pulse_mins[:, None]).astype(np.float32)
_bl_len         = _baseline_lib.shape[1]
print(f"  Baseline library : {n_baseline} samples × {_bl_len} pts")
print(f"  Pulse library    : {n_pulse} templates × {PULSE_LEN} pts\n")

# ═══════════════════════════════════════════════════════════════════════════════
# Samplers
# ═══════════════════════════════════════════════════════════════════════════════

class HistSampler:
    def __init__(self, hist):
        self.edges = np.array(hist.axes[0].edges(), dtype=np.float64)
        counts     = np.clip(np.array(hist.values(), dtype=np.float64).ravel(), 0, None)
        if counts.sum() == 0:
            raise ValueError("Histogram has no entries")
        self.cdf = np.cumsum(counts) / counts.sum()

    def sample(self, n=1):
        u    = rng.uniform(0.0, 1.0, n)
        bins = np.clip(np.searchsorted(self.cdf, u), 0, len(self.edges) - 2)
        return rng.uniform(self.edges[bins], self.edges[bins + 1])


class Hist3DSampler:
    def __init__(self, hist):
        self.xedges = np.array(hist.axes[0].edges(), dtype=np.float64)
        self.yedges = np.array(hist.axes[1].edges(), dtype=np.float64)
        self.zedges = np.array(hist.axes[2].edges(), dtype=np.float64)
        vals        = np.clip(np.array(hist.values(), dtype=np.float64), 0, None)
        if vals.sum() == 0:
            raise ValueError("TH3 histogram has no entries")
        self.flat_probs = (vals / vals.sum()).ravel()
        self.shape      = vals.shape

    def sample(self, n=1):
        flat_idx   = rng.choice(len(self.flat_probs), size=n, p=self.flat_probs)
        xi, yi, zi = np.unravel_index(flat_idx, self.shape)
        return (rng.uniform(self.xedges[xi], self.xedges[xi + 1]),
                rng.uniform(self.yedges[yi], self.yedges[yi + 1]),
                rng.uniform(self.zedges[zi], self.zedges[zi + 1]))


class TF1Sampler:
    def __init__(self, tf1_obj):
        print(f"  TF1 members: {list(tf1_obj.members.keys())}")
        saved = tf1_obj.member("fSave")
        if saved is not None and len(saved) > 2:
            yvals  = np.array(saved[:-2], dtype=np.float64)
            x_lo   = float(saved[-2])
            x_hi   = float(saved[-1])
            self.x = np.linspace(x_lo, x_hi, len(yvals))
            y      = np.clip(yvals, 0, None)
            print(f"  fSave: {len(yvals)} points, x=[{x_lo:.2f}, {x_hi:.2f}]")
        else:
            print("  fSave not found — falling back …")
            x_lo   = float(tf1_obj.member("fXmin"))
            x_hi   = float(tf1_obj.member("fXmax"))
            self.x = np.linspace(x_lo, x_hi, 10_000)
            try:
                params = list(tf1_obj.member("fParams").member("fParameters"))
                print(f"  TF1 params: {params}")
            except Exception:
                params = []
            if len(params) >= 4:
                A1, tau1, A2, tau2 = (float(p) for p in params[:4])
                y = A1 * np.exp(-self.x / tau1) + A2 * np.exp(-self.x / tau2)
            elif len(params) >= 2:
                y = float(params[0]) * np.exp(-self.x / float(params[1]))
            else:
                print("  WARNING: using tau=1000 fallback")
                y = np.exp(-self.x / 1000.0)
            y = np.clip(y, 0, None)
        cdf = np.cumsum(y)
        if cdf[-1] == 0:
            raise ValueError("TF1 integrates to zero")
        self.cdf = cdf / cdf[-1]

    def sample(self, n=1):
        return np.interp(rng.uniform(0.0, 1.0, n), self.cdf, self.x)


# ═══════════════════════════════════════════════════════════════════════════════
# Load distributions
# ═══════════════════════════════════════════════════════════════════════════════

print("=" * 60)
print("Loading signal distributions …")
print("=" * 60)

with uproot.open(f"{DIST_DIR}/QvsPSDvsWidth.root") as f:
    sampler_3d = Hist3DSampler(f["QvsPSDvsWidth_10"])
    print("  Loaded TH3D: QvsPSDvsWidth_10")

with uproot.open(f"{DIST_DIR}/CsIScPro.root") as f:
    sampler_t = TF1Sampler(f["ScPro"])
    print("  Loaded TF1: ScPro")

with uproot.open(f"{DIST_DIR}/Dis_E_T.root") as f:
    sampler_E  = [None,
                  HistSampler(f["E_v_mu"]),
                  HistSampler(f["E_v_anti_mu"]),
                  HistSampler(f["E_v_e"])]
    sampler_vT = [None,
                  HistSampler(f["T_v_mu_H"]),
                  HistSampler(f["T_v_anti_mu_H"]),
                  HistSampler(f["T_v_e_H"])]
    print("  Loaded E and T distributions for 3 neutrino types")
print()

# ═══════════════════════════════════════════════════════════════════════════════
# Load background
# ═══════════════════════════════════════════════════════════════════════════════

print("=" * 60)
print("Loading background file …")
print("=" * 60)

with uproot.open(ROOT_FILE) as f:
    tree           = f["MCBkg"]
    n_peaks_bkg    = tree["N_Peaks"].array(library="np")
    peak_q_bkg     = tree["PeakQ"].array(library="ak")
    peak_start_bkg = tree["PeakStart"].array(library="ak")
    peak_width_bkg = tree["PeakWidth"].array(library="ak")

n_events = len(n_peaks_bkg)
print(f"  {n_events:,} events loaded.\n")

# ═══════════════════════════════════════════════════════════════════════════════
# Helpers
# ═══════════════════════════════════════════════════════════════════════════════

def total_q_in_window(qs, ts):
    """Sum charges only for peaks with start position < WAVEFORM_LEN."""
    return sum(q for q, t in zip(qs, ts) if t < WAVEFORM_LEN)


def sample_sig_start(sig_type):
    """Sample the neutrino timing histogram and add the configured offset."""
    return int(
        round(float(sampler_vT[sig_type].sample(1)[0]) + SIGNAL_TIME_OFFSET_NS)
    )


def generate_signal_peaks(sig_type, sig_start):
    """
    Generate one set of signal peaks.
    Returns (qs, ts_abs, ws, peak_integral).
    """
    peak_integral = float(sampler_E[sig_type].sample(1)[0])
    qs, ts, ws    = [], [], []
    total_q       = 0.0

    while total_q < peak_integral:
        pe, _, w_d = sampler_3d.sample(1)
        w  = int(round(float(w_d[0])))
        t  = int(round(float(sampler_t.sample(1)[0]) / 2.0))
        qs.append(float(pe[0]))
        ts.append(t)
        ws.append(w)
        total_q += qs[-1]

    qs[-1] -= total_q - peak_integral

    order = np.argsort(ts)
    qs = [qs[i] for i in order]
    ts = [ts[i] for i in order]
    ws = [ws[i] for i in order]

    # Merge overlapping sig-sig peaks
    l = 0
    while l < len(ts) - 1:
        if ts[l + 1] - ts[l] <= ws[l]:
            qs[l] += qs[l + 1]
            ws[l]  = ts[l + 1] + ws[l + 1] - ts[l]
            qs.pop(l + 1); ts.pop(l + 1); ws.pop(l + 1)
        else:
            l += 1

    cutoff = MAX_T - sig_start
    keep   = [i for i, t in enumerate(ts) if t <= cutoff]
    qs = [qs[i] for i in keep]
    ts = [ts[i] for i in keep]
    ws = [ws[i] for i in keep]

    return qs, [t + sig_start for t in ts], ws, peak_integral


def generate_signal_with_min_hits(sig_type):
    """
    Sample the type-specific neutrino timing histogram plus the configured
    offset and retry until at least MIN_SIG_HITS peaks fall within
    [0, WAVEFORM_LEN). The start time is resampled on each retry.
    Returns None if MAX_TRIES exceeded.
    """
    for _ in range(MAX_TRIES):
        sig_start = sample_sig_start(sig_type)
        sig_qs, sig_ts, sig_ws, peak_integral = generate_signal_peaks(
            sig_type, sig_start)
        in_window = sum(1 for t in sig_ts if t < WAVEFORM_LEN)
        if in_window >= MIN_SIG_HITS:
            return sig_qs, sig_ts, sig_ws, peak_integral, in_window, sig_start
    return None


def merge_bkg_sig(bkg_qs, bkg_ts, bkg_ws, sig_qs, sig_ts, sig_ws):
    bkg_qs, bkg_ts, bkg_ws = list(bkg_qs), list(bkg_ts), list(bkg_ws)
    sig_qs, sig_ts, sig_ws = list(sig_qs), list(sig_ts), list(sig_ws)

    j = 0
    while j < len(bkg_ts):
        merged = False
        for k in range(len(sig_ts)):
            if bkg_ts[j] >= sig_ts[k] and bkg_ts[j] - sig_ts[k] <= sig_ws[k]:
                sig_qs[k] += bkg_qs[j]
                sig_ws[k]  = bkg_ts[j] + bkg_ws[j] - sig_ts[k]
                bkg_qs.pop(j); bkg_ts.pop(j); bkg_ws.pop(j)
                merged = True; break
            elif bkg_ts[j] < sig_ts[k] and sig_ts[k] - bkg_ts[j] <= bkg_ws[j]:
                sig_qs[k] += bkg_qs[j]
                sig_ws[k]  = sig_ts[k] + sig_ws[k] - bkg_ts[j]
                sig_ts[k]  = bkg_ts[j]
                bkg_qs.pop(j); bkg_ts.pop(j); bkg_ws.pop(j)
                merged = True; break
        if not merged:
            j += 1

    all_qs = bkg_qs + sig_qs
    all_ts = bkg_ts + sig_ts
    all_ws = bkg_ws + sig_ws
    order  = np.argsort(all_ts)
    return ([all_qs[i] for i in order],
            [all_ts[i] for i in order],
            [all_ws[i] for i in order])


def build_waveform_vec(qs, ts):
    q = np.asarray(qs, dtype=np.float32)
    s = np.asarray(ts, dtype=np.float32)
    mask = s < WAVEFORM_LEN
    q, s = q[mask], s[mask]

    # ── Baseline from library ──────────────────────────────────────────────────
    bl_idx = int(rng.integers(0, n_baseline))
    bl = _baseline_lib[bl_idx]
    if _bl_len >= WAVEFORM_LEN:
        wf = bl[:WAVEFORM_LEN].astype(np.float32)
    else:
        reps = -(-WAVEFORM_LEN // _bl_len)
        wf = np.tile(bl, reps)[:WAVEFORM_LEN].astype(np.float32)

    # ── Pulses from library ────────────────────────────────────────────────────
    for qi, si in zip(q, s):
        tpl_idx  = int(rng.integers(0, n_pulse))
        template = pulse_templates[tpl_idx]
        amp      = float(qi) * PULSE_SCALE

        peak = int(round(float(si)))
        t0, t1 = peak - PRE_SAMPLES, peak + POST_SAMPLES + 1
        w0, w1 = max(0, t0), min(WAVEFORM_LEN, t1)
        wf[w0:w1] += amp * template[w0 - t0 : w0 - t0 + (w1 - w0)]

    return np.round(wf).astype(np.int16)


def make_rfsoc_features(wf, trigger_phase_samples):
    """Resample and quantize one active channel exactly as the FPGA consumes it."""
    return single_channel_waveform_to_bdt_features(
        wf,
        adc_scale=RFSOC_ADC_SCALE,
        adc_offset=RFSOC_ADC_OFFSET,
        polarity=RFSOC_POLARITY,
        trigger_phase_samples=trigger_phase_samples,
    )


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 1 — Diagnostic
# ═══════════════════════════════════════════════════════════════════════════════

print("=" * 60)
print("SIGNAL RATE DIAGNOSTIC")
print("=" * 60)
print(f"  SIG_RATE         : {SIG_RATE:.2e}")
print(f"  Total events     : {n_events:,}")
print(f"  Expected signals : {n_events * SIG_RATE:.2f}")
print(f"  Signal start     : T_v_*_H + {SIGNAL_TIME_OFFSET_NS:g} ns")
print(f"  WAVEFORM_LEN     : {WAVEFORM_LEN}")
print(f"  MIN_TOTAL_Q      : {MIN_TOTAL_Q}")
print(f"  MIN_SIG_HITS     : {MIN_SIG_HITS}")
print(f"  RFSoC preprocessing: one active channel → {DS_LEN} BDT inputs")
print(f"  RFSoC ADC scale  : {RFSOC_ADC_SCALE}")
print(f"  RFSoC ADC offset : {RFSOC_ADC_OFFSET}")
print(f"  RFSoC polarity   : {RFSOC_POLARITY:+d}\n")
print(f"  RFSoC channel    : {RFSOC_ACTIVE_CHANNEL}\n")
print(f"  Trigger phases   : {RFSOC_TRIGGER_PHASES} ADC samples\n")

# ── Signal hit count distribution ─────────────────────────────────────────────
N_DIAG = 500
print(f"  Sampling {N_DIAG} signal events for hit-count distribution …")
n_hits_total  = []   # total peaks generated (before window cut)
n_hits_window = []   # peaks landing inside [0, WAVEFORM_LEN)
energies      = []

for _ in range(N_DIAG):
    sig_type = int(rng.integers(1, 4))
    result   = generate_signal_with_min_hits(sig_type)
    if result is None:
        continue
    sig_qs, sig_ts, sig_ws, peak_integral, in_window, _ = result
    n_hits_total.append(len(sig_qs))
    n_hits_window.append(in_window)
    energies.append(peak_integral)

n_hits_total  = np.array(n_hits_total)
n_hits_window = np.array(n_hits_window)
energies      = np.array(energies)

print(f"  Peaks in window  : mean={n_hits_window.mean():.1f}  "
      f"median={np.median(n_hits_window):.0f}  "
      f"min={n_hits_window.min()}  max={n_hits_window.max()}")
print(f"  Total peaks gen  : mean={n_hits_total.mean():.1f}  "
      f"median={np.median(n_hits_total):.0f}")
print(f"  Peak integral    : mean={energies.mean():.2f} PE  "
      f"median={np.median(energies):.2f} PE\n")

fig, axes = plt.subplots(1, 3, figsize=(14, 4))
fig.suptitle("Signal Hit Count Distribution (diagnostic sample)",
             fontsize=12, fontweight="bold")

ax = axes[0]
bins = np.arange(n_hits_window.min(), n_hits_window.max() + 2) - 0.5
ax.hist(n_hits_window, bins=bins, color="tomato", edgecolor="white")
ax.axvline(n_hits_window.mean(), color="black", ls="--", lw=1.5,
           label=f"mean={n_hits_window.mean():.1f}")
ax.axvline(MIN_SIG_HITS - 0.5, color="gray", ls=":", lw=1.5,
           label=f"MIN_SIG_HITS={MIN_SIG_HITS}")
ax.set_xlabel("Signal peaks in waveform window")
ax.set_ylabel("Count")
ax.set_title("In-window peaks (after merge)")
ax.legend(fontsize=8)
ax.grid(True, ls=":", alpha=0.4)

ax = axes[1]
bins2 = np.arange(n_hits_total.min(), n_hits_total.max() + 2) - 0.5
ax.hist(n_hits_total, bins=bins2, color="steelblue", edgecolor="white")
ax.axvline(n_hits_total.mean(), color="black", ls="--", lw=1.5,
           label=f"mean={n_hits_total.mean():.1f}")
ax.set_xlabel("Total peaks generated (all time)")
ax.set_ylabel("Count")
ax.set_title("Total peaks (before window cut + merge)")
ax.legend(fontsize=8)
ax.grid(True, ls=":", alpha=0.4)

ax = axes[2]
ax.scatter(energies, n_hits_window, s=6, alpha=0.4, color="tomato")
ax.set_xlabel("Peak integral (PE)")
ax.set_ylabel("In-window peaks")
ax.set_title("Energy vs hit count")
ax.grid(True, ls=":", alpha=0.4)

plt.tight_layout()
plt.savefig("signal_hit_distribution.png", dpi=150, bbox_inches="tight")
plt.close()
print(f"  Saved → signal_hit_distribution.png\n")

# ═══════════════════════════════════════════════════════════════════════════════
# STEP 2 — Forced-signal validation
# ═══════════════════════════════════════════════════════════════════════════════

print("=" * 60)
print(f"Validation: forcing signal into {N_VALIDATE} events …")
print("=" * 60)

val_raw         = []
val_ds          = []
val_bkg_ts_plot = []
val_sig_ts_plot = []
val_sig_qs_plot = []
val_meta        = []
val_passed      = []

gi        = 0
validated = 0
while validated < N_VALIDATE and gi < n_events:
    bkg_qs = np.asarray(peak_q_bkg[gi],     dtype=np.float32)
    bkg_ts = np.asarray(peak_start_bkg[gi], dtype=np.int32)
    bkg_ws = np.asarray(peak_width_bkg[gi], dtype=np.int32)
    bkg_q_win = total_q_in_window(bkg_qs.tolist(), bkg_ts.tolist())

    sig_type = int(rng.integers(1, 4))
    result   = generate_signal_with_min_hits(sig_type)

    if result is None:
        print(f"  WARNING: event {gi} skipped — "
              f"could not get >= {MIN_SIG_HITS} in-window hits "
              f"after {MAX_TRIES} attempts")
        gi += 1
        continue

    sig_qs, sig_ts, sig_ws, peak_integral, in_window, sig_start = result

    final_qs, final_ts, _ = merge_bkg_sig(
        bkg_qs.tolist(), bkg_ts.tolist(), bkg_ws.tolist(),
        sig_qs, sig_ts, sig_ws)

    total_q_win = total_q_in_window(final_qs, final_ts)
    passed      = total_q_win >= MIN_TOTAL_Q

    wf    = build_waveform_vec(final_qs, final_ts)
    wf_ds = make_rfsoc_features(wf, RFSOC_TRIGGER_PHASES[0])

    val_raw.append(wf)
    val_ds.append(wf_ds)
    val_bkg_ts_plot.append(bkg_ts[bkg_ts < WAVEFORM_LEN])
    val_sig_ts_plot.append([t for t in sig_ts if t < WAVEFORM_LEN])
    val_sig_qs_plot.append(sig_qs[:in_window])
    val_meta.append((sig_type, sig_start, peak_integral,
                     len(sig_qs), in_window, bkg_q_win, total_q_win))
    val_passed.append(passed)

    gi        += 1
    validated += 1

# Print summary table
print(f"\n{'Evt':>3}  {'Type':>4}  {'SigStart':>9}  {'SigIntegral':>11}  "
      f"{'N_Sig':>5}  {'InWin':>5}  "
      f"{'BkgQ_win':>8}  {'TotalQ_win':>10}  {'Pass':>5}")
print("  " + "-" * 80)
for i, (stype, sstart, pinteg, npeak, inwin, bkgq, totq) in enumerate(val_meta):
    flag = "YES" if val_passed[i] else "NO"
    print(f"  {i:>3}  {stype:>4}  {sstart:>9}  {pinteg:>11.2f}  "
          f"{npeak:>5}  {inwin:>5}  {bkgq:>8.2f}  {totq:>10.2f}  {flag:>5}")
print(f"\n  {sum(val_passed)} / {validated} events pass "
      f"total Q (in window) >= {MIN_TOTAL_Q}")
print(f"  All validated events have >= {MIN_SIG_HITS} signal hits in window ✓")

# ── Before/after downsample plot ───────────────────────────────────────────────
x_raw  = np.arange(WAVEFORM_LEN)
x_ds   = (np.arange(DS_LEN) + 0.5) * WAVEFORM_LEN / DS_LEN
n_plot = len(val_raw)

fig, axes = plt.subplots(n_plot, 2,
                         figsize=(20, 3.2 * n_plot),
                         gridspec_kw={"width_ratios": [2, 1]})
fig.suptitle(
    f"Signal waveforms — Left: raw ({WAVEFORM_LEN} samples)  |  "
    f"Right: RFSoC BDT input ({DS_LEN} features)\n"
    f"Gray dashed = bkg peaks   Red solid = signal peaks  "
    f"(min {MIN_SIG_HITS} sig hits,  "
    f"start = T_v_*_H + {SIGNAL_TIME_OFFSET_NS:g} ns)",
    fontsize=12, fontweight="bold", y=1.01
)
if n_plot == 1:
    axes = axes[np.newaxis, :]

for idx in range(n_plot):
    stype, sstart, pinteg, npeak, inwin, bkgq, totq = val_meta[idx]
    passed  = val_passed[idx]
    cut_str = "✓ PASS" if passed else "✗ FAIL"
    color   = "green" if passed else "red"

    # Left: raw
    ax_l = axes[idx, 0]
    ax_l.plot(x_raw, val_raw[idx], color="steelblue", linewidth=0.5)
    for s in val_bkg_ts_plot[idx]:
        ax_l.axvline(s, color="gray",  linewidth=0.6, linestyle="--", alpha=0.4)
    for s in val_sig_ts_plot[idx]:
        ax_l.axvline(s, color="tomato", linewidth=1.2, linestyle="-", alpha=0.85)
    ax_l.set_ylabel("ADC counts", fontsize=9)
    ax_l.set_xlim(0, WAVEFORM_LEN)
    ax_l.set_title(
        f"Event {idx} — Type {stype}  SigStart={sstart}  "
        f"SigIntegral={pinteg:.2f}  InWin={inwin}  "
        f"TotalQ_win={totq:.2f}  [{cut_str}]  [raw]",
        fontsize=9, color=color)
    ax_l.grid(True, linestyle=":", alpha=0.4)

    # Right: downsampled
    ax_r = axes[idx, 1]
    ax_r.plot(x_ds, val_ds[idx], color="darkorange",
              linewidth=0.8, marker=".", markersize=3)
    for s in val_bkg_ts_plot[idx]:
        ax_r.axvline(s, color="gray",  linewidth=0.6, linestyle="--", alpha=0.4)
    for s in val_sig_ts_plot[idx]:
        ax_r.axvline(s, color="tomato", linewidth=1.2, linestyle="-", alpha=0.85)
    ax_r.set_xlim(0, WAVEFORM_LEN)
    ax_r.set_title(
        f"Event {idx} — SigStart={sstart}  "
        f"[1 GS/s → 614.4 MS/s → {DS_LEN} FPGA features]",
        fontsize=9, color=color)
    ax_r.grid(True, linestyle=":", alpha=0.4)

for col in range(2):
    axes[-1, col].set_xlabel("Sample index (original units)", fontsize=9)

plt.tight_layout()
plt.savefig("signal_validation_rfsoc.png", dpi=150, bbox_inches="tight")
plt.show()
print("Saved → signal_validation_rfsoc.png\n")

# ═══════════════════════════════════════════════════════════════════════════════
# STEP 3 — Full generation
# ═══════════════════════════════════════════════════════════════════════════════

print("=" * 60)
print(f"Full generation at rate {SIG_RATE:.2e} …")
print("=" * 60)

n_trigger_phases = len(RFSOC_TRIGGER_PHASES)
mmap_wf  = np.lib.format.open_memmap(
    "_tmp_waveforms_rfsoc.npy", mode="w+", dtype=np.int16,
    shape=(n_events * n_trigger_phases, DS_LEN)
)
mmap_lbl = np.lib.format.open_memmap(
    "_tmp_labels_rfsoc.npy", mode="w+", dtype=np.int8,
    shape=(n_events * n_trigger_phases,)
)
mmap_groups = np.lib.format.open_memmap(
    "_tmp_sig_groups_rfsoc.npy", mode="w+", dtype=np.int64,
    shape=(n_events * n_trigger_phases,)
)
print(f"  Temp memmap: {n_events * n_trigger_phases} × {DS_LEN} × int16  "
      f"({n_events * n_trigger_phases * DS_LEN * 2 / 1e6:.1f} MB)\n")

n_kept       = 0
n_base_kept  = 0
n_sig_events = 0
n_discarded  = 0
n_retry_fail = 0

for chunk_s in range(0, n_events, CHUNK_SIZE):
    chunk_e = min(chunk_s + CHUNK_SIZE, n_events)

    for gi in range(chunk_s, chunk_e):
        bkg_qs = np.asarray(peak_q_bkg[gi],     dtype=np.float32)
        bkg_ts = np.asarray(peak_start_bkg[gi], dtype=np.int32)
        bkg_ws = np.asarray(peak_width_bkg[gi], dtype=np.int32)

        has_sig = rng.uniform() < SIG_RATE
        if has_sig:
            n_sig_events += 1
            sig_type = int(rng.integers(1, 4))
            result   = generate_signal_with_min_hits(sig_type)

            if result is None:
                n_retry_fail += 1
                n_discarded  += 1
                continue

            sig_qs, sig_ts, sig_ws, _, _, _ = result
            final_qs, final_ts, _ = merge_bkg_sig(
                bkg_qs.tolist(), bkg_ts.tolist(), bkg_ws.tolist(),
                sig_qs, sig_ts, sig_ws)
        else:
            final_qs = bkg_qs.tolist()
            final_ts = bkg_ts.tolist()

        if total_q_in_window(final_qs, final_ts) < MIN_TOTAL_Q:
            n_discarded += 1
            continue

        wf = build_waveform_vec(final_qs, final_ts)
        for trigger_phase in RFSOC_TRIGGER_PHASES:
            mmap_wf[n_kept] = make_rfsoc_features(wf, trigger_phase)
            mmap_lbl[n_kept] = 1 if has_sig else 0
            mmap_groups[n_kept] = gi
            n_kept += 1
        n_base_kept += 1

    print(f"  {chunk_e:>7,} / {n_events:,}   "
          f"kept: {n_kept:,}   "
          f"discarded: {n_discarded:,}   "
          f"signals: {n_sig_events:,}   "
          f"retry_fail: {n_retry_fail:,}")

del mmap_wf, mmap_lbl, mmap_groups

print(f"\nTrimming to {n_kept:,} kept events …")
np.save(SAVE_FILE,   np.load("_tmp_waveforms_rfsoc.npy", mmap_mode="r")[:n_kept])
np.save(SAVE_LABELS, np.load("_tmp_labels_rfsoc.npy",    mmap_mode="r")[:n_kept])
np.save(SAVE_GROUPS, np.load("_tmp_sig_groups_rfsoc.npy", mmap_mode="r")[:n_kept])
os.remove("_tmp_waveforms_rfsoc.npy")
os.remove("_tmp_labels_rfsoc.npy")
os.remove("_tmp_sig_groups_rfsoc.npy")

print(f"Saved → {SAVE_FILE}    shape=({n_kept}, {DS_LEN})")
print(f"Saved → {SAVE_LABELS}  shape=({n_kept},)")
print(f"Saved → {SAVE_GROUPS}  shape=({n_kept},)")
metadata_file = write_preprocessing_metadata(
    SAVE_FILE,
    adc_scale=RFSOC_ADC_SCALE,
    adc_offset=RFSOC_ADC_OFFSET,
    polarity=RFSOC_POLARITY,
    active_channel=RFSOC_ACTIVE_CHANNEL,
    trigger_phase_samples=RFSOC_TRIGGER_PHASES,
    extra_metadata={
        "generator": "waveforms_sig.py",
        "background_root_file": ROOT_FILE,
        "signal_distribution_directory": DIST_DIR,
        "baseline_library": BASELINE_LIBRARY_FILE,
        "pulse_library": PULSE_LIBRARY_FILE,
        "dt5751_peak_counts_per_pe": PULSE_SCALE,
        "signal_rate": SIG_RATE,
        "signal_time_distribution": "type-specific T_v_*_H histogram",
        "signal_time_offset_ns": SIGNAL_TIME_OFFSET_NS,
        "minimum_total_charge_pe": MIN_TOTAL_Q,
        "minimum_signal_hits": MIN_SIG_HITS,
        "random_seed": SEED,
    },
)
print(f"Saved → {metadata_file}")
print(f"\nFinal summary:")
print(f"  Raw events              : {n_events:,}")
print(f"  Discarded (Q cut)       : {n_discarded - n_retry_fail:,}")
print(f"  Discarded (retry fail)  : {n_retry_fail:,}")
print(f"  Kept base events        : {n_base_kept:,}")
print(f"  Trigger phases [sample] : {RFSOC_TRIGGER_PHASES}")
print(f"  Saved augmented rows    : {n_kept:,}")
print(f"  Signal events           : {n_sig_events:,}  "
      f"({100 * n_sig_events / n_events:.3f}%)")
print(f"  Waveform length (raw)   : {WAVEFORM_LEN}")
print(f"  Waveform length (saved) : {DS_LEN} RFSoC BDT features")
