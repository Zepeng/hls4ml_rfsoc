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
_DEFAULT_ROOT_FILES = [
    "MCBkg5000_10stats_0.root",
    "MCBkg24000_10stats_0.root",
    "MCBkg24000_10stats_1000.root",
    "MCBkg35000_10stats_1.root",
]
ROOT_FILES = os.environ.get("CSI_BKG_ROOT_FILES", os.pathsep.join(_DEFAULT_ROOT_FILES)).split(os.pathsep)
BASELINE_LIBRARY_FILE = os.environ.get("CSI_BASELINE_LIBRARY", "baseline_library.npy")
PULSE_LIBRARY_FILE    = os.environ.get("CSI_PULSE_LIBRARY", "pulse_library.npy")
PRE_SAMPLES           = 10   # must match build_pulse_library.py
POST_SAMPLES          = 45   # must match build_pulse_library.py
PULSE_LEN             = PRE_SAMPLES + 1 + POST_SAMPLES
WAVEFORM_LEN          = 10_000
WINDOW_STARTS         = [0, 5_000, 10_000, 15_000, 20_000, 25_000]  # ns, step 5000
PULSE_SCALE           = float(os.environ.get("CSI_PULSE_SCALE", "6"))
MIN_TOTAL_Q           = 5.0
DS_LEN                = SOURCE_BINS
# DT5751-count -> RFSoC-count calibration. The default assumes a 1 Vpp DT5751
# range and the nominal RFSoC4x2 input mapping. Override after bench calibration.
RFSOC_ADC_SCALE        = float(os.environ.get("RFSOC_ADC_SCALE", str(NOMINAL_RFSOC_ADC_SCALE)))
RFSOC_ADC_OFFSET       = float(os.environ.get("RFSOC_ADC_OFFSET", "0.0"))
RFSOC_POLARITY         = int(os.environ.get("RFSOC_POLARITY", "1"))
RFSOC_ACTIVE_CHANNEL   = os.environ.get("RFSOC_ACTIVE_CHANNEL", "ADC_D")
RFSOC_TRIGGER_PHASES   = parse_trigger_phase_samples(
    os.environ.get("RFSOC_TRIGGER_PHASE_SAMPLES", "all")
)
CHUNK_SIZE     = 500
SAVE_FILE      = os.environ.get("CSI_BKG_OUTPUT", "waveforms_bkg_rfsoc.npy")
SAVE_GROUPS    = os.environ.get("CSI_BKG_GROUP_OUTPUT", "groups_bkg_rfsoc.npy")
PLOT_EVENTS    = 5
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
# Normalize each pulse template so its minimum = -1, then scale by q * PULSE_SCALE
_pulse_mins      = np.abs(_pulse_lib_raw[:, PRE_SAMPLES])          # positive amplitudes
pulse_templates  = (_pulse_lib_raw / _pulse_mins[:, None]).astype(np.float32)
_bl_len          = _baseline_lib.shape[1]
print(f"  Baseline library : {n_baseline} samples × {_bl_len} pts")
print(f"  Pulse library    : {n_pulse} templates × {PULSE_LEN} pts\n")

# ── Load branches from all ROOT files ─────────────────────────────────────────
print("Opening files …")
_n_peaks_list    = []
_peak_q_list     = []
_peak_start_list = []

for rf in ROOT_FILES:
    with uproot.open(rf) as f:
        tree = f["MCBkg"]
        _n_peaks_list.append(   tree["N_Peaks"].array(library="np"))
        _peak_q_list.append(    tree["PeakQ"].array(library="ak"))
        _peak_start_list.append(tree["PeakStart"].array(library="ak"))
    print(f"  {rf}: {len(_n_peaks_list[-1]):,} events")

n_peaks_bkg    = np.concatenate(_n_peaks_list)
peak_q_bkg     = ak.concatenate(_peak_q_list)
peak_start_bkg = ak.concatenate(_peak_start_list)

n_events = len(n_peaks_bkg)
print(f"  Total: {n_events:,} events loaded.\n")

# ── Helpers ────────────────────────────────────────────────────────────────────
def total_q_in_window(qs, ts):
    """Sum charges only for peaks with start position < WAVEFORM_LEN."""
    return sum(q for q, t in zip(qs, ts) if t < WAVEFORM_LEN)


def build_waveform_vec(qs, ts):
    """
    Build integer waveform of length WAVEFORM_LEN using data-driven libraries.
    Baseline drawn from baseline_library; each PE hit uses a random pulse template.
    """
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


# ── Generate and save ──────────────────────────────────────────────────────────
print("Generating waveforms …")

n_windows = len(WINDOW_STARTS)
n_trigger_phases = len(RFSOC_TRIGGER_PHASES)
mmap_wf = np.lib.format.open_memmap(
    "_tmp_bkg_rfsoc.npy", mode="w+", dtype=np.int16,
    shape=(n_events * n_windows * n_trigger_phases, DS_LEN)
)
mmap_groups = np.lib.format.open_memmap(
    "_tmp_bkg_groups_rfsoc.npy", mode="w+", dtype=np.int64,
    shape=(n_events * n_windows * n_trigger_phases,)
)

# Keep raw waveforms only for the first PLOT_EVENTS passing events
plot_raw  = []
plot_ds   = []
plot_meta = []   # (n_peaks, q_win, valid_ts_shifted, win_start)

n_kept      = 0
n_base_kept = 0
n_discarded = 0

for chunk_s in range(0, n_events, CHUNK_SIZE):
    chunk_e = min(chunk_s + CHUNK_SIZE, n_events)

    for gi in range(chunk_s, chunk_e):
        qs_all = np.asarray(peak_q_bkg[gi],     dtype=np.float32)
        ts_all = np.asarray(peak_start_bkg[gi], dtype=np.int32)

        for win_start in WINDOW_STARTS:
            win_end = win_start + WAVEFORM_LEN
            mask    = (ts_all >= win_start) & (ts_all < win_end)
            qs_w    = qs_all[mask]
            ts_w    = ts_all[mask] - win_start   # shift to window-relative coords

            q_win = total_q_in_window(qs_w.tolist(), ts_w.tolist())
            if q_win < MIN_TOTAL_Q:
                n_discarded += 1
                continue

            wf = build_waveform_vec(qs_w.tolist(), ts_w.tolist())
            plot_wf_ds = None
            for trigger_phase in RFSOC_TRIGGER_PHASES:
                wf_ds = make_rfsoc_features(wf, trigger_phase)
                mmap_wf[n_kept] = wf_ds
                mmap_groups[n_kept] = gi
                n_kept += 1
                if plot_wf_ds is None:
                    plot_wf_ds = wf_ds.copy()
            n_base_kept += 1

            if len(plot_raw) < PLOT_EVENTS:
                plot_raw.append(wf.copy())
                plot_ds.append(plot_wf_ds)
                plot_meta.append((int(n_peaks_bkg[gi]), q_win, ts_w, win_start))

    print(f"  {chunk_e:>7,} / {n_events:,}   "
          f"kept: {n_kept:,}   discarded: {n_discarded:,}")

del mmap_wf, mmap_groups

# Trim and save
print(f"\nTrimming to {n_kept:,} kept events …")
tmp = np.load("_tmp_bkg_rfsoc.npy", mmap_mode="r")
np.save(SAVE_FILE, tmp[:n_kept])
del tmp
tmp_groups = np.load("_tmp_bkg_groups_rfsoc.npy", mmap_mode="r")
np.save(SAVE_GROUPS, tmp_groups[:n_kept])
del tmp_groups

os.remove("_tmp_bkg_rfsoc.npy")
os.remove("_tmp_bkg_groups_rfsoc.npy")

print(f"Saved → {SAVE_FILE}  shape=({n_kept}, {DS_LEN})")
print(f"Saved → {SAVE_GROUPS}  shape=({n_kept},)")
metadata_file = write_preprocessing_metadata(
    SAVE_FILE,
    adc_scale=RFSOC_ADC_SCALE,
    adc_offset=RFSOC_ADC_OFFSET,
    polarity=RFSOC_POLARITY,
    active_channel=RFSOC_ACTIVE_CHANNEL,
    trigger_phase_samples=RFSOC_TRIGGER_PHASES,
    extra_metadata={
        "generator": "waveforms_bkg.py",
        "background_root_files": ROOT_FILES,
        "baseline_library": BASELINE_LIBRARY_FILE,
        "pulse_library": PULSE_LIBRARY_FILE,
        "dt5751_peak_counts_per_pe": PULSE_SCALE,
        "window_starts_ns": WINDOW_STARTS,
        "minimum_total_charge_pe": MIN_TOTAL_Q,
        "random_seed": SEED,
    },
)
print(f"Saved → {metadata_file}")
print(f"\nSummary:")
print(f"  Raw MC events           : {n_events:,}")
print(f"  Windows per event       : {n_windows}  {WINDOW_STARTS}")
print(f"  Total windows tried     : {n_events * n_windows:,}")
print(f"  Discarded (Q_win < {MIN_TOTAL_Q}) : {n_discarded:,}")
print(f"  Kept base waveforms     : {n_base_kept:,}")
print(f"  Trigger phases [sample] : {RFSOC_TRIGGER_PHASES}")
print(f"  Saved augmented rows    : {n_kept:,}")
print(f"  Waveform length (raw)   : {WAVEFORM_LEN}")
print(f"  RFSoC ADC scale/offset  : {RFSOC_ADC_SCALE} / {RFSOC_ADC_OFFSET}")
print(f"  RFSoC polarity          : {RFSOC_POLARITY:+d}")
print(f"  RFSoC active channel    : {RFSOC_ACTIVE_CHANNEL}")
print(f"  Waveform length (BDT)   : {DS_LEN}")

# ── Plot before and after downsampling ────────────────────────────────────────
print("\nPlotting …")
n_plot = len(plot_raw)
fig, axes = plt.subplots(n_plot, 2,
                         figsize=(18, 3.0 * n_plot),
                         gridspec_kw={"width_ratios": [2, 1]})
fig.suptitle(
    f"Background waveforms — Left: raw ({WAVEFORM_LEN} samples)  |  "
    f"Right: RFSoC BDT input ({DS_LEN} features)",
    fontsize=13, fontweight="bold", y=1.01
)

if n_plot == 1:
    axes = axes[np.newaxis, :]

x_raw = np.arange(WAVEFORM_LEN)
x_ds  = (np.arange(DS_LEN) + 0.5) * WAVEFORM_LEN / DS_LEN  # time in ns

for idx in range(n_plot):
    n_pk, q_win, valid_ts, win_start = plot_meta[idx]

    # ── Left: raw waveform ────────────────────────────────────────────────────
    ax_l = axes[idx, 0]
    ax_l.plot(x_raw, plot_raw[idx], color="steelblue", linewidth=0.5)
    for s in valid_ts:
        ax_l.axvline(s, color="tomato", linewidth=0.8,
                     linestyle="--", alpha=0.6)
    ax_l.set_ylabel("ADC counts", fontsize=9)
    ax_l.set_xlim(0, WAVEFORM_LEN)
    ax_l.set_title(
        f"Event {idx}  win=[{win_start},{win_start+WAVEFORM_LEN})  "
        f"N_Peaks={n_pk}  Q_win={q_win:.2f}  [raw]",
        fontsize=9
    )
    ax_l.grid(True, linestyle=":", alpha=0.4)

    # ── Right: downsampled waveform ───────────────────────────────────────────
    ax_r = axes[idx, 1]
    ax_r.plot(x_ds, plot_ds[idx], color="darkorange",
              linewidth=0.8, marker=".", markersize=2)
    for s in valid_ts:
        ax_r.axvline(s, color="tomato", linewidth=0.8,
                     linestyle="--", alpha=0.6)
    ax_r.set_xlim(0, WAVEFORM_LEN)
    ax_r.set_title(
        f"Event {idx}  win=[{win_start},{win_start+WAVEFORM_LEN})  "
        f"[1 GS/s → 614.4 MS/s → {DS_LEN} FPGA features]",
        fontsize=9
    )
    ax_r.grid(True, linestyle=":", alpha=0.4)

for col in range(2):
    axes[-1, col].set_xlabel("Sample index (original units)", fontsize=9)

plt.tight_layout()
plt.savefig("waveforms_bkg_rfsoc.png", dpi=150, bbox_inches="tight")
plt.show()
print("Saved → waveforms_bkg_rfsoc.png")
