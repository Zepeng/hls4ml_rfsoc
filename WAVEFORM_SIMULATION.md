# CsI Waveform Simulation — Data-Driven Library

The canonical operational procedure—including RFSoC-matched dataset creation,
250-feature BDT training, model transfer, Vitis 2025.2 build, Siglent
synchronization, and bit-accurate board validation—is
[END_TO_END_RFSOC_BDT.md](END_TO_END_RFSOC_BDT.md). This document remains the
physics and implementation reference for the waveform simulation itself.

## Overview

The simulation in `waveforms_bkg.py` and `waveforms_sig.py` generates synthetic CsI detector
waveforms by combining a background PE hit list (from MC) with a simulated ADC trace. The
original simulation used a Gaussian noise baseline and a Gaussian pulse shape. Both have been
replaced by data-driven libraries built directly from DT5751 digitizer data (`DT5751.root`).

The waveform-synthesis description below remains applicable. The two generator
scripts now convert their final 1 GS/s waveform to the one-channel RFSoC4x2 BDT
representation instead of using the historical mean-of-eight downsampling.
See [RFSOC_FAKE_DATASET.md](RFSOC_FAKE_DATASET.md) for the exact conversion,
calibration parameters, current filenames, and training commands.

---

## DT5751 Data Format

The ROOT file contains a tree `WaveDump` with one entry per triggered event:

| Branch | Type | Description |
|---|---|---|
| `waveform_ch0` | `vector<unsigned short>` | Raw ADC samples |
| `triggerTime` | `double` | Absolute trigger timestamp (s) |
| `length_waveform` | `int` | Number of samples per waveform |

- **Digitizer**: CAEN DT5751, **1 GS/s** → 1 ns/sample
- **Baseline**: ~924 ADC counts (unsigned 10-bit)
- **PMT pulse polarity**: **negative-going** (dip below baseline)
- **Amplitude definition**: `baseline − min(waveform[50:])` in ADC counts

### Amplitude groups identified

| Group | Amplitude range | Physical meaning |
|---|---|---|
| Noise only | < 4 ADC | No PE hit |
| Single PE | 4.5 – 7.0 ADC | One photoelectron |

---

## Baseline Library (`build_baseline_library.py`)

### Selection

Waveforms are classified as noise-only if the maximum absolute deviation from the
baseline exceeds less than `AMP_MAX = 4.0` ADC:

```python
amplitude = np.abs(wf_f - wf_f[:BASELINE_WINDOW].mean()).max()
```

Using `max |deviation|` (not just the positive peak) ensures waveforms with large
negative noise spikes are also excluded.

### Baseline subtraction

For each selected noise waveform the **full-waveform mean** (not just the first 50
samples) is subtracted before stitching. This eliminates DC steps at stitch boundaries:

```python
wf_sub = wf_f - wf_f.mean()
```

### Stitching

Ten consecutive (randomly shuffled) noise waveforms are concatenated into one baseline
sample. With ~1000 samples per DT5751 waveform and `N_STITCH = 10`, each stitched
baseline is **10 000 samples** — matching `WAVEFORM_LEN` in the simulation exactly.

### Output

Saved as `baseline_library.npy`, shape `(N_samples, 10000)`, dtype `float32`,
zero-centered. Written directly to a memmap to avoid holding the full array in RAM.

From 60 000 input events, ~4778 stitched baselines are produced.

---

## Pulse Library (`build_pulse_library.py`)

### Selection

Single-PE waveforms are selected by their baseline-subtracted minimum amplitude:

```python
amplitude = baseline - wf_f[BASELINE_WINDOW:].min()   # positive value
# keep if: 4.5 <= amplitude < 7.0
```

The amplitude is measured after the baseline window (`[50:]`) to avoid bias from
baseline fluctuations, and uses the minimum (not the maximum) consistent with the
negative-going pulse convention.

### Pulse extraction

For each selected waveform, the baseline-subtracted trace is searched for its minimum
after sample 50 (skipping the baseline window). A fixed window of **10 samples before
+ 1 at minimum + 45 samples after** (56 samples total) is extracted:

```
|<-- PRE=10 -->|  min  |<---- POST=45 ---->|
index:          0 … 9   10   11 … 55
```

Pulses where the window extends past either edge of the waveform are discarded.

### Output

Saved as `pulse_library.npy`, shape `(N_pulses, 56)`, dtype `float32`,
baseline-subtracted (values near zero in the pre/post regions, negative dip at index 10).

From 60 000 input events, ~3753 pulse templates are produced.

---

## Background MC Input Files (`waveforms_bkg.py`)

Four ROOT files are loaded and concatenated before generation:

| File | Description |
|---|---|
| `MCBkg5000_10stats_0.root` | Background MC, seed 0 |
| `MCBkg24000_10stats_0.root` | Background MC, seed 0 |
| `MCBkg24000_10stats_1000.root` | Background MC, seed 1000 |
| `MCBkg35000_10stats_1.root` | Background MC, run 1 |

```python
for rf in ROOT_FILES:
    with uproot.open(rf) as f:
        tree = f["MCBkg"]
        ...
n_peaks_bkg    = np.concatenate(_n_peaks_list)
peak_q_bkg     = ak.concatenate(_peak_q_list)
peak_start_bkg = ak.concatenate(_peak_start_list)
```

### Sliding-window extraction

Each MC event covers a **35,000 ns** time window. Only hits in the first 10,000 ns
were used originally, discarding ~91% of events due to low charge in that slice.

The fix: for every MC event, six overlapping **10,000 ns windows** are extracted at
5,000 ns steps, fully covering the 35,000 ns range:

```
WINDOW_STARTS = [0, 5000, 10000, 15000, 20000, 25000]
```

For each window `[win_start, win_start + 10000)`:

```python
mask = (ts_all >= win_start) & (ts_all < win_end)
qs_w = qs_all[mask]
ts_w = ts_all[mask] - win_start   # shift to window-relative coordinates
```

Hit times are shifted to `[0, 10000)` before waveform generation so
`build_waveform_vec` is unchanged. Windows that fail `MIN_TOTAL_Q = 5.0` are
discarded. A single MC event can contribute up to 6 output waveforms.

Total windows tried = `n_events × 6`. With hits distributed uniformly across
the 35,000 ns window, the keep rate increases from ~9% (single window) to ~50%.

---

## Waveform Generation Using the Libraries

Both `waveforms_bkg.py` and `waveforms_sig.py` share the same `build_waveform_vec`
function. At module load time the libraries are prepared:

```python
_baseline_lib  = np.load("baseline_library.npy", mmap_mode="r")   # read-only memmap
_pulse_lib_raw = np.load("pulse_library.npy")

# Normalize each pulse so its minimum = −1 (unit template)
_pulse_mins     = np.abs(_pulse_lib_raw[:, PRE_SAMPLES])
pulse_templates = (_pulse_lib_raw / _pulse_mins[:, None]).astype(np.float32)
```

`mmap_mode="r"` is used for the baseline library (~190 MB) to avoid loading it fully
into RAM.

### `build_waveform_vec(qs, ts)`

Given a list of PE charges `qs` and hit times `ts` (in samples):

**Step 1 — Baseline**

Draw one random stitched baseline from the library and crop/tile to `WAVEFORM_LEN`:

```python
bl_idx = int(rng.integers(0, n_baseline))
wf = _baseline_lib[bl_idx, :WAVEFORM_LEN].astype(np.float32)
```

**Step 2 — Pulse placement**

For each hit `(qi, si)` within the waveform window:

```python
tpl_idx  = int(rng.integers(0, n_pulse))
template = pulse_templates[tpl_idx]     # shape (56,), min = −1 at index PRE_SAMPLES
amp      = float(qi) * PULSE_SCALE      # ADC counts at peak (e.g. 1 PE × 6 = −6 ADC)

peak     = int(round(float(si)))        # si is the sample of the pulse minimum
t0, t1   = peak - PRE_SAMPLES, peak + POST_SAMPLES + 1
w0, w1   = max(0, t0), min(WAVEFORM_LEN, t1)          # clip to waveform boundary
wf[w0:w1] += amp * template[w0-t0 : w0-t0 + (w1-w0)]
```

`si` is interpreted as the **sample index of the pulse minimum**. The template is
placed so its minimum aligns with `si`. Templates that extend past the waveform edge
are partially applied (boundary clipping).

**Step 3 — Quantize**

```python
return np.round(wf).astype(np.int16)
```

### Amplitude scaling

`PULSE_SCALE = 6` converts PE charge to ADC counts at the pulse minimum.
Each template is normalized to `min = −1`, so a hit with charge `q = 1 PE` produces
a pulse dip of `−PULSE_SCALE = −6` ADC counts. Multiple hits accumulate additively
before rounding.

### Comparison: Gaussian vs. library

| | Old (Gaussian) | New (library) |
|---|---|---|
| Baseline | `round(N(0, 0.5))` — white, uncorrelated | Real correlated noise, integer-quantized |
| Pulse shape | Symmetric Gaussian, σ = 20 samples | Asymmetric: fast rise (~10 ns), slow tail (~45 ns) |
| Pulse variation | None — identical every event | Random draw from 3753 measured templates |
| Pulse polarity | Positive (above baseline) | Negative (dip below baseline), matching data |

---

## File Summary

| File | Purpose |
|---|---|
| `build_baseline_library.py` | Build `baseline_library.npy` from noise-only DT5751 waveforms |
| `build_pulse_library.py` | Build `pulse_library.npy` from single-PE DT5751 waveforms |
| `plot_waveforms.py` | Explore DT5751 data: amplitude histogram, sample waveforms by group |
| `waveforms_bkg.py` | Generate background simulation waveforms using libraries |
| `waveforms_sig.py` | Generate signal+background simulation waveforms using libraries |
| `generate_single_simulated_event.py` | Generate one raw 10,000-point signal waveform for function-generator playback |
| `export_siglent_raw_waveform.py` | Convert a raw event to a calibrated, USB-loadable Siglent SDG2X `.csv` package |
| `prepare_ml_ready.py` | Merge, split, and save `ml_ready/` data splits + norm stats |

### Library parameters

| Parameter | Value | Set in |
|---|---|---|
| `AMP_MAX` (noise cut) | 4.0 ADC | `build_baseline_library.py` |
| `N_STITCH` | 10 | `build_baseline_library.py` |
| `AMP_LO` / `AMP_HI` (PE cut) | 4.5 / 7.0 ADC | `build_pulse_library.py` |
| `PRE_SAMPLES` | 10 | `build_pulse_library.py` |
| `POST_SAMPLES` | 45 | `build_pulse_library.py` |
| `PULSE_SCALE` | 6 ADC/PE | `waveforms_bkg.py`, `waveforms_sig.py` |
| `NS_PER_SAMPLE` | 1 ns | all scripts |

---

## Training the CNN and BDT Classifiers

> **RFSoC4x2 deployment:** the scripts now support the one-active-channel fake
> data path described in [RFSOC_FAKE_DATASET.md](RFSOC_FAKE_DATASET.md).
> Native board captures remain preferred and are described in
> [RFSOC_BDT_DATASET.md](RFSOC_BDT_DATASET.md).

For the one-event function-generator workflow, use
`generate_single_simulated_event.py` and `export_siglent_raw_waveform.py` as
documented in [RFSOC_FAKE_DATASET.md](RFSOC_FAKE_DATASET.md). The function
generator input is the raw 10,000-point time waveform, never the 1,250 BDT
feature vector.

### Step 0 — Generate waveforms

```bash
# Background waveforms (label = 0)
python waveforms_bkg.py
# → waveforms_bkg_rfsoc.npy   shape (N_bkg, 1250)  int16

# Signal + background waveforms (label 0 or 1 controlled by SIG_RATE)
python waveforms_sig.py
# → waveforms_sig_rfsoc.npy   shape (N_sig, 1250)  int16
# → labels_sig_rfsoc.npy      shape (N_sig,)        int8
```

Both scripts resample 10,000 samples from 1 GS/s to 6,144 samples at
614.4 MS/s, quantize the selected channel, and apply the FPGA pair-average and
bin-center map to produce **1,250 BDT inputs**, stored as int16.

The current RFSoC image carries two ADC samples per RFDC word. The generators
therefore save both possible sub-word trigger alignments (sample offsets 0 and
1) for every raw waveform by default. Both augmented copies use the same
source-event group ID, so `prepare_ml_ready.py` keeps them in the same split.
Set `RFSOC_TRIGGER_PHASE_SAMPLES=0` only to disable this augmentation for a
diagnostic run.

`waveforms_bkg.py` loads four ROOT files (combined ~40 000+ MC events), applies six
sliding 10 000 ns windows per event, and keeps windows with total charge ≥ 5.0 PE.
All output waveforms are label 0.

`waveforms_sig.py` injects signal at rate `SIG_RATE` (default 1.0, i.e. every event
has a signal) and writes per-event labels to `labels_sig_rfsoc.npy`.

### Step 1 — Build `ml_ready_rfsoc_fake/` splits

```bash
python prepare_ml_ready.py
```

The script combines the two feature files, assigns labels, performs a
class-stratified split by original MC event, computes z-score statistics from
the **training set only**, and saves everything to `ml_ready_rfsoc_fake/`.
Keeping complete source-event groups together prevents the six overlapping
background windows from leaking between training and evaluation.

Expected layout:

```
ml_ready_rfsoc_fake/
  X_train.npy    (N_train, 1250)  int16   ← raw waveforms, un-normalized
  X_val.npy      (N_val,   1250)  int16
  X_test.npy     (N_test,  1250)  int16
  y_train.npy    (N_train,)       int8
  y_val.npy      (N_val,)         int8
  y_test.npy     (N_test,)        int8
  groups_train.npy, groups_val.npy, groups_test.npy
  norm_stats.npy (2,)             float32  [mu, sigma]
```

Normalization (`(x − mu) / (sig + 1e-8)`) is applied at training time:
- **tf.data pipeline** (memory-efficient): cast and normalize per batch inside `make_dataset`
- **`coherent_csi.py`** (numpy): `preprocess_waveforms()` loads all splits into RAM and normalizes upfront

Both use the same `norm_stats.npy` and produce identical normalized values.

### Step 2 — Train the CNN (`coherent_csi.py`)

```bash
python coherent_csi.py
```

The script:
1. Loads `ml_ready/` splits and applies z-score normalization (`PREPROCESS_MODE = "zscore"`)
2. Trains a float 3-Conv1D model (input length 1250, `PULSE_SCALE`-scaled waveforms)
3. Performs QAT with QKeras (8-bit weights, 8-bit activations)
4. Converts both float and QKeras models to HLS via hls4ml (Vitis backend)
5. Runs C synthesis + Vivado logic synthesis on the RFSoC4x2 target

Key configuration knobs in `coherent_csi.py`:

| Variable | Default | Effect |
|---|---|---|
| `PREPROCESS_MODE` | `"zscore"` | Input normalization (use `"zscore"` to match reference) |
| `EXPORT_LOGITS` | `True` | Export pre-sigmoid score; classification threshold = 0 |
| `HLS_PRECISION_MODE` | `"wide"` | Start wide; switch to `"profile"` once Keras ≈ hls4ml |
| `TRAIN_FLOAT` | `True` | Set `False` to reload saved float model |
| `TRAIN_QAT` | `True` | Set `False` to reload saved QKeras model |

Outputs: trained models in `ml_ready/`, HLS projects in `csi_hls4ml_prj_*/`,
synthesis reports printed to stdout.

### Step 3 — Train the BDT (`csi_bdt.py`)

```bash
python csi_bdt.py
```

The script:
1. Loads the same `ml_ready/` splits with the same z-score normalization
2. Flattens each waveform to a 1250-element feature vector
3. Trains an XGBoost binary classifier with class-weight balancing
4. Converts the trained BDT to HLS via conifer (Vitis HLS backend)
5. Runs bit-accurate emulation and Vivado synthesis

Key configuration knobs in `csi_bdt.py`:

| Variable | Default | Effect |
|---|---|---|
| `N_ESTIMATORS` | 50 | Number of trees — more trees → better AUC, more FPGA LUTs |
| `MAX_DEPTH` | 5 | Tree depth — larger → more expressive, more resources |
| `LEARNING_RATE` | 0.3 | XGBoost shrinkage |
| `EARLY_STOPPING` | 15 | Stop if val AUC does not improve for this many rounds |

Output: BDT model and HLS project in `csi_bdt_prj/`.

### Full pipeline at a glance

```
DT5751.root
    │
    ├── build_baseline_library.py  →  baseline_library.npy   (4778 × 10000)
    └── build_pulse_library.py     →  pulse_library.npy      (3753 × 56)
                │
                ▼
    MCBkg5000_10stats_0.root   ─┐
    MCBkg24000_10stats_0.root  ─┤
    MCBkg24000_10stats_1000.root─┤→  waveforms_bkg.py  →  waveforms_bkg_rfsoc.npy  (N_bkg × 1250, label=0)
    MCBkg35000_10stats_1.root  ─┘     (6 windows × N_MC events, Q ≥ 5 PE)

    MCBkg*.root + signal distributions
                │
                └──────────────────────→  waveforms_sig.py  →  waveforms_sig_rfsoc.npy  (N_sig × 1250)
                                                                labels_sig_rfsoc.npy      (N_sig,)
                │
                ▼
    [group split + normalize]  →  ml_ready_rfsoc_fake/
                │
                ├── coherent_csi.py  →  CNN (float + QKeras) + hls4ml HLS project
                └── csi_bdt.py       →  XGBoost BDT + conifer HLS project
```

---

## FPGA Deployment for PYNQ on KV260

### Tool relationship

hls4ml and conifer are **independent tools** — conifer does not appear in hls4ml's backend list and is not called by it. They coexist in the pipeline because they target different model types:

| Tool | Model | Backend | PYNQ runtime |
|---|---|---|---|
| hls4ml | CNN (Keras/QKeras) | Vitis / VitisAcceleratorIPFlow | `NeuralNetworkOverlay` (AXI-DMA) |
| conifer | BDT (XGBoost/sklearn) | xilinxhls (Vitis HLS only) | `ZynqDriver` |

### Target board

The target board was changed from **RFSoC4x2** (`xczu48dr-ffvg1517-2-e`) to **KV260** (`xck26-sfvc784-2LV-c`). KV260 is natively supported in conifer's board registry — no manual `register_board_config` call is needed. Board selection for deployment is done via `AcceleratorConfig` in the conifer config dictionary, not through the board registry API.

### CNN deployment (`coherent_csi.py` — Step 13)

Uses the `VitisAcceleratorIPFlow` backend (hls4ml PR #1134, branch `vitis_accelerator_ip_flow`). The QKeras model is converted with `backend='VitisAcceleratorIPFlow', board='kv260'` into a separate output directory `csi_hls4ml_prj_kv260_*/`. Build is triggered with `export=True, bitfile=True`. Deployment files (`.bit`, `.hwh`, `axi_stream_driver.py`) land in the Vivado project's `impl_1/` run directory. Controlled by `DEPLOY_PYNQ = False` (default off).

Prerequisites:
1. Install hls4ml from PR #1134: `pip install git+https://github.com/steltze/hls4ml.git@vitis_accelerator_ip_flow`
2. Add KV260 board files to Vivado via `~/.Xilinx/Vivado/Vivado_init.tcl` (required on SLAC cluster where Vivado installation directory is read-only)
3. Add kv260 entry to `hls4ml/backends/vivado_accelerator/supported_boards.json` and copy TCL/driver templates from `zcu104/`

### BDT deployment (`csi_bdt.py` — Step 7)

Uses conifer's `AcceleratorConfig` mechanism:

```python
pynq_cfg["AcceleratorConfig"] = {
    "Board": "kv260",
    "InterfaceType": "float",
}
pynq_model = conifer.model.load_model(f"{OUTPUT_DIR}/my_prj.json", new_config=pynq_cfg)
pynq_model.build(synth=True, bitfile=True, package=True)
```

`conifer.model.load_model()` reuses the already-trained model JSON with a new PYNQ config, avoiding re-running HLS synthesis. `package=True` produces a ZIP archive (`csi_bdt_kv260.zip`) containing the `.bit` file and all files needed for on-board inference.

On-board inference uses `ZynqDriver`:
```python
accelerator = conifer.backends.xilinxhls.runtime.ZynqDriver('csi_bdt_kv260.bit', batch_size=1)
y_pynq = accelerator.decision_function(X_raw[:, feat_idx])
```

The conifer build stages are sequential: HLS C synthesis (`synth=True`) → Vivado logic synthesis (`vsynth=True`, resource report only) → IP export → Vivado block design + place & route + bitstream (`bitfile=True`). The `export=False` flag in the HLS TCL log means only HLS synthesis ran, not the full bitfile flow.

---

## BDT Feature Selection for FPGA

### LUT over-utilization problem

With 1250 raw time-bin features, each of the `N_trees × (2^MAX_DEPTH − 1)` tree nodes requires a 1250:1 multiplexer to select which feature to compare. With 50 trees and depth 5 this produces ~278k LUTs — 2.4× over KV260's 117k capacity.

### Feature selection approach

XGBoost feature importances (gain) are used to select the top `N_TOP_FEATURES` time bins. The selected bins are sorted to preserve temporal order and the sklearn GBT (the conifer model) is trained only on those bins. The XGBoost model continues to use all 1250 features for the software accuracy reference.

```python
top_feat_idx = np.sort(np.argsort(importances)[::-1][:N_TOP_FEATURES])
X_train_sel  = X_train[:, top_feat_idx]
```

LUT scaling is approximately linear with the number of features:

| `N_TOP_FEATURES` | Est. LUTs | Signal window coverage |
|---|---|---|
| 100 | ~22k | ~40% of bins 125–375 |
| 200 | ~44k | ~80% of bins 125–375 |
| **250** | **~56k** | **~100% of bins 125–375** |
| 1250 | ~278k | 100% (does not fit KV260) |

### Why charge-sum aggregation is unsuitable

The primary discriminating variable between CEνNS signal and background in CsI[Tl] is **pulse shape** (PSD), not total charge — the charge distributions of signal and background events overlap closely. CsI[Tl] scintillation produces a characteristic fast/slow light ratio for nuclear recoils that differs from electromagnetic backgrounds, encoded in the fine temporal structure of the waveform.

Replacing raw time bins with aggregate charge-sum windows would destroy this pulse shape information. Individual bin amplitudes must be preserved so the BDT can learn PSD from the amplitude pattern across the selected bins.

### Signal window and `N_TOP_FEATURES = 250`

The signal start time is randomised uniformly over 1000–3000 ns, corresponding
approximately to RFSoC model bins 125–375 (8 ns per bin). XGBoost importance
therefore tends to select features in this region. The selected indices are
saved to `csi_bdt_prj/top_feat_idx.npy` and must be applied as a column slice
before on-board inference.

### Results with `N_TOP_FEATURES = 250`

| Model | Features | AUC |
|---|---|---|
| XGBoost | 1250 | 0.9531 |
| sklearn GBT → conifer | 250 | 0.9495 |
| conifer HLS emulation | 250 | 0.9495 |

AUC degradation from feature selection: −0.0036. The historical standalone
Conifer test used `ap_fixed<24,12>` (MAE = 0.000914, corr = 0.99994). The
integrated RFSoC4x2 kernel uses `ap_fixed<18,8>` and must be revalidated with
the RFSoC-matched dataset and firmware.

---

## On-Board Inference on KV260 (BDT / conifer)

### Prerequisites

- KV260 running Ubuntu with PYNQ installed
- SSH access to the board (`ubuntu@<board-ip>`)
- Bitstream build completed on the workstation (`DEPLOY_PYNQ=True`, `SYNTHESIZE=True`)

### Step 1 — Verify build outputs on the workstation

After `csi_bdt.py` completes with `DEPLOY_PYNQ=True`, confirm these files exist:

```
csi_bdt_prj_kv260/
├── csi_bdt_kv260.zip       ← packaged bitstream + hardware handoff
└── pynq_data/
    ├── X_test.npy           ← feature-selected test inputs, shape (1000, 250), float32
    ├── y_test.npy           ← ground-truth labels, shape (1000,)
    ├── y_xgboost_ref.npy    ← XGBoost reference probabilities
    ├── y_sklearn_ref.npy    ← sklearn GBT reference probabilities
    └── top_feat_idx.npy     ← selected feature indices, shape (250,)
```

### Step 2 — Transfer files to KV260

```bash
# On the workstation — create a deployment directory on the board and copy files
ssh ubuntu@<board-ip> "mkdir -p ~/csi_deploy/pynq_data"

scp csi_bdt_prj_kv260/csi_bdt_kv260.zip          ubuntu@<board-ip>:~/csi_deploy/
scp csi_bdt_prj_kv260/csi_bdt_kv260.json         ubuntu@<board-ip>:~/csi_deploy/
scp csi_bdt_prj_kv260/pynq_data/X_test.npy       ubuntu@<board-ip>:~/csi_deploy/pynq_data/
scp csi_bdt_prj_kv260/pynq_data/y_test.npy       ubuntu@<board-ip>:~/csi_deploy/pynq_data/
scp csi_bdt_prj_kv260/pynq_data/y_xgboost_ref.npy ubuntu@<board-ip>:~/csi_deploy/pynq_data/
scp csi_bdt_prj_kv260/pynq_data/y_sklearn_ref.npy ubuntu@<board-ip>:~/csi_deploy/pynq_data/
scp csi_bdt_prj_kv260/pynq_data/top_feat_idx.npy  ubuntu@<board-ip>:~/csi_deploy/pynq_data/
```

### Step 3 — Set up the board

SSH into the board:

```bash
ssh ubuntu@<board-ip>
cd ~/csi_deploy
```

Unzip the conifer package and confirm all three required files are present:

```bash
unzip csi_bdt_kv260.zip
ls *.bit *.hwh *.json
# Must see: csi_bdt_kv260.bit  csi_bdt_kv260.hwh  csi_bdt_kv260.json
# ZynqDriver uses the .json for the AXI4-Lite register map — missing it causes constant output
```

Conifer is required — it uses AXI4-Lite registers directly (not AXI-DMA) and the register map is internal to `ZynqDriver`. Install from a wheel downloaded on the workstation (board has no internet):

```bash
# On the workstation
pip download conifer --no-deps -d ./wheels/
scp ./wheels/conifer-*.whl ubuntu@<board-ip>:~/

# On the board
pip install ~/conifer-*.whl --no-deps
python -c "import conifer; print(conifer.__version__)"
```

The "Could not import xgboost/ydf converter" warnings on import are harmless — those packages are not needed for inference.

### Step 4 — Validate deployment (`run_inference.py`)

Run this once after deployment to confirm the FPGA output matches the float model and to measure latency. Uses the pre-saved test set from the workstation.

```python
# Requires on board: conifer==<workstation_version> (from wheel), numpy (pre-installed)
# Required files in working directory: csi_bdt_kv260.bit, csi_bdt_kv260.hwh,
#   csi_bdt_kv260.json  ← ZynqDriver uses this to determine n_features / n_classes
# Note: ZynqDriver uses the Forest Processing Unit (FPU) — inputs/outputs go via
#   DMA buffers (pynq.allocate, physical address), not per-feature AXI4-Lite registers.
import time
import numpy as np
import conifer

# ── Metrics helpers (numpy-only, no sklearn) ───────────────────────────────────
def accuracy(y_true, y_pred):
    return float(np.mean(np.asarray(y_true) == np.asarray(y_pred)))

def roc_auc(y_true, y_score):
    y_true  = np.asarray(y_true,  dtype=float)
    y_score = np.asarray(y_score, dtype=float)
    order   = np.argsort(-y_score)
    y_true  = y_true[order]
    tp = np.cumsum(y_true);  fp = np.cumsum(1 - y_true)
    return float(np.trapz(tp / tp[-1], fp / fp[-1]))

# ── Load test data ─────────────────────────────────────────────────────────────
X_test    = np.load('pynq_data/X_test.npy')         # (1000, 250) float32
y_test    = np.load('pynq_data/y_test.npy')
y_xgb_ref = np.load('pynq_data/y_xgboost_ref.npy')
y_sk_ref  = np.load('pynq_data/y_sklearn_ref.npy')

print(f"Test samples : {len(X_test)}")
print(f"Input shape  : {X_test.shape}  (N, 250 selected features)")
print(f"Signal frac  : {y_test.mean()*100:.1f}%")

# ── Load accelerator ───────────────────────────────────────────────────────────
print("\nLoading bitstream …")
accelerator = conifer.backends.xilinxhls.runtime.ZynqDriver(
    'csi_bdt_kv260.bit', batch_size=1)
print("Bitstream loaded.")

# ── Inference first — latency measurement runs after to avoid state corruption ─
print(f"\nRunning inference on {len(X_test)} events …")
# decision_function returns the same ybuf object every call — [0] is a view, not a copy.
# float() forces an immediate scalar copy, preventing all 1000 entries from
# aliasing to the last computed value.
y_logit = np.array([
    float(accelerator.decision_function(X_test[i:i+1]).flat[0])
    for i in range(len(X_test))
])

y_prob = 1.0 / (1.0 + np.exp(-y_logit))
y_pred = (y_prob >= 0.5).astype(int)

# ── Per-model performance ──────────────────────────────────────────────────────
sig  = y_test == 1
bkg  = y_test == 0

def working_point(y_prob, threshold=0.5):
    pred = y_prob >= threshold
    se = float(pred[sig].mean())   # signal efficiency
    br = float((~pred)[bkg].mean()) # background rejection
    return se, br

se_fpga, br_fpga = working_point(y_prob)
se_sk,   br_sk   = working_point(y_sk_ref)
se_xgb,  br_xgb  = working_point(y_xgb_ref)

print(f"\n  {'Model':<26} {'Accuracy':>10} {'AUC':>8} {'SigEff@0.5':>11} {'BkgRej@0.5':>11}")
print(f"  {'-'*69}")
print(f"  {'KV260 FPGA':<26} {accuracy(y_test, y_pred):>10.4f} {roc_auc(y_test, y_prob):>8.4f} {se_fpga:>11.4f} {br_fpga:>11.4f}")
print(f"  {'sklearn GBT (float ref)':<26} {accuracy(y_test, y_sk_ref>=0.5):>10.4f} {roc_auc(y_test, y_sk_ref):>8.4f} {se_sk:>11.4f} {br_sk:>11.4f}")
print(f"  {'XGBoost (float ref)':<26} {accuracy(y_test, y_xgb_ref>=0.5):>10.4f} {roc_auc(y_test, y_xgb_ref):>8.4f} {se_xgb:>11.4f} {br_xgb:>11.4f}")

# ── Score distribution by class ────────────────────────────────────────────────
print(f"\n  Score distribution (probability after sigmoid):")
print(f"  {'Model':<26} {'Sig mean':>9} {'Sig p50':>8} {'Bkg mean':>9} {'Bkg p50':>8}")
print(f"  {'-'*62}")
for label, yp in [('KV260 FPGA', y_prob), ('sklearn GBT', y_sk_ref), ('XGBoost', y_xgb_ref)]:
    print(f"  {label:<26} {yp[sig].mean():>9.4f} {float(np.median(yp[sig])):>8.4f} "
          f"{yp[bkg].mean():>9.4f} {float(np.median(yp[bkg])):>8.4f}")

# ── Event-level disagreement FPGA vs float references ─────────────────────────
fpga_pred  = y_prob   >= 0.5
sk_pred    = y_sk_ref >= 0.5
xgb_pred   = y_xgb_ref >= 0.5

disagree_sk  = int((fpga_pred != sk_pred).sum())
disagree_xgb = int((fpga_pred != xgb_pred).sum())
print(f"\n  Event-level disagreement (threshold=0.5, N={len(y_test)}):")
print(f"    FPGA vs sklearn GBT : {disagree_sk:4d} events differ  ({100*disagree_sk/len(y_test):.2f}%)")
print(f"    FPGA vs XGBoost     : {disagree_xgb:4d} events differ  ({100*disagree_xgb/len(y_test):.2f}%)")

# ── Fidelity: FPGA output scores vs float references ──────────────────────────
mae_sk  = float(np.abs(y_sk_ref  - y_prob).mean())
mae_xgb = float(np.abs(y_xgb_ref - y_prob).mean())
corr_sk  = float(np.corrcoef(y_sk_ref.ravel(),  y_prob.ravel())[0, 1])
corr_xgb = float(np.corrcoef(y_xgb_ref.ravel(), y_prob.ravel())[0, 1])
print(f"\n  Score fidelity (FPGA probability vs float reference):")
print(f"  {'Comparison':<30} {'MAE':>8} {'Corr':>8}")
print(f"  {'-'*48}")
print(f"  {'FPGA vs sklearn GBT':<30} {mae_sk:>8.5f} {corr_sk:>8.6f}")
print(f"  {'FPGA vs XGBoost':<30} {mae_xgb:>8.5f} {corr_xgb:>8.6f}")

# ── Plots (saved to PNG — SCP back to workstation for viewing) ────────────────
# Always save scores for workstation plotting (plot_07_inference.py)
np.savez('fpga_results.npz',
         y_prob=y_prob, y_sk_ref=y_sk_ref,
         y_xgb_ref=y_xgb_ref, y_test=y_test)
print("  Saved → fpga_results.npz  (SCP to workstation for plot_07_inference.py)")

try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle("KV260 FPGA vs Float References", fontsize=12, fontweight='bold')

    # ROC curves
    def roc_curve_arrays(y_true, y_score):
        order = np.argsort(-y_score)
        y_true = np.asarray(y_true, dtype=float)[order]
        tp = np.cumsum(y_true);  fp = np.cumsum(1 - y_true)
        return fp / fp[-1], tp / tp[-1]

    ax = axes[0]
    for label, yp, ls, col in [
        ('KV260 FPGA',       y_prob,    '-',  'tomato'),
        ('sklearn GBT',      y_sk_ref,  '--', 'steelblue'),
        ('XGBoost',          y_xgb_ref, ':',  'seagreen'),
    ]:
        fpr, tpr = roc_curve_arrays(y_test, yp)
        auc = float(np.trapz(tpr, fpr))
        ax.plot(fpr, tpr, color=col, ls=ls, lw=2, label=f'{label}  AUC={auc:.4f}')
    ax.plot([0,1],[0,1],'gray',ls=':',lw=1)
    ax.set_xlabel('False Positive Rate'); ax.set_ylabel('True Positive Rate')
    ax.set_title('ROC Curve'); ax.legend(fontsize=8); ax.grid(True, ls=':', alpha=0.4)

    # Score distributions
    ax = axes[1]
    bins = np.linspace(0, 1, 50)
    for label, yp, col in [('KV260 FPGA', y_prob, 'tomato'),
                             ('sklearn GBT', y_sk_ref, 'steelblue')]:
        ax.hist(yp[sig], bins=bins, density=True, histtype='step', lw=2,
                color=col, ls='-',  label=f'{label} sig')
        ax.hist(yp[bkg], bins=bins, density=True, histtype='step', lw=2,
                color=col, ls='--', label=f'{label} bkg')
    ax.set_xlabel('Output probability'); ax.set_ylabel('Density')
    ax.set_title('Score distribution'); ax.legend(fontsize=7); ax.grid(True, ls=':', alpha=0.4)

    # Scatter: FPGA vs sklearn ref
    ax = axes[2]
    ax.scatter(y_sk_ref[bkg], y_prob[bkg], s=4, alpha=0.4, color='steelblue', label='Background')
    ax.scatter(y_sk_ref[sig], y_prob[sig], s=4, alpha=0.4, color='tomato',    label='Signal')
    ax.plot([0,1],[0,1],'k--',lw=1,label='y = x')
    ax.set_xlabel('sklearn GBT probability'); ax.set_ylabel('KV260 FPGA probability')
    ax.set_title(f'FPGA vs sklearn  MAE={mae_sk:.4f}'); ax.legend(fontsize=8)
    ax.grid(True, ls=':', alpha=0.4)

    plt.tight_layout()
    plt.savefig('fpga_comparison.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("\n  Saved → fpga_comparison.png  (SCP to workstation to view)")

except ImportError:
    np.save('fpga_results.npz', 0)  # placeholder
    np.savez('fpga_results.npz',
             y_prob=y_prob, y_sk_ref=y_sk_ref, y_xgb_ref=y_xgb_ref,
             y_test=y_test)
    print("\n  matplotlib not available — saved scores to fpga_results.npz")
    print("  On workstation: d=np.load('fpga_results.npz'); plot d['y_prob'] vs d['y_sk_ref']")

# ── Latency measurement (after inference to avoid state corruption) ────────────
N_WARMUP, N_TIME = 10, 200
for i in range(N_WARMUP):
    accelerator.decision_function(X_test[0:1])
t0 = time.perf_counter()
for i in range(N_TIME):
    accelerator.decision_function(X_test[i % len(X_test):i % len(X_test) + 1])
t1 = time.perf_counter()
latency_us = (t1 - t0) / N_TIME * 1e6
print(f"\n  Latency : {latency_us:.1f} μs/inference  (end-to-end AXI4-Lite + FPGA compute)")
```

```bash
python run_inference.py
```

### Step 5 — Production use: real-time inference from raw waveforms

Embed this in the DAQ loop to classify individual waveforms as they arrive from the digitizer. Requires `norm_stats.npy` copied from `ml_ready/` on the workstation.

```python
import numpy as np
import conifer

# Load preprocessing parameters (copy norm_stats.npy from ml_ready/ on workstation)
mu, sig      = np.load('norm_stats.npy')
top_feat_idx = np.load('pynq_data/top_feat_idx.npy')   # shape (250,)

accelerator = conifer.backends.xilinxhls.runtime.ZynqDriver(
    'csi_bdt_kv260.bit', batch_size=1)

def predict(waveform_raw):
    """
    waveform_raw : np.ndarray, shape (10000,) or (1250,) int16
                   Raw ADC counts from the digitizer, downsampled to 1250 if needed.
    Returns: probability of signal (float)
    """
    x = waveform_raw.astype(np.float32)
    x = (x - mu) / (sig + 1e-8)          # z-score normalization
    x = x[top_feat_idx]                   # select top 250 features
    logit = float(accelerator.decision_function(x.reshape(1, -1)).flat[0])
    return float(1.0 / (1.0 + np.exp(-logit)))
```

Note: `norm_stats.npy` must also be copied from `ml_ready/norm_stats.npy` on the workstation.

### Expected results

| Metric | Expected value |
|---|---|
| KV260 AUC | ~0.9405 (matches sklearn GBT float reference) |
| MAE vs sklearn ref | < 0.005 |
| Corr vs sklearn ref | > 0.999 |

If the KV260 AUC is significantly lower than 0.9495, check that `X_test.npy` was generated with the same `N_TOP_FEATURES=250` and `norm_stats.npy` as the current training run.
