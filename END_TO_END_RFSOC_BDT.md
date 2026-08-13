# End-to-end CsI BDT workflow for RFSoC4x2

This is the canonical, reproducible workflow for building the measurement-driven
CsI waveform dataset, training the 250-input Conifer BDT, integrating it into
the RFSoC4x2 four-channel ADC kernel, building the Vitis 2025.2 image, replaying
simulated events with a Siglent SDG2042X, and proving that the score printed by
the board is bit-accurate.

Use the more focused documents for background and implementation detail:

- [WAVEFORM_SIMULATION.md](WAVEFORM_SIMULATION.md): DT5751 data and waveform model.
- [RFSOC_FAKE_DATASET.md](RFSOC_FAKE_DATASET.md): one-active-channel fake dataset.
- [RFSOC_BDT_DATASET.md](RFSOC_BDT_DATASET.md): preferred native-capture dataset.
- [RFSOC_BDT_VALIDATION.md](RFSOC_BDT_VALIDATION.md): ideal, analog, and bit-accurate score validation.
- `rfsoc4x2/VIVADO_2025_2_PORT.md`: full Vivado, PetaLinux, and Vitis platform creation.
- `rfsoc4x2/vitis_adc_platform_sum_bdt_trigger.md`: RFSoC kernel and metadata details.

## 1. Fixed deployment contract

Do not train or deploy until these assumptions match the RFSoC image:

| Item | Deployed value |
|---|---:|
| RFSoC sample rate | 614.4 MSa/s |
| Saved samples per channel | 16,384 |
| Channel order | `ADC_D, ADC_C, ADC_B, ADC_A` |
| RFDC samples per 32-bit word | 2 |
| Capture words | 8,192 |
| Accepted PPS word | 1,638 |
| BDT window | 3,072 words = 6,144 samples = 10 us |
| Source waveform bins | 1,250 |
| Deployed selected inputs | 250 |
| BDT input and score type | `ap_fixed<18,8>` |
| Score fractional bits | 10 |
| Signal decision | score greater than or equal to 0 |

For each RFDC word, the FPGA sign-extends both samples from all four channels,
sums the channels for each time lane, adds the two lane sums, and divides by two
with integer truncation toward zero. It selects the RFDC word nearest the center
of each of 1,250 source bins, gathers the 250 bins selected during training,
applies one global scalar z-score, and evaluates the Conifer trees.

The board metadata stores the signed score bits. The host prints

```text
score = raw / 1024
```

The BDT is currently diagnostic: PPS and the optional sum gate select events;
the BDT score is printed but does not accept or reject them.

## 2. Machines and directory names

The workflow may span three systems. Keep the names distinct:

```bash
# MC/training system: directory containing the CsI scripts and MC files
export CSI_DIR=/path/to/MCBkg

# FPGA workstation: Vitis/Vivado build checkout
export RFSOC4X2_DIR=$HOME/work/rfsoc4x2

# Use one immutable tag for all artifacts from one training run
export RUN_TAG=rfsoc_nominal_phase01
export ML_DIR=ml_ready_${RUN_TAG}
export BDT_PRJ=csi_bdt_prj_${RUN_TAG}
```

Do not mix `norm_stats.npy`, `top_feat_idx.npy`, generated firmware, or headers
between run tags. Record a checksum manifest when transferring a model.

## 3. Required source data

The measurement-driven fake-data path needs:

```text
DT5751.root
  WaveDump/waveform_ch0

MCBkg5000_10stats_0.root
MCBkg24000_10stats_0.root
MCBkg24000_10stats_1000.root
MCBkg35000_10stats_1.root
  MCBkg/PeakQ, PeakStart, PeakWidth

PeakDis_Sig/
  QvsPSDvsWidth.root   object QvsPSDvsWidth_10
  CsIScPro.root        object ScPro
  Dis_E_T.root         E_v_*, T_v_*_H
```

The distribution directory must be a real path. A literal placeholder such as
`/path/used/for/PeakDis_Sig` produces a `FileNotFoundError`.

Before a long run, check every input:

```bash
cd "$CSI_DIR"

for file in \
  DT5751.root \
  MCBkg5000_10stats_0.root \
  MCBkg24000_10stats_0.root \
  MCBkg24000_10stats_1000.root \
  MCBkg35000_10stats_1.root \
  PeakDis_Sig/QvsPSDvsWidth.root \
  PeakDis_Sig/CsIScPro.root \
  PeakDis_Sig/Dis_E_T.root; do
  test -s "$file" || echo "MISSING: $file"
done
```

No output means the named inputs exist and are nonempty.

## 4. Build the measured PMT libraries

### 4.1 Baseline library

`build_baseline_library.py` selects DT5751 waveforms whose maximum absolute
deviation from the initial 50-sample baseline is less than 4 ADC counts. It
subtracts the waveform mean and stitches ten randomly selected noise traces.

```bash
cd "$CSI_DIR"

python3 build_baseline_library.py \
  --root-file DT5751.root \
  --save-file baseline_library.npy \
  --amp-max 4.0 \
  --n-stitch 10 \
  --ns-per-sample 1 \
  --max-events 60000 \
  --seed 42
```

Outputs:

```text
baseline_library.npy          float32, (N, 10000) for 1000-sample inputs
baseline_library_samples.png
baseline_library_rms.png
```

The exact first dimension depends on the source file. Verify rather than
hard-coding it:

```bash
python3 - <<'PY'
import numpy as np
x = np.load("baseline_library.npy", mmap_mode="r")
print(x.shape, x.dtype, "mean", float(x.mean()), "RMS", float(x.std()))
assert x.ndim == 2 and x.shape[1] >= 10000
PY
```

### 4.2 Single-photoelectron pulse library

`build_pulse_library.py` estimates the first 50-sample baseline, selects
negative-going pulses with depth in `[4.5, 7.0)` ADC counts, subtracts the
baseline, locates the pulse minimum, and saves ten samples before the minimum,
the minimum, and 45 samples after it.

```bash
python3 build_pulse_library.py \
  --root-file DT5751.root \
  --save-file pulse_library.npy \
  --amp-lo 4.5 \
  --amp-hi 7.0 \
  --ns-per-sample 1 \
  --max-events 60000 \
  --seed 42
```

Outputs:

```text
pulse_library.npy             float32, (N_pulses, 56)
pulse_library_samples.png
pulse_library_average.png
pulse_library_min_dist.png
```

Verify polarity, length, and the aligned minimum:

```bash
python3 - <<'PY'
import numpy as np
x = np.load("pulse_library.npy")
print(x.shape, x.dtype)
print("minimum index values:", x[:, 10].min(), x[:, 10].max())
assert x.ndim == 2 and x.shape[1] == 56
assert np.all(x[:, 10] < 0)
PY
```

Inspect the PNGs. A bad amplitude cut or mixed pulse population propagates into
every simulated waveform and cannot be repaired during BDT training.

## 5. Generate background and signal feature datasets

The fake-data scripts create 10,000-sample DT5751-domain traces, then
`rfsoc_fake_preprocessing.py` performs the RFSoC conversion:

```text
1 GS/s, 10000 samples
  -> polyphase resample by 384/625
614.4 MSa/s, 6144 samples
  -> trigger phases 0 and 1
  -> RFSoC ADC quantization
  -> two-sample word average, truncation toward zero
  -> 1250 center-word features
```

Set all inputs and output names explicitly:

```bash
cd "$CSI_DIR"

export CSI_BKG_ROOT_FILES="MCBkg5000_10stats_0.root:MCBkg24000_10stats_0.root:MCBkg24000_10stats_1000.root:MCBkg35000_10stats_1.root"
export CSI_SIG_BKG_ROOT=MCBkg5000_10stats_0.root
export CSI_SIGNAL_DIST_DIR=PeakDis_Sig
export CSI_BASELINE_LIBRARY=baseline_library.npy
export CSI_PULSE_LIBRARY=pulse_library.npy

export CSI_PULSE_SCALE=6
export CSI_SIGNAL_TIME_OFFSET_NS=2000

# Nominal fake-data conversion used for the phase01 dataset.
export RFSOC_ADC_SCALE=90.52734375
export RFSOC_ADC_OFFSET=0
export RFSOC_POLARITY=1
export RFSOC_ACTIVE_CHANNEL=ADC_B
export RFSOC_TRIGGER_PHASE_SAMPLES=all

export CSI_BKG_OUTPUT=waveforms_bkg_${RUN_TAG}.npy
export CSI_BKG_GROUP_OUTPUT=groups_bkg_${RUN_TAG}.npy
export CSI_SIG_OUTPUT=waveforms_sig_${RUN_TAG}.npy
export CSI_SIG_LABEL_OUTPUT=labels_sig_${RUN_TAG}.npy
export CSI_SIG_GROUP_OUTPUT=groups_sig_${RUN_TAG}.npy

python3 waveforms_bkg.py | tee "waveforms_bkg_${RUN_TAG}.log"
python3 waveforms_sig.py | tee "waveforms_sig_${RUN_TAG}.log"
```

Background generation evaluates six 10-us windows per MC event and keeps
windows with at least 5 PE. Signal generation injects signal into a measured
baseline and background event, requires at least five in-window signal hits,
and applies the same 5-PE total-charge cut. Each accepted base waveform creates
two consecutive rows for trigger phases 0 and 1.

Expected files:

```text
waveforms_bkg_<tag>.npy       int16, (N_bkg, 1250)
groups_bkg_<tag>.npy          int64, (N_bkg,)
waveforms_bkg_<tag>.json      preprocessing sidecar

waveforms_sig_<tag>.npy       int16, (N_sig, 1250)
labels_sig_<tag>.npy          int8,  (N_sig,)
groups_sig_<tag>.npy          int64, (N_sig,)
waveforms_sig_<tag>.json      preprocessing sidecar
```

Validate both phase augmentation and sidecar compatibility:

```bash
python3 - <<'PY'
import json
import numpy as np

tag = "rfsoc_nominal_phase01"
for kind in ("bkg", "sig"):
    X = np.load(f"waveforms_{kind}_{tag}.npy", mmap_mode="r")
    groups = np.load(f"groups_{kind}_{tag}.npy")
    meta = json.load(open(f"waveforms_{kind}_{tag}.json"))
    counts = np.unique(np.unique(groups, return_counts=True)[1])
    print(kind, X.shape, X.dtype, "rows/group", counts,
          "scale", meta["adc_scale_rfsoc_counts_per_dt5751_count"],
          "phases", meta["trigger_phase_samples"])
    assert X.ndim == 2 and X.shape[1] == 1250
    assert np.array_equal(counts, [2])
    assert meta["trigger_phase_samples"] == [0, 1]

X = np.load(f"waveforms_sig_{tag}.npy", mmap_mode="r")
g = np.load(f"groups_sig_{tag}.npy")
different = sum(not np.array_equal(X[i], X[i + 1])
                for i in range(0, len(X), 2))
print("signal phase pairs with different features:", different, "/", len(X)//2)
PY
```

Do not treat the phase copies as independent events. Their shared group ID must
keep them in the same train, validation, or test split.

## 6. Build the ML-ready splits

`prepare_ml_ready.py` accepts explicit file names, performs a stratified split
by source group, and computes one global mean and sigma from training rows only.

```bash
python3 prepare_ml_ready.py \
  --bkg-file "waveforms_bkg_${RUN_TAG}.npy" \
  --sig-file "waveforms_sig_${RUN_TAG}.npy" \
  --label-file "labels_sig_${RUN_TAG}.npy" \
  --bkg-group-file "groups_bkg_${RUN_TAG}.npy" \
  --sig-group-file "groups_sig_${RUN_TAG}.npy" \
  --out-dir "$ML_DIR" \
  --val-frac 0.15 \
  --test-frac 0.15 \
  --seed 42
```

Output layout:

```text
ml_ready_<tag>/
  X_train.npy, X_val.npy, X_test.npy       int16, (N, 1250)
  y_train.npy, y_val.npy, y_test.npy       int8
  groups_train.npy, groups_val.npy, groups_test.npy
  norm_stats.npy                           float32 [mean, sigma]
  dataset_preprocessing.json
```

Perform the leakage and class checks:

```bash
python3 - <<'PY'
import os
import numpy as np

d = os.environ["ML_DIR"]
groups = {s: np.load(f"{d}/groups_{s}.npy") for s in ("train", "val", "test")}
for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
    assert not np.intersect1d(groups[a], groups[b]).size, (a, b)
for s in ("train", "val", "test"):
    X = np.load(f"{d}/X_{s}.npy", mmap_mode="r")
    y = np.load(f"{d}/y_{s}.npy")
    print(s, X.shape, np.unique(y, return_counts=True))
    assert X.shape[1] == 1250 and set(np.unique(y)) == {0, 1}
print("norm_stats [mean, sigma] =", np.load(f"{d}/norm_stats.npy"))
PY
```

If training occurs on another workstation, move the complete `ml_ready_<tag>`
directory and `csi_bdt.py`. The six `X_*`/`y_*` files and `norm_stats.npy` are
the minimum training inputs; retain the group files and metadata for provenance.

## 7. Train and validate the BDT

Use the environment containing compatible `xgboost`, `scikit-learn`, Conifer,
and Vitis HLS. These warnings do not prevent training or HLS conversion:

```text
Could not import conifer ydf converter
runtime module could not be imported
```

The required checks are that the sklearn converter and Xilinx HLS backend are
available.

Run training without the expensive synthesis first:

```bash
cd "$CSI_DIR"

CSI_ML_DIR="$ML_DIR" \
CSI_BDT_OUTPUT_DIR="$BDT_PRJ" \
CSI_BDT_SYNTHESIZE=0 \
python3 csi_bdt.py | tee "csi_bdt_${RUN_TAG}.log"
```

`csi_bdt.py` performs all of the following:

1. Loads raw 1,250-bin features and applies `norm_stats.npy`.
2. Trains an XGBoost reference model with early stopping.
3. Retrains with the selected number of trees.
4. Selects the 250 highest-gain source bins and sorts their indices.
5. Trains a 250-input sklearn GradientBoostingClassifier for Conifer.
6. Converts it to `ap_fixed<18,8>` Conifer firmware.
7. Compiles it and compares bit-accurate HLS logits with sklearn outputs.

Accept the run only after recording:

- validation and test accuracy/AUC;
- signal efficiency and background rejection at score threshold 0;
- `MAE(sklearn vs conifer)` and output correlation;
- number of selected features, trees, and maximum depth;
- the full training log and plots.

The critical artifacts are:

```text
<BDT_PRJ>/top_feat_idx.npy
<BDT_PRJ>/my_prj.json
<BDT_PRJ>/firmware/BDT.h
<BDT_PRJ>/firmware/BDT.cpp
<BDT_PRJ>/firmware/parameters.h
<ML_DIR>/norm_stats.npy
```

Their deployment roles are:

| File | Purpose | Must match |
|---|---|---|
| `BDT.h` | Conifer tree evaluator and reduction types | `BDT.cpp`, `parameters.h` |
| `BDT.cpp` | Generated tree-score implementation | `parameters.h` |
| `parameters.h` | Tree constants, thresholds, feature count, precision | all generated firmware |
| `top_feat_idx.npy` | Maps the 1,250 source bins to the 250 model inputs | trained Conifer model |
| `norm_stats.npy` | Training-only `[mean, sigma]` | training dataset and model |

The standalone Conifer synthesis reports, `.xo`, `.bit`, or KV260 PYNQ package
are not substituted directly into the RFSoC4x2 stream design. RFSoC deployment
uses the five files above to regenerate firmware/headers and then rebuilds the
integrated RFSoC kernel.

Optionally run the standalone Conifer HLS/Vivado synthesis to establish latency
and resource feasibility:

```bash
CSI_ML_DIR="$ML_DIR" \
CSI_BDT_OUTPUT_DIR="$BDT_PRJ" \
CSI_BDT_SYNTHESIZE=1 \
python3 csi_bdt.py | tee "csi_bdt_${RUN_TAG}_synthesis.log"
```

This synthesis is a model check. It does not update the integrated RFSoC
kernel or its xclbin.

## 8. Transfer one self-consistent model bundle

On the training workstation:

```bash
tar -czf "csi_bdt_${RUN_TAG}_artifacts.tar.gz" \
  "$BDT_PRJ" \
  "$ML_DIR/norm_stats.npy" \
  "csi_bdt_${RUN_TAG}.log"

sha256sum "csi_bdt_${RUN_TAG}_artifacts.tar.gz" \
  > "csi_bdt_${RUN_TAG}_artifacts.tar.gz.sha256"
```

Copy both files to the FPGA workstation and verify before extraction:

```bash
sha256sum -c "csi_bdt_${RUN_TAG}_artifacts.tar.gz.sha256"
mkdir -p "$RFSOC4X2_DIR/imported_models/$RUN_TAG"
tar -xzf "csi_bdt_${RUN_TAG}_artifacts.tar.gz" \
  -C "$RFSOC4X2_DIR/imported_models/$RUN_TAG"
```

Resolve the extracted paths explicitly. Do not guess them from an old run:

```bash
export CSI_IMPORT="$RFSOC4X2_DIR/imported_models/$RUN_TAG"
export IMPORT_BDT="$CSI_IMPORT/$BDT_PRJ"
export IMPORT_NORM="$CSI_IMPORT/$ML_DIR/norm_stats.npy"

for file in \
  "$IMPORT_BDT/top_feat_idx.npy" \
  "$IMPORT_BDT/firmware/BDT.h" \
  "$IMPORT_BDT/firmware/BDT.cpp" \
  "$IMPORT_BDT/firmware/parameters.h" \
  "$IMPORT_NORM"; do
  test -s "$file" || echo "MISSING: $file"
done
```

## 9. Import the BDT into RFSoC4x2

Back up the currently deployed generated files, then replace all three firmware
files together:

```bash
cd "$RFSOC4X2_DIR"

mkdir -p "model_backup_before_${RUN_TAG}"
cp csi_bdt_prj_kv260/firmware/{BDT.h,BDT.cpp,parameters.h} \
  "model_backup_before_${RUN_TAG}/"
cp src/vitis_adc_platform/{bdt_feature_indices.h,bdt_norm_config.h} \
  "model_backup_before_${RUN_TAG}/" 2>/dev/null || true

cp "$IMPORT_BDT/firmware/BDT.h" \
   "$IMPORT_BDT/firmware/BDT.cpp" \
   "$IMPORT_BDT/firmware/parameters.h" \
   csi_bdt_prj_kv260/firmware/
```

Generate both RFSoC headers. Current `export_bdt_headers.py` supports the
trigger-relative start and window arguments:

```bash
/usr/bin/python3 src/vitis_adc_platform/export_bdt_headers.py \
  --top-feat-idx "$IMPORT_BDT/top_feat_idx.npy" \
  --norm-stats "$IMPORT_NORM" \
  --capture-words 8192 \
  --source-bins 1250 \
  --source-start-word 1638 \
  --source-window-words 3072 \
  --output-dir src/vitis_adc_platform
```

Using `/usr/bin/python3` avoids accidentally invoking the PetaLinux SDK Python.
The exporter also has a NumPy-free `.npy` reader, so it works if system Python
does not have NumPy.

Verify the integration:

```bash
grep -nE 'n_trees|n_features|typedef ap_fixed' \
  csi_bdt_prj_kv260/firmware/parameters.h | head

grep -nE 'BDT_MODEL_INPUTS|BDT_FEATURE_SOURCE_START_WORD|BDT_FEATURE_SOURCE_WINDOW_WORDS' \
  src/vitis_adc_platform/bdt_feature_indices.h

grep -nE 'BDT_NORM_MEAN|BDT_NORM_INV_SIGMA' \
  src/vitis_adc_platform/bdt_norm_config.h

grep -n 'syn.cflags' \
  src/vitis_adc_platform/dummy_kernel_hls_bdt_2025_2.cfg
```

Required results are 250 model inputs, source start word 1,638, source window
3,072 words, `USE_CONIFER_BDT`, `BDT_USE_NORM_CONFIG`, and include paths to the
RFSoC integration and generated firmware. Normalization values are run-specific;
compare them with the newly generated header, not an older checked-in value.
For reference only, the validated phase01 run used mean `-11.8862019` and
inverse sigma `0.0130177395`; a new training split is expected to differ.

Record the exact deployed sources:

```bash
sha256sum \
  csi_bdt_prj_kv260/firmware/{BDT.h,BDT.cpp,parameters.h} \
  src/vitis_adc_platform/{bdt_feature_indices.h,bdt_norm_config.h} \
  > "model_${RUN_TAG}_rfsoc_sources.sha256"
```

## 10. Build the RFSoC4x2 Vitis 2025.2 image

Platform creation is documented in `rfsoc4x2/VIVADO_2025_2_PORT.md`. The
following begins with an existing Vitis 2025.2 XPFM and PetaLinux image set.

### 10.0 Create the platform when no XPFM exists

Use this only for a fresh platform. Preserve the complete logs and read the
version-specific port document before executing commands that create or write
an SD-card root filesystem.

Create the extensible two-sample-word XSA:

```bash
cd "$RFSOC4X2_DIR"
source /tools/Xilinx/Vivado/2025.2/settings64.sh
export RFSOC4X2_BOARD_REPO=/absolute/path/to/RFSoC4x2-BSP

vivado -mode batch \
  -source src/vitis_adc_platform/rfsoc_adc_hardware_2025_2.tcl \
  -tclargs \
    --output_dir "$PWD/build/vivado_2025_2_word2" \
    --export_xsa "$PWD/build/rfsoc_adc_hardware_2025_2_word2.xsa"

vivado -mode batch \
  -source src/vitis_adc_platform/check_rfsoc_adc_bd.tcl \
  -tclargs \
    --hardware_tcl "$PWD/src/vitis_adc_platform/rfsoc_adc_hardware_2025_2.tcl"
```

Create or reuse the verified PetaLinux 2025.2 image directory. A fresh project
must import the new XSA, apply the versioned device-tree additions, enable XRT,
RFDC, SPI, networking, and required Python packages, and produce at least:

```text
Image
rootfs.ext4
system.dtb
bl31.elf
boot.scr
pmufw.elf
u-boot.elf
zynqmp_fsbl.elf
```

With those files available, build the Vitis platform using the Vitis launcher,
not system Python:

```bash
source /tools/Xilinx/Vitis/2025.2/settings64.sh
export RFSOC4X2_VITIS_WORKSPACE=/absolute/path/to/vitis_workspace_2025_2_word2
export RFSOC4X2_XSA="$PWD/build/rfsoc_adc_hardware_2025_2_word2.xsa"
export RFSOC4X2_LINUX_IMAGE_DIR="$PWD/build/rfsoc-linux-2025_2/images/linux"

vitis -s src/vitis_adc_platform/create_rfsoc_adc_vitis_platform_2025_2.py \
  --platform-name rfsoc_adc_vitis_platform_2025_2_word2
```

Use `platforminfo` to verify platform clock ID 3 and all five stream tags:
`RFDC_DATA_AXIS`, `RFDC_TRIG_AXIS`, `RFDC_ADC_B_AXIS`, `RFDC_ADC_A_AXIS`, and
`PPS_TRIG_AXIS`. Then set `RFSOC4X2_XPFM` to the generated `.xpfm` file.

### 10.1 Compile and link the real-BDT kernel

```bash
cd "$RFSOC4X2_DIR"
source /tools/Xilinx/Vitis/2025.2/settings64.sh

export RFSOC4X2_XPFM=/absolute/path/to/rfsoc_adc_vitis_platform_2025_2_word2.xpfm
mkdir -p build/vitis_dummy_kernel_2025_2

v++ -c --mode hls \
  --platform "$RFSOC4X2_XPFM" \
  --freqhz=307200000 \
  --config src/vitis_adc_platform/dummy_kernel_hls_bdt_2025_2.cfg \
  --work_dir build/vitis_dummy_kernel_2025_2/hls_bdt_word2

test -s build/vitis_dummy_kernel_2025_2/dummy_kernel_bdt_word2.xo

v++ -l -t hw \
  --platform "$RFSOC4X2_XPFM" \
  --config src/vitis_adc_platform/dummy_kernel_link_2025_2.cfg \
  --temp_dir build/vitis_dummy_kernel_2025_2/link_bdt_word2 \
  --log_dir build/vitis_dummy_kernel_2025_2/logs_bdt_word2 \
  --save-temps \
  -o build/vitis_dummy_kernel_2025_2/dummy_kernel_bdt_word2.xclbin \
  build/vitis_dummy_kernel_2025_2/dummy_kernel_bdt_word2.xo

test -s build/vitis_dummy_kernel_2025_2/dummy_kernel_bdt_word2.xclbin
```

Confirm that this was a real build rather than a fast file copy:

```bash
stat -c '%y  %s  %n' \
  csi_bdt_prj_kv260/firmware/{BDT.cpp,parameters.h} \
  src/vitis_adc_platform/{bdt_feature_indices.h,bdt_norm_config.h,dummy_kernel_hls_bdt_2025_2.cfg} \
  build/vitis_dummy_kernel_2025_2/dummy_kernel_bdt_word2.xo
```

Review the HLS report for acquisition `II=1`. Review post-route timing and do
not deploy a design with negative setup or hold slack:

```bash
TIMING=$(find build/vitis_dummy_kernel_2025_2/link_bdt_word2 \
  -name '*timing_summary_routed.rpt' | head -1)
test -n "$TIMING"
sed -n '136,155p' "$TIMING"
grep -n 'All user specified timing constraints are met' "$TIMING"
```

The validated phase01 build met timing with positive WNS and WHS.

### 10.2 Cross-compile the matching host

```bash
conda deactivate 2>/dev/null || true
unset LD_LIBRARY_PATH PYTHONPATH PYTHONHOME
source build/rfsoc-linux-2025_2/images/linux/sdk/environment-setup-cortexa72-cortexa53-amd-linux

$CXX $CXXFLAGS -std=c++17 -O2 -Wall -Wextra \
  -o build/vitis_dummy_kernel_2025_2/test_adc_word2 \
  src/vitis_adc_platform/host.cpp \
  $LDFLAGS -lxrt_coreutil -pthread

file build/vitis_dummy_kernel_2025_2/test_adc_word2
```

`file` must report an AArch64 executable.

### 10.3 Package the boot files

```bash
export RFSOC4X2_LINUX_IMAGE_DIR="$PWD/build/rfsoc-linux-2025_2/images/linux"
export RFSOC4X2_WORD2_PACKAGE="$PWD/build/vitis_dummy_kernel_2025_2/package_bdt_word2"

v++ --package --target hw \
  --platform "$RFSOC4X2_XPFM" \
  --package.out_dir "$RFSOC4X2_WORD2_PACKAGE" \
  --package.boot_mode=sd \
  --package.no_image \
  --package.image_format=ext4 \
  --package.rootfs "$RFSOC4X2_LINUX_IMAGE_DIR/rootfs.ext4" \
  --package.kernel_image "$RFSOC4X2_LINUX_IMAGE_DIR/Image" \
  --package.dtb "$RFSOC4X2_LINUX_IMAGE_DIR/system.dtb" \
  --package.sd_file "$PWD/build/vitis_dummy_kernel_2025_2/test_adc_word2" \
  --package.sd_file "$PWD/build/vitis_dummy_kernel_2025_2/dummy_kernel_bdt_word2.xclbin" \
  "$PWD/build/vitis_dummy_kernel_2025_2/dummy_kernel_bdt_word2.xclbin"

for file in BOOT.BIN boot.scr Image system.dtb \
            test_adc_word2 dummy_kernel_bdt_word2.xclbin; do
  test -s "$RFSOC4X2_WORD2_PACKAGE/sd_card/$file" || echo "MISSING: $file"
done
```

No output from the loop means the package is complete.

## 11. Deploy to the RFSoC boot medium

Identify the removable device with `lsblk`; never assume `/dev/sda` on a new
system. The validated USB/SD layout used a FAT32 boot partition 1 and ext4
root partition 2. Power the board off before changing boot files.

```bash
lsblk -p -o NAME,SIZE,FSTYPE,LABEL,MOUNTPOINTS,MODEL,TRAN
```

After resolving the exact mounted boot directory:

```bash
export BOOT_MOUNT=/media/neutrino/BOOT

rsync -rt --no-owner --no-group --omit-dir-times \
  "$RFSOC4X2_WORD2_PACKAGE/sd_card/" "$BOOT_MOUNT/"

cmp "$RFSOC4X2_WORD2_PACKAGE/sd_card/BOOT.BIN" \
    "$BOOT_MOUNT/BOOT.BIN"
cmp "$RFSOC4X2_WORD2_PACKAGE/sd_card/dummy_kernel_bdt_word2.xclbin" \
    "$BOOT_MOUNT/dummy_kernel_bdt_word2.xclbin"
cmp "$RFSOC4X2_WORD2_PACKAGE/sd_card/test_adc_word2" \
    "$BOOT_MOUNT/test_adc_word2"
sync
```

Safely unmount the boot medium before removal.

## 12. Generate a single event for the Siglent

The function generator needs the raw 10,000-point, 1-GS/s waveform. Never play
a 1,250-feature array; that would apply RFSoC preprocessing twice.

Example stronger `nu_e` event:

```bash
cd "$CSI_DIR"

python3 generate_single_simulated_event.py \
  --background-root MCBkg5000_10stats_0.root \
  --distribution-dir PeakDis_Sig \
  --baseline-library baseline_library.npy \
  --pulse-library pulse_library.npy \
  --signal-type 3 \
  --signal-offset-ns 2000 \
  --scintillation-time-scale 0.5 \
  --min-signal-hits 20 \
  --max-tries 1000 \
  --pulse-scale 6 \
  --seed 43 \
  --output-prefix simulated_event_strong
```

This writes `.npy`, `.csv`, and `.json`. `--min-signal-hits 20` does not
guarantee a particular PE charge, so inspect the metadata:

```bash
python3 - <<'PY'
import json
d = json.load(open("simulated_event_strong.json"))
for key in ("signal_name", "signal_target_charge_pe", "signal_hits_in_window",
            "signal_peak_times_ns", "waveform_min", "waveform_max"):
    print(key, d[key])
PY
```

Screen the event with the ideal phase test in
[RFSOC_BDT_VALIDATION.md](RFSOC_BDT_VALIDATION.md) before using bench time.

## 13. Export a calibrated USB waveform

The validated bench wiring used a Siglent SDG2042X, 75 MSa/s TrueArb, a 10-us
period, 50-ohm load, RFSoC DSA 0 dB, CH1 into ADC_B, and CH2 as the independent
PPS/sync source.

The latest measured strong-event transfer was approximately 34,438 RFSoC
counts per generator volt. The established trigger-relative delay is
`-0.0732421875 us`. The comparator later reports only the remaining incremental
correction; a printed recommendation of `-0` means retain this embedded delay.

```bash
python3 export_siglent_raw_waveform.py \
  simulated_event_strong.npy \
  --output-prefix csi_event_strong \
  --usb-dir /path/to/mounted/usb \
  --rfsoc-counts-per-generator-volt 34438 \
  --adc-response-polarity -1 \
  --trigger-alignment-delay-us -0.0732421875 \
  --amplitude-vpp 0.100 \
  --offset-v 0 \
  --channel 1
```

The exporter preserves physical amplitude and stops on clipping. If it reports
the required voltage range is outside `[-Vpp/2,+Vpp/2]`, increase
`--amplitude-vpp`; do not use `--allow-clipping` for validation.

Verify the files copied to USB are the newly generated ones:

```bash
grep -E \
  'Channel amplitude|RFSoC counts per|ADC response polarity|Requested trigger|Applied circular|Clipped' \
  /path/to/mounted/usb/csi_event_strong_settings.txt
```

Required properties are polarity `-1`, the nonzero embedded delay, and zero
clipped points.

## 14. Configure trigger and event synchronization

Use an independent sync source. If rear Sync is derived from CH1, rotating the
CH1 waveform can rotate its sync by the same amount and leave trigger-relative
timing unchanged.

Validated connection:

```text
Siglent CH1 event waveform  -> RFSoC ADC_B
Siglent CH2 reference       -> selected rear Sync source
Siglent rear Sync/Aux       -> RFSoC PPS input
RFSoC ADC_D/C/A             -> 50-ohm terminations
```

On the SDG2042X:

1. Recall the new CH1 CSV from USB with CH1 output off.
2. Confirm TrueArb, 75 MSa/s, 100 kHz, requested Vpp, zero offset, and 50 ohm.
3. Configure CH2 at the same 100-kHz repetition rate as the independent timing reference.
4. Select CH2 as the rear Sync source and enable rear Sync.
5. Press `EqPhase` after both channels are configured.
6. Verify CH1 and Sync together on an oscilloscope.
7. Connect CH1 to ADC_B and Sync to PPS, then enable the outputs.

The accepted PPS is expected near sample 3,276 of the saved 16,384-sample
capture. The asynchronous edge can select either phase of the two-sample RFDC
word; training therefore includes phases 0 and 1.

## 15. Run the BDT on RFSoC4x2

After booting, program clocks as described in `VIVADO_2025_2_PORT.md`, then run
one event from the boot partition:

```bash
cd /run/media/BOOT-mmcblk0p1

./test_adc_word2 ./dummy_kernel_bdt_word2.xclbin \
  --wave wave_adc_b.txt
```

Expected output includes:

```text
External PPS trigger on PPS_TRIG_AXIS rising edge
Trigger word is near sample 3276 of 16384 per-channel samples
Sum gate disabled: every armed PPS candidate is accepted
BDT score is printed but does not select events
Frame 0 BDT score: <score> (raw <raw>)
```

`dummy BDT score` means the xclbin was built without `USE_CONIFER_BDT`.

Preserve every capture and log:

```bash
for i in 0 1 2 3 4 5 6; do
  ./test_adc_word2 ./dummy_kernel_bdt_word2.xclbin \
    --wave "wave_strong_${i}.txt" |
    tee "bdt_strong_${i}.log"
done
```

Each file has 16,384 rows and four columns in `ADC_D ADC_C ADC_B ADC_A` order.
Repeated captures of one generated waveform belong to one source-event group;
never split them across training and validation.

## 16. Validate the complete score chain

Follow [RFSOC_BDT_VALIDATION.md](RFSOC_BDT_VALIDATION.md) in this order:

1. Training validation: sklearn GBT against compiled Conifer on the held-out test set.
2. Ideal waveform validation: both RFDC phases scored with the deployed firmware.
3. Analog validation: captured ADC_B and four-channel sum aligned to the diagnostic target.
4. Bit-accurate validation: saved capture rescored with the exact deployed C++ firmware.
5. End-to-end classification: multiple distinct signal and background events.

The phase01 bench validation established:

- Final event timing: 0 or -1 RFSoC ADC sample from the diagnostic target.
- Strong event: seven of seven board scores positive, range about `+2.47` to `+3.86`.
- Offline C++ scorer: exact raw-score agreement with the board.
- Low-charge 6.521-PE event: negative even in both ideal phases, so it was an
  intrinsic model false negative rather than a firmware error.
- Strong-event analog residual: about 75 ADC counts RMS.
- Four-channel fitted intercept: about +53 ADC counts.

These results prove the deployed arithmetic and score path, but they do not
measure population efficiency. Efficiency and ROC measurements require many
distinct generated signal and background events.

## 17. Retraining with real capture effects

Native board captures are preferred because they include the RFSoC analog
response and noise/offset from all four inputs. Use
[RFSOC_BDT_DATASET.md](RFSOC_BDT_DATASET.md) to create an `int32` capture-based
dataset.

If augmenting fake data with repeated bench captures:

- Assign all replays of one underlying waveform one group ID.
- Keep source groups intact across train/validation/test.
- Collect terminated-channel background captures under the final gains,
  terminations, clocks, and DSA.
- Do not infer accuracy from repeated playback of one strong event.
- Recompute `norm_stats.npy` from the new training split only.
- Retrain, regenerate all five deployable files, rebuild the xclbin, and repeat
  the entire validation ladder.

## 18. Final reproducibility checklist

- [ ] PMT baseline and pulse libraries built from the intended DT5751 run.
- [ ] Signal distribution directory contains all three required ROOT files.
- [ ] Signal and background feature sidecars have identical scale and phases `[0,1]`.
- [ ] Group IDs do not cross train/validation/test splits.
- [ ] BDT uses 1,250 source bins and 250 selected Conifer inputs.
- [ ] Conifer precision is `ap_fixed<18,8>`.
- [ ] `top_feat_idx.npy`, `norm_stats.npy`, and firmware come from one run tag.
- [ ] RFSoC headers regenerated with start word 1,638 and window 3,072.
- [ ] HLS acquisition loop achieves `II=1` and Vivado timing is met.
- [ ] Host executable and xclbin are from the same build.
- [ ] Siglent CSV has no clipped points and uses independent CH2 Sync.
- [ ] Captured event alignment is 0 or -1 ADC sample.
- [ ] Offline C++ raw score equals the board raw score exactly.
- [ ] Both strong signal and background populations are tested before choosing a threshold.
