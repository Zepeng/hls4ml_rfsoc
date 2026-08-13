# Measurement-driven fake data for one RFSoC4x2 channel

For the complete command sequence from PMT libraries through RFSoC deployment
and board-score validation, start with
[END_TO_END_RFSOC_BDT.md](END_TO_END_RFSOC_BDT.md). This document explains the
fake-data model and its limitations in more detail.

This is the dataset path to use when native RFSoC captures are unavailable.
It retains the measured DT5751 baseline noise and single-photoelectron pulse
templates, while changing the last preprocessing stage to match the RFSoC4x2
BDT input.

## What the existing simulation does

The fake waveform is not generated from an analytic pulse alone:

1. `build_baseline_library.py` reads `DT5751.root`, tree `WaveDump`, branch
   `waveform_ch0`. It selects noise-only events, subtracts their means, and
   stitches ten measured traces into 10,000-sample baseline traces.
2. `build_pulse_library.py` reads the same branch, selects negative-going
   4.5--7 ADC-count single-PE pulses, and saves 56-sample templates around each
   pulse minimum.
3. `waveforms_bkg.py` reads MC background `PeakQ` and `PeakStart` lists. It
   draws a measured baseline and a random measured pulse template for every
   hit. Each template is normalized to a minimum of -1 and scaled by
   `PeakQ * CSI_PULSE_SCALE` (default 6 DT5751 counts/PE).
4. `waveforms_sig.py` does the same after injecting signal hits sampled from
   the energy, charge/PSD/width, and scintillation-time ROOT distributions.

The old scripts then averaged every eight 1 GS/s samples. That happened to
produce 1,250 values but did not reproduce RFSoC sampling or FPGA arithmetic.

## RFSoC conversion now applied

For every 10,000-sample, 10 us fake trace, `rfsoc_fake_preprocessing.py` now:

1. resamples 1 GS/s to 614.4 MS/s with the exact rational ratio 384/625,
   producing 6,144 samples;
2. enumerates the possible trigger phases within the current two-sample RFDC
   word: offsets 0 and 1 RFSoC sample (0 and 1.628 ns);
3. converts DT5751 counts to RFSoC counts using
   `round(polarity * adc_scale * sample + adc_offset)`, then clips to signed
   16-bit ADC range;
4. treats this as the only channel containing the simulated event, with the
   other three channel contributions set to zero in the offline approximation;
5. groups the 6,144 samples into 3,072 two-sample RFDC words;
6. selects source word
   `floor((2*i+1)*3072/(2*1250))` for BDT bin `i`; and
7. averages the selected word's two samples using integer truncation toward
   zero, exactly as the HLS kernel does.

Each underlying simulated waveform produces two saved rows, one for each
trigger phase. Both rows retain the same source-event group ID so they always
remain together in train, validation, or test. The saved feature arrays are
`int16` with shape `(N, 1250)`. A one-channel average cannot exceed the signed
16-bit range.

Unit tests embed the converted active channel into a native `(16384, 4)` frame
and verify that `prepare_rfsoc_ml_ready.fpga_bdt_features()` produces exactly
the same 1,250 values.

## One simulated waveform and the four-channel FPGA sum

The integrated acquisition kernel inspected in the RFSoC4x2 project currently
sums `ADC_D + ADC_C + ADC_B + ADC_A`. Keep that behavior. For the bench test,
load one simulated event into the function generator and connect it to the
named ADC channel. Terminate the other three ADC inputs.

The physical FPGA input is then:

```text
simulated event channel + terminated channel 1 + terminated channel 2 + terminated channel 3
```

Thus the terminated-channel noise and offsets are included automatically in
the real four-channel sum. The offline fake-data conversion has no RFSoC
measurement from which to reproduce those three contributions, so it
approximates them as zero. `RFSOC_ACTIVE_CHANNEL` defaults to `ADC_D`; it is
recorded in metadata but does not change the one-channel waveform arithmetic.

## Generate one event for the function generator

Do not use a `(N, 1250)` BDT feature array as an analog waveform. Those values
have already undergone RFSoC word averaging and feature selection; playing
them into the board would apply that preprocessing a second time.

Generate one raw event directly:

```bash
python3 generate_single_simulated_event.py \
  --background-root MCBkg5000_10stats_0.root \
  --distribution-dir /path/to/PeakDis_Sig \
  --baseline-library baseline_library.npy \
  --pulse-library pulse_library.npy \
  --output-prefix simulated_event_raw \
  --seed 42
```

This combines the signal charge/timing method in `waveform_sig_v2.py` with the
measured baseline and measured SPE templates in `waveforms_bkg_v4.py`. It
writes:

```text
simulated_event_raw.npy   int16, shape (10000,), 1 GS/s time-domain samples
simulated_event_raw.csv   time_ns and DT5751-domain ADC counts
simulated_event_raw.json  event choices, hit list, sources, and random seed
```

The `.npy` and `.csv` are saved before RFSoC resampling, pair averaging, or BDT
feature selection.

Convert that raw waveform to a USB-loadable Siglent SDG2X CSV with the nominal
calibration:

```bash
python3 export_siglent_raw_waveform.py \
  simulated_event_raw.npy \
  --output-prefix siglent_simulated_event
```

For the SDG2042X, the default TrueArb point rate is **75 MSa/s**, its maximum
user-defined point-by-point rate. The 10,000-point, 1 GS/s input is therefore
anti-aliased and resampled to 750 points while retaining its 10 us duration.
The other defaults are 20 mVpp, zero offset, 90.52734375 RFSoC counts per
DT5751 count, and 92,700 RFSoC counts per generator volt. Configure the Siglent
output load as **50 ohm** and the RFSoC DSA as **0 dB**. This maps one DT5751
count to 1/1024 V at the generator. For the checked event range of -8 to +2
counts, the requested output is -7.8125 to +1.953125 mV and the expected driven
RFSoC channel range is approximately -724 to +181 counts.

This writes an SDG2X-format `.csv` waveform, a `_diagnostic.txt`, and a
`_settings.txt` file, and fails on clipping by default. Only the waveform has a
`.csv` extension so the SDG does not mistake the diagnostic table for a data
file. The nominal values
assume a 1 Vpp, 10-bit DT5751 range and do not model cable or RFSoC4x2 balun
loss. Override the command-line values after a measured calibration becomes
available. The exporter never silently normalizes peaks, because that would
destroy the signal amplitude distribution used by the BDT.

To write the package directly to a mounted USB stick:

```bash
python3 export_siglent_raw_waveform.py \
  simulated_event_raw.npy \
  --output-prefix siglent_simulated_event \
  --usb-dir /path/to/mounted/usb \
  --channel 1
```

The SDG2042X recalls external waveform data from `.csv` or `.dat`, not the raw
`.bin` used by remote transfers. On the instrument, select **Store/Recall →
File Type → Data → USB Device (0:)**, select `siglent_simulated_event.csv`, and
press **Recall**. Then verify TrueArb, 75 MSa/s, 100 kHz, 20 mVpp, zero offset,
and 50-ohm load before enabling the output. For trigger-relative waveform
calibration, use CH2 as an independent rear-Sync source, press `EqPhase` after
both channels are configured, connect CH1 to the driven ADC, and connect rear
Sync/Aux to the RFSoC PPS input. A CH1-derived Sync can move with a circularly
shifted CH1 waveform and cancel the intended trigger-relative correction.

## Bench-calibrated SDG2042X export

The phase01 bench setup used CH1 into ADC_B, CH2 as the independent Sync/PPS
source, 50-ohm loading, RFSoC DSA 0 dB, and a retained trigger-alignment delay
of `-0.0732421875 us`. The latest strong-event captures measured approximately
34,438 RFSoC counts per generator volt:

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

Vpp is an event-dependent output range. Increase it if the exporter reports
that the required range does not fit; never enable clipping for BDT validation.
After capture, a comparator recommendation near zero is the remaining
incremental correction, not an instruction to remove the embedded delay.

Use [RFSOC_BDT_VALIDATION.md](RFSOC_BDT_VALIDATION.md) to generate ideal phase
captures, align physical captures, and prove exact raw-score agreement.

## Nominal calibration used without RFSoC data

The timing and integer operations can be matched exactly without the board.
The analog/ADC mapping cannot. Set these variables for the deployed chain:

```bash
export RFSOC_ADC_SCALE=90.52734375  # nominal RFSoC counts per DT5751 count
export RFSOC_ADC_OFFSET=0.0      # signed RFSoC baseline offset in counts
export RFSOC_POLARITY=1          # +1 keeps negative-going pulses; use -1 to invert
export RFSOC_ACTIVE_CHANNEL=ADC_D
export RFSOC_TRIGGER_PHASE_SAMPLES=all  # current word: enumerate phases 0 and 1
```

The scale is nominal, not measured calibration. It assumes a 1 Vpp DT5751
range, 92,700 RFSoC counts per generator volt, 50-ohm generator loading, and
RFSoC DSA = 0 dB. Include a nonzero offset only if the deployed FPGA also
receives that offset. The best available cross-check is to inject a known
voltage or pulse and compare expected signed RFSoC counts with captured values.

`CSI_PULSE_SCALE` is a separate parameter: it is the peak amplitude of one PE
in the DT5751 waveform domain before conversion. Its default is 6 counts/PE.

## Known limitations in the signal model

Reading the current scripts also exposes physics-model choices that are not
fixed by matching the ADC path:

- The batch `waveforms_sig.py` and dedicated single-event generator both sample
  the type-specific `T_v_*_H` histogram and add a 2,000 ns offset, matching the
  attached `waveform_sig_v2.py`. Set `CSI_SIGNAL_TIME_OFFSET_NS` to override the
  batch offset only when the data-taking timing changes.
- The PSD coordinate sampled from `QvsPSDvsWidth_10` is not used to construct
  the waveform.
- The sampled peak width controls hit merging but does not stretch or select
  the measured pulse template.
- Every measured pulse template is normalized to a minimum of -1, so its
  measured amplitude variation is discarded and replaced by
  `PeakQ * CSI_PULSE_SCALE`.
- Background generation uses four MC files and six overlapping windows, while
  signal generation uses one background file and its first 10 us window.

These choices may affect classification performance even after FPGA arithmetic
matches. They should only be changed after confirming the units and intended
meaning of the ROOT histograms; the required ROOT data is not present in this
workspace for that validation.

## Generate the data

Run from the `CsI` directory. First build the measured libraries:

```bash
python3 build_baseline_library.py \
  --root-file /path/to/DT5751.root \
  --save-file baseline_library.npy

python3 build_pulse_library.py \
  --root-file /path/to/DT5751.root \
  --save-file pulse_library.npy
```

Point the generators at the MC and distribution files. Multiple background
files are separated with `:` on macOS/Linux:

```bash
export CSI_BKG_ROOT_FILES=/path/a.root:/path/b.root:/path/c.root:/path/d.root
export CSI_SIG_BKG_ROOT=/path/a.root
export CSI_SIGNAL_DIST_DIR=/path/to/PeakDis_Sig

python3 waveforms_bkg.py
python3 waveforms_sig.py
```

`RFSOC_TRIGGER_PHASE_SAMPLES=all` is the default. For the checked-in RFSoC
two-sample-word design it means `0,1`, doubling both output datasets. Use `0`
only for a diagnostic dataset with trigger uncertainty disabled. Do not use
`0,1` for an older eight-sample-word FPGA image without first updating
`SAMPLES_PER_WORD` to match that image.

Outputs:

```text
waveforms_bkg_rfsoc.npy       int16 (N_bkg, 1250), label 0
groups_bkg_rfsoc.npy          int64 (N_bkg,)
waveforms_bkg_rfsoc.json      preprocessing/calibration record

waveforms_sig_rfsoc.npy       int16 (N_sig, 1250)
labels_sig_rfsoc.npy          int8  (N_sig,)
groups_sig_rfsoc.npy          int64 (N_sig,)
waveforms_sig_rfsoc.json      preprocessing/calibration record
```

The group arrays identify the original MC event. They prevent overlapping
background windows and the two trigger-phase copies of the same event from
leaking across train, validation, and test sets. In each feature file, the rows
for one base waveform are written consecutively in phase order `0,1`.

Create the splits and training-only normalization:

```bash
python3 prepare_ml_ready.py
```

This writes `ml_ready_rfsoc_fake/` containing `X_*`, `y_*`, `groups_*`,
`norm_stats.npy`, and `dataset_preprocessing.json`. Then train the BDT from that
directory:

```bash
CSI_BDT_OUTPUT_DIR=csi_bdt_prj_rfsoc_fake \
CSI_BDT_SYNTHESIZE=0 \
python3 csi_bdt.py
```

`csi_bdt.py` now defaults to `ml_ready_rfsoc_fake`; `CSI_ML_DIR` can still
override it. The command above retrains and evaluates the classifier without a
full Vivado synthesis. After the validation/test metrics are accepted, repeat
with `CSI_BDT_SYNTHESIZE=1` for synthesis. The model, `top_feat_idx.npy`,
normalization constants, generated Conifer firmware, and RFSoC headers must all
come from this same run.

Before training, verify the two feature sidecars contain the same nominal
calibration and trigger phases:

```bash
python3 - <<'PY'
import json
for name in ("waveforms_bkg_rfsoc.json", "waveforms_sig_rfsoc.json"):
    d = json.load(open(name))
    print(name,
          d["adc_scale_rfsoc_counts_per_dt5751_count"],
          d["trigger_phase_samples"],
          d["trigger_phase_ns"])
PY
```

The expected output is scale `90.52734375`, phases `[0, 1]`, and phase times
approximately `[0.0, 1.6276]` ns for both files.

If "network" refers to the Conv1D/QKeras model rather than the deployed BDT,
the same split directory can train it:

```bash
CSI_ML_DIR=ml_ready_rfsoc_fake \
CSI_CNN_SYNTHESIZE=0 \
python3 coherent_csi.py
```

For the current RFSoC acquisition kernel, retrain and deploy `csi_bdt.py`; the
CNN command is an optional comparison and does not replace the BDT firmware.
