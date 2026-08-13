# RFSoC4x2-matched BDT dataset from native captures

For the complete library-to-board workflow, deployment artifact list, Vitis
2025.2 build, Siglent setup, and bit-accurate score checks, start with
[END_TO_END_RFSOC_BDT.md](END_TO_END_RFSOC_BDT.md). This document is the
specialized native-capture dataset path.

This document describes the preferred native-board-capture path. If RFSoC data
cannot be acquired and the deployment uses one active channel, use the
measurement-driven fake-data path in
[RFSOC_FAKE_DATASET.md](RFSOC_FAKE_DATASET.md).

The deployed RFSoC4x2 BDT sees a different waveform from the original CsI
simulation pipeline. The original `waveforms_*.py` scripts make one
10,000-sample channel and average every eight samples. The acquisition kernel
instead uses native four-channel RFDC captures.

For each event, the FPGA uses:

- 16,384 signed 16-bit samples per channel at 614.4 MS/s;
- channel order `ADC_D, ADC_C, ADC_B, ADC_A`;
- a PPS-aligned capture with the accepted PPS at RFDC word 1,638;
- a 10 us window of 3,072 two-sample words beginning at that PPS word;
- the signed sum of all four channels;
- an integer average of each two-sample word, truncated toward zero; and
- 1,250 samples chosen at the centers of uniformly spaced model bins.

`prepare_rfsoc_ml_ready.py` reproduces this logic and saves raw `int32`
features. `int32` is required because summing four signed 16-bit channels can
exceed the `int16` range. The global z-score is calculated from the training
split only and saved in `norm_stats.npy`.

## 1. Capture labeled board data

Run the receiver on the workstation before starting the board sender. Do not
pass `--word-lane`; the dataset builder needs both samples in each RFDC word.

Background run:

```bash
cd /Users/zepengli/work/COHERENT/rfsoc4x2
python3 src/vitis_adc_platform/receive_wave_stream.py \
  --mode tcp --bind 0.0.0.0 --port 5000 --frames 1000 \
  --save-dir /data/csi_rfsoc/background --save-npy
```

On the RFSoC4x2 board:

```bash
./test_adc_word2 dummy_kernel_bdt_word2.xclbin \
  --tcp WORKSTATION_IP 5000 --frames 1000 --rate 1000 --no-wave
```

Repeat into a different directory for known signal events:

```bash
python3 src/vitis_adc_platform/receive_wave_stream.py \
  --mode tcp --bind 0.0.0.0 --port 5000 --frames 1000 \
  --save-dir /data/csi_rfsoc/signal --save-npy
```

Use the same RFDC configuration, cabling, channel gains, offsets, termination,
and trigger timing that will be used during inference. Labels are assigned by
the capture condition: every file passed with `--background` gets label 0 and
every file passed with `--signal` gets label 1. The signal source must be
aligned to PPS in the same way as the intended data-taking signal.

Each saved file must have shape `(16384, 4)` and signed integer values. The
script rejects half-rate `(8192, 4)` files produced using `--word-lane`.

## 2. Generate the NumPy splits

From the CsI directory:

```bash
python3 prepare_rfsoc_ml_ready.py \
  --background /data/csi_rfsoc/background \
  --signal /data/csi_rfsoc/signal \
  --out-dir ml_ready_rfsoc
```

The output is:

```text
ml_ready_rfsoc/
  X_train.npy, X_val.npy, X_test.npy       int32, shape (N, 1250)
  y_train.npy, y_val.npy, y_test.npy       int8
  norm_stats.npy                           float32 [mean, sigma]
  source_word_map.npy                      int32, shape (1250,)
  sources_train.csv, sources_val.csv,
  sources_test.csv                         input provenance and labels
  rfsoc_preprocessing.json                 acquisition/preprocessing metadata
```

A CSV manifest can be used instead of class directories. It must contain
`path,label` columns and may contain `frame_index` for a stacked
`(N, 16384, 4)` NumPy file.

## 3. Retrain the BDT

`csi_bdt.py` now accepts dataset and output directories through environment
variables. Its default Conifer precision is `ap_fixed<18,8>`, matching the
integrated RFSoC kernel and the host's 10-fractional-bit score decoder.

```bash
CSI_ML_DIR=ml_ready_rfsoc \
CSI_BDT_OUTPUT_DIR=csi_bdt_prj_rfsoc \
python3 csi_bdt.py
```

Do not deploy firmware trained with the old `norm_stats.npy`. The model,
selected feature indices, and normalization constants must all come from the
same training run.

## 4. Regenerate the RFSoC headers

Run the RFSoC project's exporter with the new feature indices and
normalization statistics:

```bash
cd /Users/zepengli/work/COHERENT/rfsoc4x2
python3 src/vitis_adc_platform/export_bdt_headers.py \
  --top-feat-idx \
    /Users/zepengli/work/COHERENT/CsI/hls4ml/CsI/csi_bdt_prj_rfsoc/top_feat_idx.npy \
  --norm-stats \
    /Users/zepengli/work/COHERENT/CsI/hls4ml/CsI/ml_ready_rfsoc/norm_stats.npy \
  --capture-words 8192 \
  --source-bins 1250 \
  --source-start-word 1638 \
  --source-window-words 3072 \
  --output-dir src/vitis_adc_platform
```

The current exporter supports `--source-start-word` and
`--source-window-words`. If a workstation rejects those arguments, update its
`export_bdt_headers.py` from the matching RFSoC4x2 checkout before generating
headers; do not fall back to a full-capture map.

Also replace the integrated Conifer firmware (`BDT.h`, `BDT.cpp`, and
`parameters.h`) with the files from the same `csi_bdt_prj_rfsoc/firmware/`
run, then rebuild and redeploy the BDT-linked xclbin. Verify that the board
prints `BDT score`, not `dummy BDT score`.

Before interpreting classification quality, compare a saved real capture
offline and on the board. The offline input must be generated by
`fpga_bdt_features()` and normalized using the new `norm_stats.npy`; the board
must use the regenerated headers and the matching Conifer firmware.

The exact C++ scorer and acceptance criteria are documented in
[RFSOC_BDT_VALIDATION.md](RFSOC_BDT_VALIDATION.md).
