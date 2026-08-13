# RFSoC4x2 BDT score validation

This guide proves where a classification result originates. It separates the
trained model, ideal trigger phase, analog playback, FPGA feature extraction,
fixed-point Conifer evaluation, and population performance.

The required order is:

```text
training reference
  -> ideal phase 0/1 score
  -> Siglent/RFSoC waveform alignment
  -> exact saved-capture C++ score
  -> multi-event signal/background efficiency
```

Do not skip directly to a printed board score. A negative result from a single
low-charge event is not evidence of a firmware error.

## 1. Training-level validation

`csi_bdt.py` converts the 250-input sklearn GBT, not the 1,250-input XGBoost
reference, into Conifer. Record these comparisons from the training log:

```text
sklearn GBT test accuracy/AUC
Conifer HLS test accuracy/AUC
MAE(sklearn probability, Conifer probability)
correlation(sklearn probability, Conifer probability)
median Conifer/sklearn logit ratio
```

The signal decision is equivalent in the two domains:

```text
probability >= 0.5
logit >= 0
raw fixed-point score >= 0
```

Do not use the XGBoost probability as the expected deployed score. It is an
accuracy reference trained on all 1,250 features.

## 2. Build the exact saved-capture scorer

Run this on the FPGA workstation from the `rfsoc4x2` repository. It uses the
same selected source-word map, normalization, fixed-point types, and generated
trees as the integrated HLS kernel.

Create `score_rfsoc_capture.cpp`:

```cpp
#include <array>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <vector>

#include "ap_int.h"

typedef ap_int<20> sum_sample_t;
typedef ap_int<32> bdt_score_raw_t;

#define BDT_USE_NORM_CONFIG 1
#include "bdt_sum_trigger_conifer.h"

int main(int argc, char **argv) {
    if (argc < 2) {
        std::cerr << "usage: " << argv[0] << " capture.txt ...\n";
        return 2;
    }

    for (int arg = 1; arg < argc; ++arg) {
        std::ifstream input(argv[arg]);
        if (!input) {
            std::cerr << "cannot open " << argv[arg] << "\n";
            return 1;
        }

        std::vector<std::array<int, 4>> capture;
        std::array<int, 4> row;
        while (input >> row[0] >> row[1] >> row[2] >> row[3])
            capture.push_back(row);

        if (capture.size() != 16384) {
            std::cerr << argv[arg] << ": expected 16384 rows, got "
                      << capture.size() << "\n";
            return 1;
        }

        input_arr_t features;
        for (unsigned int i = 0; i < BDT_FEATURE_COUNT; ++i) {
            const unsigned int word = bdt_feature_source_word(i);
            long accumulator = 0;

            for (unsigned int lane = 0; lane < 2; ++lane)
                for (unsigned int channel = 0; channel < 4; ++channel)
                    accumulator += capture[2 * word + lane][channel];

            const long average = accumulator / 2;
            bdt_gather_feature(features, i, (sum_sample_t)average);
        }

        bool valid = false;
        bool real = false;
        bdt_score_raw_t raw = bdt_finalize_score(features, valid, real);
        const long raw_value = raw.to_int64();

        std::cout << argv[arg]
                  << ": raw=" << raw_value
                  << " score=" << std::fixed << std::setprecision(7)
                  << raw_value / 1024.0
                  << " valid=" << valid
                  << " real=" << real << "\n";
    }
}
```

Compile it with Vitis HLS headers and the currently deployed sources:

```bash
cd "$HOME/work/rfsoc4x2"
source /tools/Xilinx/Vitis/2025.2/settings64.sh

/usr/bin/g++ -O2 -std=c++14 -Wno-unknown-pragmas \
  -I"$XILINX_HLS/include" \
  -Isrc/vitis_adc_platform \
  -Icsi_bdt_prj_kv260/firmware \
  score_rfsoc_capture.cpp \
  -o score_rfsoc_capture
```

Recompile this helper after every model or normalization update.

## 3. Score the ideal waveform under both RFDC phases

Use `target_rfsoc_counts` from the matching exporter diagnostic. It is the
desired trigger-relative waveform. Do not use
`generator_phase_target_rfsoc_counts` for this test; that column includes the
embedded compensation applied to the Siglent samples.

```bash
test -s csi_event_strong_diagnostic.txt || {
  echo "missing csi_event_strong_diagnostic.txt"
  exit 1
}

/home/neutrino/anaconda3/bin/python - <<'PY'
import numpy as np
from scipy.signal import resample_poly

diagnostic = "csi_event_strong_diagnostic.txt"
table = np.genfromtxt(diagnostic, delimiter=",", names=True)
target = np.atleast_1d(table["target_rfsoc_counts"]).astype(np.float64)

divisor = np.gcd(len(target), 6144)
window = resample_poly(
    target,
    6144 // divisor,
    len(target) // divisor,
    window=("kaiser", 5.0),
    padtype="wrap",
)
window = np.clip(np.rint(window), -32768, 32767).astype(np.int16)

for phase in (0, 1):
    phased = np.zeros_like(window)
    if phase == 0:
        phased[:] = window
    else:
        phased[:-1] = window[1:]

    capture = np.zeros((16384, 4), dtype=np.int16)
    capture[3276:9420, 2] = phased  # ADC_B; other channels are zero
    path = f"wave_strong_ideal_phase{phase}.txt"
    np.savetxt(path, capture, fmt="%d")
    print("Wrote", path)
PY

./score_rfsoc_capture \
  wave_strong_ideal_phase0.txt \
  wave_strong_ideal_phase1.txt
```

Use new output names for every event. If the diagnostic load fails, stop; do
not score old files left from a previous attempt.

Interpretation:

| Ideal scores | Meaning |
|---|---|
| Both positive | Suitable strong event for end-to-end hardware validation |
| One positive, one negative | Model is sensitive to the two-sample trigger phase |
| Both negative | Intrinsic model false negative; do not use to diagnose firmware |

The previously tested 6.521-PE event was negative in both ideal phases. Its
hardware rejection was therefore expected from the trained model.

## 4. Validate Siglent/RFSoC timing, polarity, and gain

Copy the matching diagnostic and saved captures to the FPGA workstation, then
run the comparator:

```bash
for capture in wave_strong_*.txt; do
  base=${capture%.txt}
  /home/neutrino/anaconda3/bin/python \
    compare_siglent_rfsoc_capture.py \
    "$capture" \
    csi_event_strong_diagnostic.txt \
    --channel ADC_B \
    --trigger-source independent \
    --plot "${base}_alignment.png"
done | tee strong_alignment.log
```

For the CH2-independent Sync arrangement, accept timing when the best lag is
0 or -1 ADC sample. The phase01 strong-event captures showed the expected two
states:

```text
0 samples
-1 sample = -1.6276 ns
```

The comparator recommendations have these meanings:

- `--rfsoc-counts-per-generator-volt`: updated magnitude of the analog transfer.
- `--adc-response-polarity`: measured sign of the voltage-to-ADC response.
- `--trigger-alignment-delay-us`: incremental correction for the currently
  loaded diagnostic.

If an export already embeds `-0.0732421875 us` and the measured lag is zero,
the recommendation `-0` means retain the embedded delay. It does not mean
regenerate the waveform with zero total delay.

The final strong-event measurements were approximately:

```text
ADC_B correlation                 0.8135 +/- 0.0016
measured/expected scale           1.0307 +/- 0.0027
gain magnitude                    34438 +/- 90 counts/V
ADC_B intercept                   +36.6 counts
four-channel-sum intercept        +53.2 counts
waveform residual RMS             about 75 counts
```

These residuals quantify the analog/training-domain mismatch. They do not
invalidate the fixed-point scorer.

## 5. Prove board and offline scores are identical

Run the scorer on every preserved hardware capture:

```bash
./score_rfsoc_capture wave_strong_*.txt \
  | tee strong_offline_scores.log
```

Compare raw integers, not rounded decimal scores, with the board logs:

```bash
grep -h 'Frame 0 BDT score' bdt_strong_*.log
cat strong_offline_scores.log
```

Required result:

```text
offline raw == board raw
valid=1
real=1
```

Exact agreement proves all of the following simultaneously:

- captured four-channel samples were decoded correctly;
- the 250 generated source-word addresses match;
- two-lane four-channel averaging and truncation match;
- the scalar normalization constants match;
- `ap_fixed<18,8>` conversion matches;
- the deployed Conifer tree firmware matches;
- host metadata extraction and `/1024` decoding match.

An exact match does not prove that the training distribution accurately models
the analog waveform. That is a separate dataset question.

### 5.1 Optional Python/Conifer cross-check

The C++ helper above is the bit-accurate authority because it performs the
normalization with the same fixed-point intermediates as HLS. A Python check is
still useful for connecting a captured event back to the training pipeline.
Run it in the original training environment with the matching CsI checkout and
model artifacts:

```bash
export CSI_DIR=/path/to/MCBkg
export RFSOC4X2_DIR=$HOME/work/rfsoc4x2
export BDT_PRJ=/path/to/csi_bdt_prj_rfsoc_nominal_phase01
export ML_DIR=/path/to/ml_ready_rfsoc_nominal_phase01

python3 - <<'PY'
import os
import sys
import numpy as np
import conifer

sys.path.insert(0, os.environ["CSI_DIR"])
from prepare_rfsoc_ml_ready import fpga_bdt_features

capture = np.loadtxt(
    os.path.join(os.environ["RFSOC4X2_DIR"], "wave_strong_0.txt"),
    dtype=np.int16,
)
raw_1250 = fpga_bdt_features(capture)
indices = np.load(os.path.join(os.environ["BDT_PRJ"], "top_feat_idx.npy"))
mean, sigma = np.load(os.path.join(os.environ["ML_DIR"], "norm_stats.npy"))
selected = ((raw_1250.astype(np.float32) - np.float32(mean)) /
            (np.float32(sigma) + np.float32(1e-8)))[indices]

model = conifer.model.load_model(
    os.path.join(os.environ["BDT_PRJ"], "my_prj.json")
)
model.compile()
score = np.asarray(model.decision_function(selected[None, :])).reshape(-1)[0]
print("Python/Conifer score:", float(score))
PY
```

This uses the same Python feature function and training normalization as the
dataset. A rare difference at a tree threshold can occur because this path
normalizes with NumPy float32 before converting to `input_t`, whereas the RFSoC
kernel uses fixed-point normalization. Require exact board agreement from the
C++ scorer, and use Python to diagnose dataset/model provenance.

## 6. Understand repeated score states

Tree models are piecewise constant. Small noise or phase changes can cross a
tree threshold and produce one of several exactly repeated fixed-point scores.
Repeated raw integers are therefore normal.

Do not assume two score states are automatically RFDC phases 0 and 1. First
compare their waveform alignment. In the low-charge test, two measured scores
had the same best lag, and the ideal phase-1 score differed from the second
measured state. Analog/noise changes had moved additional selected features
across tree thresholds.

## 7. End-to-end acceptance test

A strong event passes the single-event bench test when:

- both ideal phase scores are positive;
- captured lag is 0 or -1 ADC sample;
- polarity matches the diagnostic;
- the waveform is not clipped;
- every board raw score exactly matches offline C++;
- every repeated board score remains above zero.

The validated strong event produced seven positive board scores from about
`+2.47` to `+3.86`. This proves the end-to-end signal path, but seven replays
of one waveform are one source event, not seven independent signal events.

## 8. Population validation and threshold choice

Generate many distinct signal events with different seeds and a background
sample with CH1 disabled or a background waveform loaded. Preserve every
underlying simulated-event ID and all of its replays as one group.

For each event, record:

```text
event ID and random seed
signal type, PE charge, hit count, and hit times
Siglent CSV/settings/diagnostic checksum
RFSoC capture and board raw score
offline raw score
best lag, scale, intercept, correlation, and residual RMS
truth label
```

Choose the final raw-score threshold from held-out event groups. Report signal
efficiency and background rejection with uncertainty. Do not tune a threshold
on the same repeated events used to demonstrate the hardware.

## 9. Failure diagnosis

| Observation | Likely cause | Action |
|---|---|---|
| `dummy BDT score` | xclbin built without real Conifer branch | Rebuild with `USE_CONIFER_BDT` |
| Offline raw differs from board raw | model/header/xclbin mismatch or capture decode error | Check hashes and rebuild scorer from deployed sources |
| Lag near 44 samples | old zero-delay CSV loaded | Recall the final delayed CSV and press `EqPhase` |
| Lag alternates 0/-1 | expected two-sample RFDC phase | Covered by phase `(0,1)` augmentation |
| Correlation is negative | polarity or wrong diagnostic | Check `adc-response-polarity` and file provenance |
| Exporter reports clipping | Vpp too small | Increase Vpp; do not allow clipping |
| Ideal score negative | model false negative | Select another event or evaluate efficiency statistically |
| Ideal positive, measured negative, exact offline match | analog/training-domain mismatch | Add real capture effects and retrain |
| Capture waits forever | no PPS or an enabled sum gate rejects candidates | Verify Sync/PPS and run with sum gate disabled |
