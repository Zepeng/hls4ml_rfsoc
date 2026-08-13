# DT5751 Waveform Analysis Session Summary

## Data Source
- File: `DT5751.root`, tree `WaveDump`, branch `waveform_ch0`
- Up to 60,000 waveforms, 1 GS/s sampling (1 ns/sample), ~1000 samples/waveform

---

## Scripts Reviewed

### `build_pulse_library.py`
Extracts clean **single-PE pulse templates**:
- Amplitude cut: `4.5 ≤ amplitude < 7.0` ADC (peak of negative dip relative to baseline)
- Baseline from first 50 samples; amplitude = `baseline − min(wf[50:])`
- Aligns pulse to its minimum; extracts 10 pre + 1 + 45 post = 56 samples
- Saves `pulse_library.npy` shape `(N, 56)`

### `build_baseline_library.py`
Builds **pure-noise baseline templates**:
- Selects waveforms where `max|deviation| < 4.0` ADC (both signs)
- Stitches 10 consecutive noise waveforms into one 10×wf_len sample baseline
- Saves `baseline_library.npy` via memmap

---

## Script Developed: `plot_amplitude_integral.py`

### Configuration
| Parameter | Value | Meaning |
|---|---|---|
| `BASELINE_WINDOW` | 50 | Samples used for early baseline estimate |
| `INTEGRAL_START` | 650 | Integration window start |
| `INTEGRAL_STOP` | 820 | Integration window end |
| `LOCAL_BL_START` | 500 | Fallback baseline window start |
| `LOCAL_BL_STOP` | 640 | Fallback baseline window end |
| `BASELINE_STD_MAX` | 1.5 ADC | Std threshold; above → use local baseline |
| `AMP_LO` | 2.0 ADC | Below-threshold cut |

### Baseline Logic (`compute_amp_integral`)
```
early_baseline = mean(wf[0:50])
early_std      = std(wf[0:50])
local_baseline = mean(wf[500:640])   # just before signal window

if early_std > 1.5 ADC:
    baseline = local_baseline        # contaminated early window → use local
else:
    baseline = early_baseline

amplitude = max(baseline − wf[50:])
min_idx   = argmin(wf[50:]) + 50
integral  = sum(local_baseline − wf[650:820])   # always uses local BL
```

**Key insight**: Using the early baseline for amplitude but always using `local_baseline` for the integral reduces the ~9 ADC·sample offset in the background integral distribution. The fallback baseline guards against events where samples 0–50 are contaminated by a previous large pulse (early_std > 1.5 ADC in those events).

### Event Selection
**Signal events** (`waveforms` array after masking):
- `2.0 ≤ amplitude < 10.0` ADC
- `integral > −100` ADC·samples
- `min_idx ∈ [650, 820)` (pulse minimum inside integration window)

**Below-threshold events** (`below_cut_*` arrays):
- `amplitude < 2.0` ADC
- `integral > −100` ADC·samples
- No `min_idx` constraint (to avoid selection bias on the integral)

### Peak Detection (`find_pulse_peaks`)
Uses `scipy.signal.find_peaks` on `baseline − wf` (positive-flipped):
- `prominence ≥ 4.0 ADC` (absolute threshold, ~7× noise RMS)
- `distance ≥ 5` samples
- Returns peaks sorted by prominence descending
- **Primary peak** (★): highest prominence; **secondary peaks** (●): any others passing threshold

### Panel Layout (5×3 = 15 panels)

| Panel | Content |
|---|---|
| 1 | Amplitude histogram (log y), single-PE band lines |
| 2 | Integral histogram (log y): signal vs below-threshold + Gaussian fit |
| 3 | 2D amplitude vs integral (Blues colormap) |
| 4 | 20 sample waveforms with peak markers |
| 5 | 20 sample waveforms with `integral < 10` |
| 6 | Baseline RMS distribution (first 50 samples) |
| 7 | 20 single-peak waveforms aligned to minimum, zoomed 600–800 |
| 8 | Integral: panel-7 selection vs below-threshold |
| 9 | Signal & background templates (mean ± 1σ) |
| 10 | Optimal-filter vs raw integral + Gaussian fits |
| 11 | OF waveforms: below-threshold (blue histogram) |
| 12 | OF waveforms: orange `10 ≤ OF∫ ≤ 20` |
| 13 | OF waveforms: orange `30 ≤ OF∫ ≤ 50` |
| 14 | OF waveforms: raw `∫ > 100` (red tail) |
| 15 | OF bump waveforms: below-threshold with `OF∫ > μ+5σ` |

---

## Optimal Filter

### Template Construction (panel 9)
- **Signal template**: average of aligned single-peak waveforms (panel-7 selection, 151 samples centered on minimum)
- **Background template**: mean of `wf[50:200]` from same events (noise characterization)
- Noise PSD estimated from background windows via rfft

### Filter Formula
```
H(f) = S*(f) / N(f)          # optimal filter kernel
norm = Re[Σ_f |S(f)|² / N(f)]

For each waveform segment seg (aligned to min_idx):
  a_hat   = Re[Σ_f FFT(seg)(f) · H(f)] / norm
  OF∫     = a_hat × (−Σ sig_mean)        # scaled to ADC·samples
```

Sign convention: `sig_mean` is `wf − baseline` (negative at pulse), so `−Σ sig_mean > 0` gives positive OF integral.

### OF Performance
- Signal events: OF∫ histogram narrower than raw integral (better SNR)
- Background events (amp < 2.0): OF∫ distribution is Gaussian, μ ≈ 2 ADC·samples, σ ≈ 2 ADC·samples
- **OF bump**: events with `OF∫ > μ+5σ` are genuine sub-threshold PMT pulses the filter resolves below the amplitude cut

---

## Key Findings & Issues Resolved

1. **Baseline drift**: Raw integral of below-threshold events had μ ≈ −9 ADC·samples instead of 0, caused by ~0.05 ADC drift between samples 0–50 and 650–820. Partially mitigated by using `local_baseline = mean(wf[500:640])` for all integrals.

2. **Selection bias**: Original below-threshold selection required `min_idx ∈ [650, 820)`, which biased the integral negative by preferentially selecting events with a downward fluctuation in that window. Fixed by removing this cut for below-threshold events.

3. **Contaminated early baseline**: Some events have `early_std > 1.5 ADC` because samples 0–50 contain the decaying tail of a large previous pulse. These events passed the amplitude cut spuriously. Fixed by falling back to `local_baseline` for amplitude computation when `early_std > BASELINE_STD_MAX`.

4. **OF bump events**: Below-threshold events with `OF∫ > μ+5σ` (≈ 18–20 ADC·samples) are real sub-threshold PMT pulses that the matched filter detects despite peak amplitude < 2 ADC.

---

## Usage
```bash
cd CsI/
python plot_amplitude_integral.py --root-file DT5751.root
python plot_amplitude_integral.py --root-file DT5751.root --max-events 30000 --seed 7
```
Output: `amplitude_integral.png` (5×3 panel figure, 21×35 inches at 150 dpi)
