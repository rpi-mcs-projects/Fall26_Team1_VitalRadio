# Generalized FMCW hardware implementation (offline)

Additive update: copy `vital_sign_pipeline.py` and the `generalized/` directory into the existing `hardware_implementation/` folder. Preserve all earlier experiments and scripts. Run from the project root with Python 3.10+; dependencies: `numpy scipy h5py matplotlib` (install with `python -m pip install -r hardware_implementation/requirements_generalized.txt` if necessary).

## Usage (PowerShell)

```powershell
python hardware_implementation/vital_sign_pipeline.py data/TinyRadTool/1m_Run01.h5 --empty data/TinyRadTool/Empty_Run01.h5 --out results/generalized/run01
python hardware_implementation/vital_sign_pipeline.py "data/2m new/t1.h5" --out results/generalized/2m_t1
```

`--empty` is optional, but must have matching format, calibration/configuration, RX layout and range grid. Matching metadata is necessary, not sufficient: the user must ensure unchanged setup. The static export cannot use a raw empty capture because raw FFT power and exported dBV are not calibrated to the same scale. Optional `--range-min` and `--range-max` restrict the search in meters if the experiment has a known search region. By default search 0.5 m to the end of the recorded range axis; no participant distance or range bin is hardcoded. For static range exports, unrestricted selection may identify a room reflector rather than the participant. For the 2 m experiment, use `--range-min 1.5 --range-max 2.5` to inspect that local range, not to claim automatic human identification.

## Supported adapters

- TinyRadTool raw H5: `If` flattened channel-major real ADC frames, `Tim` in seconds, `BrdCfg/{N,fs,FreqStrt,FreqStop,TimUp}`. Removes the first slot (TinyRad frame counter); RX count is inferred from the flattened width. Assumes one coherent chirp configuration and stable RX ordering. Other TinyRad capture modes may require a new adapter.
- TinyRad range graph H5: `Export` alternating range (m), magnitude (dBV) rows, same grid per trace. Range-only; returns unavailable vital signs. No phase reconstruction.
- Device-independent complex range H5 or NPZ: `time_s` (1D seconds), `range_m` (1D meters), `range_iq` (complex array, shape `[frames, range_bins, receivers]`). The adapter expects coherent slow-time data after the device-specific range FFT/calibration. No arbitrary raw H5 format can be decoded without knowing its layout and metadata. Other devices/public datasets require an adapter to this common representation. Single RX inputs return per-channel diagnostics but cannot pass the multi-RX gate.

## Method and settings

Metadata-based range FFT (Hann, ADC DC removal, 8x next-power-of-two zero padding); combined RX power ratio with a compatible background, otherwise dynamic complex power for raw data or strongest static power for exports. One reflection candidate only. The selected peak may be clutter, not chest motion. FFT bin spacing is not physical resolution. Longest continuous segment based on 3x median timestamp interval; unwrap phase and resample uniformly within the segment. Native phase-velocity outliers are flagged above max(6 robust MAD sigma, 0.3 rad / median dt). This is an exploratory heuristic, not a motion sensor.

Breathing: 6–30 breaths/min, 30 s windows, 5 s step, agreement spread <=3 breaths/min. Heart: 40–200 beats/min, 10 s windows, 5 s step, agreement spread <=6 beats/min. Detrended Hann FFT, strongest in-band local maximum, three positive-bin IFFT and phase regression. At least ceil(75% of RX), minimum 2, must agree, with zero phase-jump flags for each contributing RX. Report median of retained windows; consensus-only is diagnostic. All rates are unvalidated candidates. The gates can reject clean signals or accept common interference. No ECG input, no participant-specific tuning, no automatic respiratory harmonic cancellation, no multi-person separation. The settings have been developed using previous data, not independently validated. Do not treat physiological plausibility as ground truth. Overlapping windows are not independent.

## Output

`summary.json`: adapter, configuration, range candidate, timing, each rate/status, acceptance counts and reason for missing estimates; `range_selection.png`; `breathing_windows.csv/png`, `heart_windows.csv/png` when enough raw data are present. Use a new output directory per recording to avoid mixing old and new outputs. ECG alignment/validation is a separate task; no reference data are read here.

## Testing

Tested on four uploaded TinyRad raw recordings with their respective raw empty-room files, four uploaded magnitude-only exports, and a synthetic complex range NPZ with three RX, target 2.5 m, 25 Hz frame rate, injected 15 breaths/min and 75 beats/min. See `tests/test_results.csv` and run `python hardware_implementation/tests/smoke_test.py` from the repository root. The synthetic test checks plumbing, not real-world accuracy. No independent real-world validation yet. Existing raw trials produce no strict breathing candidates, and only Trial 1 produces a strict HR candidate (104.61 BPM); this is intentionally not replaced with a less reliable number.

## Version 2: exploratory numerical candidates

The strict estimator and all quality gates are unchanged. In addition, for each vital-sign band, a separate candidate is obtained from a bandpass-filtered full continuous segment for each RX. Receivers are ranked by the product of the full-segment spectral concentration (within one native FFT bin of the strongest in-band peak), fraction of that receiver's window peaks within the existing agreement tolerance, and one minus phase-jump fraction. The highest nonzero score is reported as `exploratory_candidate` with `exploratory_status=LOW_CONFIDENCE_UNVALIDATED`; this is not a calibrated confidence score. Zero padding interpolates the FFT grid, not physical resolution. The result may be interference or a breathing harmonic. The strict `estimate_bpm` remains null when the gate fails. These two outputs are independent and can disagree substantially. No ECG is used and no static export gets a numerical vital-sign candidate. See `tests/radar_candidate_results.csv` for actual raw trial results. Tests show the synthetic inputs still work but the real heartbeat accuracy problem is unresolved. Use a fresh results directory to retain the prior results.
