# VitalRadio hardware implementation — consolidated release

This is the complete offline code bundle: generalized input and target selection, version 2 strict and exploratory vital-sign estimates, and the latest respiration-first diagnostic. The earlier acquisition and diagnostic scripts are retained in `legacy/` for baseline comparisons. No ECG data or trial-specific rate values enter the algorithms. Do not delete existing experiment data or results. Back up the old hardware folder before merging or replacing it.

## Start here (PowerShell, repository root)

```powershell
$repo = (Get-Location).Path
$hw = "$repo/hardware_implementation"
$radar = "$repo/data/TinyRadTool"
python -m pip install -r "$hw/requirements_generalized.txt"
python "$hw/tests/smoke_test.py"
foreach ($i in 1..4) {
    python "$hw/breathing_first_pipeline.py" "$radar/1m_Run0$i.h5" --empty "$radar/Empty_Run0$i.h5" --out "$repo/results/breathing_first/run0$i"
}
```

The respiration-first diagnostic automatically selects a reflection, searches neighboring bins within half the sampled physical range resolution, limits abrupt phase increments, detrends phase, and fuses receiver spectra weighted by periodicity and stability. It reports candidates (not validated respiration rates). Inspect `respiration_summary.json`, `respiration_receivers.csv`, `respiration_range_candidates.csv`, and `respiration_diagnostic.png`. Missing or insufficient input can produce only the summary. No ECG is required.

For comparison, run the generalized v2 estimator:

```powershell
foreach ($i in 1..4) {
    python "$hw/vital_sign_pipeline.py" "$radar/1m_Run0$i.h5" --empty "$radar/Empty_Run0$i.h5" --out "$repo/results/generalized_v2/run0$i"
}
```

See `README_generalized.md` for the supported formats, CLI options and output details. For static magnitude-only H5 exports the algorithms cannot estimate vital signs; a strongest reflection is not a verified human target. Device-independent inputs require calibrated complex range samples and timestamps; other raw FMCW layouts need their own adapter. Empty-room files must match the setup and format. The current pipeline is single-target only. No respiratory harmonic cancellation has been integrated into the heart estimator.

## Test status

The consolidated active code was run on all four supplied 1 m raw recordings and their matching empty-room files, and passed the existing synthetic adapter smoke test. The respiration-first entry point also correctly reports unavailable on the supplied static `t1.h5` export. See `tests/consolidated_results.csv`. These are repeat runs of the development data, not independent validation. The older scripts in `legacy/` are preserved, not newly hardware-tested; their original README and requirements are in that folder. Hardware capture requires a separately installed compatible TinyRadTool and connected board. No recordings or ECG files are bundled.

Next: inspect respiratory diagnostic waveforms and spectra, collect independent breathing references, then investigate respiratory interference suppression before interpreting heartbeat estimates.
