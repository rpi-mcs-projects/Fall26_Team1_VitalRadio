# VitalRadio on a Commercial 24 GHz FMCW Radar

**Contactless Breathing and Heart-Rate Monitoring with Harmonic-Consistency Tracking**

ECSE 6560 – Modern Communication Systems | Fall 2026  
Rensselaer Polytechnic Institute (RPI)  
Thilini Giddawa Gedara and Vindula Samaranayake

## 1. Project Overview

This project reproduces and adapts the core phase-sensing principle of [Vital-Radio (CHI 2015)](https://doi.org/10.1145/2702123.2702200) using the commercial Analog Devices **EV-TINYRAD24G** FMCW radar. The system estimates breathing rate (BR) and heart rate (HR) from small chest movements without attaching sensors to the subject for radar estimation.

Unlike the original Vital-Radio, which used a custom radio with 1.79 GHz bandwidth and approximately 8 cm range resolution, our radar uses only 230 MHz bandwidth and approximately 65 cm range resolution. This makes target isolation and heartbeat detection more challenging in the presence of clutter and breathing harmonics.

**Project status:** Mathematical modeling, Python simulation, public dataset evaluation, and single-subject hardware experiments at 1–5 m have been completed. At 1 m, the radar achieved a heart-rate mean absolute error (MAE) of **1.69 BPM** and median accuracy of **98.6%** against independent EKG measurements. Breathing peaks were detected at all tested distances, but breathing accuracy was not independently validated.

## 2. Main Contributions

- Implementation of the FMCW signal-processing chain, including simulation, range processing, phase extraction and vital-sign estimation.
- Multi-person range–angle localization using MVDR (Capon) beamforming on a public 60 GHz radar dataset.
- Differential target selection on commercial 24 GHz radar using empty-room and person-present recordings to select both a range bin and receive antenna.
- A harmonic-consistency heart-rate estimator that uses agreement between higher cardiac harmonics and temporal tracking instead of conventional strongest-peak detection.
- Experimental evaluation using 20 radar recordings at distances of 1–5 m, including four runs at 1 m compared against independent Vernier EKG measurements.

The harmonic-based approach is adapted to address the hardware constraints of our commercial 24 GHz FMCW radar and improve heart-rate estimation in the presence of breathing harmonics.

## 3. System Model and Processing Pipeline

An FMCW radar transmits a linear chirp. The reflected signal is mixed with the transmitted signal to obtain a beat frequency, which encodes target range:

- Chirp slope: `S = B / Tc`
- Beat frequency: `fb = 2 * S * R / c`
- Target range: `R = c * fb / (2 * S)`
- Physical range resolution: `ΔR = c / (2 * B)`

For a person at nominal range `R0`, chest displacement contains breathing and heartbeat components:

```text
x(t) = AB cos(2π fB t) + AH cos(2π fH t)
R(t) = R0 + x(t)
φ(t) = 4π R(t) / λ
Δx = λ Δφ / (4π)
BR = 60 fB                 (breaths/min)
HR = 60 fH                 (beats/min)
```

A typical simulation uses breathing displacement of 2 mm and heartbeat displacement of 0.2 mm. The weaker cardiac motion is particularly susceptible to clutter, noise and breathing harmonics.

```mermaid
flowchart TD
    A[Raw TinyRad HDF5 recording] --> B[Reshape IF data and remove metadata sample]
    B --> C[DC removal, Hann window, range FFT]
    C --> D[Select range bin and RX channel]
    E[Empty-room recording] --> D
    D --> F[Complex slow-time signal]
    F --> G[Phase unwrap, gap handling, detrend and resample]
    G --> H[Breathing band-pass filter]
    G --> I[High-harmonic FFT and heart-candidate band]
    H --> J[Welch PSD and robust window median]
    I --> K[Harmonic consistency and temporal tracking]
    J --> L[Breathing rate]
    K --> M[Heart rate]
    M --> N[Post-estimation evaluation]
    O[Independent EKG reference] --> N
```

The EKG is **not an input to the radar estimator**. It is used only for evaluation after estimating heart rate.

## 4. Repository Structure

```text
Fall26_Team1_VitalRadio/
├── Simulation/                      # Mathematical models and simulations
│   ├── fmcw_transmitter.py
│   ├── received_signal.py
│   ├── beat_signal.py
│   ├── range_fft.py
│   ├── chest_motion.py
│   ├── phase_from_chest_motion.py
│   ├── vital_sign_fft.py
│   ├── noise_analysis.py
│   ├── static_clutter.py
│   ├── clutter_removal.py
│   ├── vital_sign_filtering.py
│   └── body_motion.py
├── dataset_evaluation/              # Public 60 GHz multi-person dataset
│   ├── data.zip
│   ├── scripts/
│   └── results/
├── hardware_implementation/         # TinyRad processing and experiments
│   ├── select_target_h5.py          # Final pipeline: target localization
│   ├── filter_vital_signs_h5.py     # Final pipeline: phase and filtering
│   ├── estimate_breathing_filtered.py
│   ├── estimate_heart_filtered.py
│   └── ...                         # Earlier acquisition/diagnostic methods
├── ground_truth/
│   └── ground_truth_estimation.py   # Vernier EKG reference analysis
├── data/
│   ├── 1m/                         # Four EKG CSV exports and plots
│   ├── 2m new/                     # Final 1–5 m and empty-room H5 captures
│   └── TinyRadTool/                 # Earlier 1 m and empty-room captures
├── results/                        # Saved experimental and diagnostic outputs
├── requirements.txt                 # Reproduction environment
├── reproduce_results.py             # Batch analysis and report-style figures
└── README.md
```

For reproducing the final report, use the four scripts in `hardware_implementation/` listed above. Earlier acquisition, harmonic and motion scripts in `hardware_implementation/` are development experiments. The alternate hardware archive and old smoke tests are not needed for the final workflow. The tree above lists the main reproducibility files, not every file.

## 5. Installation

Python 3 with NumPy, SciPy, Matplotlib, h5py and pandas is required for the workflows described below. PyUSB is additionally used by the earlier direct-USB acquisition utilities.

```bash
git clone https://github.com/rpi-mcs-projects/Fall26_Team1_VitalRadio.git
cd Fall26_Team1_VitalRadio
python -m venv .venv
```

Activate the environment on Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Or on Linux/macOS:

```bash
source .venv/bin/activate
```

Install the dependencies:

```bash
python -m pip install -r requirements.txt
```

The older hardware-specific `requirements.txt` is intended for the direct-USB development environment and does not list every dependency of the final HDF5 and EKG workflows. Processing the saved recordings does not require the physical radar or TinyRadTool.

### Verified software environment

| Software | Version used in the reproduction check |
| --- | --- |
| Python | 3.13.5 |
| NumPy | 2.3.5 |
| SciPy | 1.17.0 |
| Matplotlib | 3.10.8 |
| h5py | 3.15.1 |
| pandas | 2.2.3 |

These versions describe the reproduction environment, not necessarily the original laboratory acquisition environment. The original TinyRadTool and Vernier Graphical Analysis versions were not recorded in the supplied materials. No MATLAB installation or physical radar is required for offline analysis. For new hardware measurements, use the radar, USB cable, TinyRadTool and Vernier EKG described in Section 8.

For non-interactive execution (plots are saved where supported), set `MPLBACKEND=Agg` in Bash or `$env:MPLBACKEND = "Agg"` in PowerShell. Without this setting, close interactive simulation plot windows to finish each command.

## 6. Stage 1 & 2 – Mathematical Modeling and Python Simulation

The [`Simulation/`](Simulation/) directory contains 12 standalone scripts covering:

| Component | Implementation |
| --- | --- |
| FMCW transmission, propagation and beat signal | `fmcw_transmitter.py`, `received_signal.py`, `beat_signal.py` |
| Target range estimation | `range_fft.py` |
| Chest motion and radar phase | `chest_motion.py`, `phase_from_chest_motion.py` |
| Frequency estimation and band separation | `vital_sign_fft.py`, `vital_sign_filtering.py` |
| Noise, static clutter and clutter cancellation | `noise_analysis.py`, `static_clutter.py`, `clutter_removal.py` |
| Body movement | `body_motion.py` |

Run individual simulations from the repository root:

```bash
python Simulation/fmcw_transmitter.py
python Simulation/range_fft.py
python Simulation/vital_sign_fft.py
python Simulation/vital_sign_filtering.py
python Simulation/noise_analysis.py
python Simulation/body_motion.py
```

For an idealized 24 GHz phase model with target range 3 m, slow-time sampling rate 20 Hz and observation duration 60 s:

| Vital sign | Programmed value | Recovered value |
| --- | ---: | ---: |
| Breathing rate | 15 breaths/min | 15 breaths/min |
| Heart rate | 72 BPM | 72 BPM |

Noise experiments vary SNR from 30 to 0 dB; `noise_analysis.py` fixes the NumPy random seed at 42. The other documented simulation and analysis workflows are deterministic given the same inputs and parameters. Static clutter and 20 mm body motion are also investigated. Low SNR and large body motion can prevent reliable peak identification. These simulations verify the signal model under controlled conditions, not human measurement accuracy.

## 7. Stage 3 – Public FMCW Radar Dataset Evaluation

**Dataset:** [FMCW radar-based multi-person vital sign monitoring data](https://doi.org/10.17632/684v4r8wfr.1), Lei et al. (2024).

We use Position 1, Recording 1, with 3 GHz bandwidth from a TI IWR6843ISK 60 GHz FMCW radar. The processed radar recording contains 1,200 slow-time frames at 20 Hz (60 s), 200 fast-time samples and eight selected virtual channels. Two corresponding ECG/PCG reference recordings are used for exploratory comparison.

### Implementation

| Script | Function |
| --- | --- |
| `load_radar_data.py` | Decode raw DCA1000 radar data and load reference recordings |
| `range_processing.py` | Perform range FFT and examine clutter suppression |
| `target_detection.py` | Generate MVDR range–angle spectrum and locate candidate targets |
| `phase_extraction.py` | Beamform I/Q signals, compare original and mean-cancelled phase |
| `vital_sign_estimation.py` | Filter phase and estimate breathing/heartbeat-band peaks |
| `reference_validation.py` | Detect ECG R-wave candidates and estimate reference HR |
| `reference_comparison.py` | Compare radar candidates with reference HR |

### Run the evaluation

Extract `dataset_evaluation/data.zip` into `dataset_evaluation/` so that the resulting input files are under `dataset_evaluation/data/raw/` and `dataset_evaluation/data/reference/`.

```bash
python -m zipfile -e dataset_evaluation/data.zip dataset_evaluation
python dataset_evaluation/scripts/load_radar_data.py
python dataset_evaluation/scripts/range_processing.py
python dataset_evaluation/scripts/target_detection.py
python dataset_evaluation/scripts/phase_extraction.py
python dataset_evaluation/scripts/vital_sign_estimation.py
python dataset_evaluation/scripts/reference_validation.py
python dataset_evaluation/scripts/reference_comparison.py
```

Alternatively, download matching radar and ECG/PCG files from Mendeley and preserve the filenames expected by the scripts. Do not mix recordings from different positions.

### Results

| Quantity | Candidate 1 | Candidate 2 |
| --- | ---: | ---: |
| Estimated angle | −22° | +38° |
| Estimated range | 1.25 m | 1.21 m |
| Original-phase heartbeat-band peak | 71 BPM | 75 BPM |
| Mean-cancelled heartbeat-band peak | 66 BPM | 102 BPM |
| Tentatively matched ECG reference | 69 BPM | 102 BPM |

![MVDR range–angle target detection](dataset_evaluation/results/target_detection.png)

With the tentative subject assignment, the mean absolute difference decreased from 14.5 BPM to 1.5 BPM after complex-mean cancellation. These are exploratory results for one recording: the mapping between radar targets and reference subjects has not been independently verified. The result is not a validated multi-person accuracy claim.

See [`dataset_evaluation/results/`](dataset_evaluation/results/) for diagnostic plots and CSV summaries.

## 8. Stage 4 – Commercial 24 GHz Radar Implementation

### Hardware and recording setup

| Component / parameter | Configuration |
| --- | --- |
| Radar | Analog Devices EV-TINYRAD24G |
| Acquisition software | TinyRadTool over USB |
| Frequency sweep | 24.01–24.24 GHz |
| Bandwidth | 230 MHz |
| Wavelength | Approximately 12.4 mm |
| Antennas | 2 TX, 4 RX |
| Chirp duration | 256 µs |
| ADC sample rate | 1 MS/s |
| Samples per RX | 256 (255 usable after metadata removal) |
| Range FFT size | 2048 |
| Physical range resolution | Approximately 65 cm |
| FFT range-grid spacing | Approximately 8.15 cm |
| Measured slow-time sampling | 12.4–13.2 Hz at 1–2 m; 21.2–21.4 Hz at 3–5 m |
| Reference sensor | Vernier Go Direct EKG (200 Hz) |

The hardware experiments use one stationary seated subject facing the radar, four runs at each of 1, 2, 3, 4 and 5 m, and four empty-room recordings. The radar stores IF samples and timestamps in HDF5 files. Independent EKG recordings are available for the four 1 m runs.

Zero-padding provides a finer FFT range grid but **does not improve physical range resolution**.

### 8.1 Target localization

[`select_target_h5.py`](hardware_implementation/select_target_h5.py) reshapes the raw IF samples into frames × 256 × 4, removes the first metadata sample of each RX block, subtracts the per-chirp mean, applies a Hann window and computes a 2048-point range FFT. Within a search interval around the nominal subject distance, it selects the range bin and RX channel with the largest person-minus-empty increase in average range-profile power expressed in dB.

The selected bin represents a human-associated reflection, not necessarily the exact tape-measured distance. Multipath and coarse range resolution can shift the selected cell.

### 8.2 Phase extraction and filtering

[`filter_vital_signs_h5.py`](hardware_implementation/filter_vital_signs_h5.py) extracts the complex slow-time samples from the selected cell, keeps the longest gap-free segment, unwraps and detrends phase, and resamples onto a uniform time grid at the measured frame rate.

Fourth-order Butterworth filters, applied in forward and reverse directions, separate:

- Breathing band: **0.10–0.50 Hz** (6–30 breaths/min).
- Heart-candidate band: **0.70–3.30 Hz** (42–198 BPM).

The heart-candidate band may still contain strong breathing harmonics. The script saves detrended phase and both filtered signals in an NPZ file for subsequent estimation.

### 8.3 Breathing-rate estimation

[`estimate_breathing_filtered.py`](hardware_implementation/estimate_breathing_filtered.py) uses Welch power spectral density (PSD) estimation with a Hann window and 50% overlap. The dominant breathing frequency is estimated in 30 s windows with a 10 s step. Outliers are removed using scaled median absolute deviation (MAD), and the robust median rate is reported.

### 8.4 Harmonic-consistency heart-rate estimation

[`estimate_heart_filtered.py`](hardware_implementation/estimate_heart_filtered.py) addresses the main failure observed on the commercial radar: respiratory harmonics can dominate the conventional 40–200 BPM heart-rate search band.

The final estimator:

1. Computes a zero-padded FFT of detrended phase in 10 s windows with a 2 s step.
2. Detects up to 12 high-frequency peaks above 200 BPM (upper search bound 650 BPM, limited by Nyquist), with local spectral SNR of at least 4 dB.
3. Generates candidate fundamentals by dividing each peak by harmonic orders 2–6, retaining candidates in the 40–200 BPM interval.
4. Groups candidates within 2.5 BPM and requires support from at least two distinct peaks and harmonic orders. Agreement between the second and third harmonics is preferred.
5. Refines the candidate using the heart-band signal, then clusters estimates across time within ±5 BPM.
6. Ranks tracks by second/third harmonic agreement, spread, consecutive-window support and total supporting windows. Reports the median of the best track.

For example, if spectral peaks occur at 204 and 306 BPM, their second- and third-harmonic interpretations both give 102 BPM: `204 / 2 = 306 / 3 = 102`. This provides evidence for a common cardiac fundamental instead of selecting a single potentially misleading peak.

The reported breathing rate is diagnostic only for the heart-rate estimator. Neither EKG readings nor a presumed heart rate are used to force the selected estimate. Harmonic agreement is evidence, not a guarantee of correct HR.

## 9. Reproduce the Hardware Results

Run the following commands from the repository root using the final hardware recordings. The folder name `2m new` contains recordings for all five distances.

### Step 1 – Select the target bin and receive antenna

```bash
python hardware_implementation/select_target_h5.py "data/2m new/Empty_Run01.h5" "data/2m new/1m_Run01.h5" --range-min 0.5 --range-max 1.5
```

Expected selection for this example: bin 17, RX1, approximately 1.385 m.

### Step 2 – Extract phase and save filtered signals

```bash
python hardware_implementation/filter_vital_signs_h5.py "data/2m new/1m_Run01.h5" --bin 17 --rx 1 --save-data results/final/1m_Run01.npz --save-plot results/final/1m_Run01.png
```

### Step 3 – Estimate breathing rate

```bash
python hardware_implementation/estimate_breathing_filtered.py results/final/1m_Run01.npz
```

### Step 4 – Estimate heart rate

```bash
python hardware_implementation/estimate_heart_filtered.py results/final/1m_Run01.npz
```

Expected 1 m Run 1 results: robust BR = **10.00 breaths/min**, HR = **102.06 BPM**, seven supporting windows, 100% second/third harmonic support among the selected track's windows.

For the remaining trials, replace the recording name, output filename, bin and RX as appropriate. The final report uses the following fixed selections (RX numbering is one-based):

| Nominal distance | FFT bin | RX | Approximate FFT range |
| --- | ---: | ---: | ---: |
| 1 m | 17 | 1 | 1.39 m |
| 2 m | 34 | 4 | 2.77 m |
| 3 m | 34 | 4 | 2.77 m |
| 4 m | 49 | 2 | 3.99 m |
| 5 m | 67 | 4 | 5.46 m |

Estimator parameters remain unchanged across distances. Use bin 67/RX4 for the 5 m recordings; earlier exploratory outputs used an incorrect range cell.

### Step 5 – Analyze the independent EKG reference

```bash
python ground_truth/ground_truth_estimation.py data/1m --output results/final/ekg_summary.csv
```

This utility analyzes Vernier CSV exports and excludes an initial 6 s warm-up interval by default. A fresh ZIP test returned sensor means of 101.95, 103.98, 100.32 and 103.57 BPM, slightly different from the report’s 102.10, 103.90, 100.30 and 103.40 BPM. The exact report averaging convention is not documented sufficiently to reproduce those four values exactly. The batch comparison uses the published Table II means explicitly and does not feed them into the radar estimator. Any ECG-derived respiration output is exploratory, not independent breathing ground truth.

### Batch reproduction and report figure index

The supplied `reproduce_results.py` invokes the final scripts with the fixed bin/RX settings above. It saves each trial’s NPZ, estimator log, and a summary CSV in `results/reproduction/`. Run from the repository root:

```bash
python reproduce_results.py --first-only
python reproduce_results.py
```

The first command runs a quick single-trial check and produces Figures 3–5 in report-style form. The second analyzes all 20 trials, produces the complete CSV and Figure 6, and calculates Table II metrics against the published EKG means. The plots are new reproductions of the analyses, not the original typeset figure files.

| Report item / main result | Command or source | Expected runtime |
| --- | --- | --- |
| Figure 1: system pipeline | Mermaid diagram in Section 3; conceptual, no numerical computation | None |
| Figure 2: laboratory setup | Photograph in final project report; not a generated plot | None |
| Figure 3: differential target selection | `python reproduce_results.py --first-only` → `figure3_target_selection.png` | About 12 s for Figures 3–5 together (measured) |
| Figure 4: phase-derived displacement | Same command → `figure4_displacement.png` | Included above |
| Figure 5: harmonic spectrum | Same command → `figure5_phase_spectrum.png` | Included above |
| Figure 6, Tables II–III: heart rate and distance | `python reproduce_results.py` → `figure6_heart_rate.png`, `hardware_summary.csv` | Approximately 2–5 min (estimate, not a measured full run) |
| Section III-F: simulation | Section 6 commands | About 1–4 s each, excluding interactive display (measured) |
| Section III-F: public dataset | Section 7 commands | About 20 s total (measured) |
| EKG CSV analysis | Section 9, Step 5 | About 2 s (measured) |
| Table I / IV | Hardware settings and literature comparison in Sections 8 and 10 | None |

Runtime depends on computer speed, BLAS configuration and input length. See the final report and presentation PDF in the repository for the original figures; include both PDFs in the submission.

### Reproduction verification and scope

A fresh extraction of the supplied repository ZIP was tested using the software versions in Section 5. All six listed simulation commands, all seven public dataset scripts, the four final hardware scripts for 1 m Run 1, and the EKG utility completed. The new `--first-only` batch command also passed (BR 10.00 breaths/min, HR 102.06 BPM, 7 windows). The live organization clone, dependency installation in a brand-new virtual environment and all 20 trials have not yet been verified together. Complete those checks before claiming full reproducibility. The exact EKG averaging discrepancy is described above.

## 10. Experimental Results

### Heart-rate validation at 1 m

| Run | Radar HR (BPM) | EKG HR (BPM) | Absolute error (BPM) | Accuracy | Supporting windows |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 102.06 | 102.10 | 0.04 | 99.96% | 7 |
| 2 | 101.76 | 103.90 | 2.14 | 97.94% | 5 |
| 3 | 104.20 | 100.30 | 3.90 | 96.11% | 9 |
| 4 | 102.72 | 103.40 | 0.68 | 99.34% | 9 |

| Metric | Result |
| --- | ---: |
| Mean absolute error (MAE) | **1.69 BPM** |
| Root mean square error (RMSE) | 2.25 BPM |
| Median absolute error | 1.41 BPM |
| Median accuracy | **98.6%** |
| Mean accuracy | 98.3% |

Accuracy per run is defined as `100 × (1 − abs(HR_radar − HR_EKG) / HR_EKG)`.

### Breathing and heart rate versus distance

Each cell lists four trial estimates in order (Run 1–4). Values are from the final report.

| Distance | Breathing rate (breaths/min) | Radar heart rate (BPM) |
| --- | --- | --- |
| 1 m | 10, 8, 13, 10 | 102.1, 101.8, 104.2, 102.7 |
| 2 m | 10, 11, 14, 10 | 105.9, 109.8, 100.6, 129.0 |
| 3 m | 12, 14, 12, 10 | 136.3, 117.0, 148.1, 138.2 |
| 4 m | 8, 14, 13, 12 | 149.1, 112.5, 126.5, 144.0 |
| 5 m | 10, 12, 15, 10 | 141.4, 106.7, 130.4, 133.1 |

- A respiratory peak in the range of 8–15 breaths/min was detected in all 20 recordings. No independent respiration measurements were collected, so this shows detection, not accuracy.
- At 2 m, three runs with at least five agreeing windows yielded 100.6–109.8 BPM; the fourth yielded 129.0 BPM. These are compared only with the same-session 1 m EKG range, not a synchronized 2 m reference.
- Beyond 2 m, HR estimates varied widely and were supported by only 2–4 agreeing windows. Weak heartbeat reflections, clutter, multipath and spurious harmonic pairs limit reliability.

### Comparison with the original Vital-Radio

| Parameter | Vital-Radio (CHI 2015) | This project |
| --- | --- | --- |
| Radar | Custom, 5.46–7.25 GHz | Commercial, 24.01–24.24 GHz |
| Bandwidth | 1.79 GHz | 230 MHz |
| Range resolution | Approximately 8 cm | Approximately 65 cm |
| HR estimator | Strongest local peak in 40–200 BPM | Higher-harmonic agreement and temporal tracking |
| Median HR error at 1 m | 0.95 BPM | 1.41 BPM |
| Median HR accuracy at 1 m | 98.5% | 98.6% |
| Study size | 14 subjects, 112 tests | 1 subject, 4 EKG-compared runs |
| HR operating range | Reported up to 8 m | Validated at 1 m; promising but inconsistent at 2 m |

The short-range accuracy is comparable in magnitude, but the small study size and unsynchronized recordings do not establish statistical equivalence or superiority over the original system.

## 11. Limitations and Future Work

- Extend validation to more subjects and obtain synchronized EKG and independent respiration measurements at every distance.
- Improve slow-time sampling rate so the third cardiac harmonic remains below Nyquist. At 12.4 Hz, third-harmonic tracking is limited to HR below approximately 124 BPM.
- Improve target isolation using calibrated multi-antenna combining or beamforming.
- Add robust body-motion rejection to the final pipeline.
- Evaluate different orientations, dynamic environments and multiple people using the commercial radar.

This is an academic research prototype, not a medically validated monitoring device.

## 12. Code and Data Attribution

The project adapts the phase-sensing method of Adib et al. [1] to the commercial 24 GHz radar. Our modifications are differential range-bin/RX selection, phase timing cleanup, robust breathing estimation, and higher-harmonic consistency plus temporal tracking. The public-data loader follows the ordering and channel selection in the dataset authors’ `readDCA1000.m` and `Data_processing.m` MATLAB reference implementations [3]; the Python implementation preserves the I/Q layout and selected virtual channels. TinyRadTool [2] is used for acquisition; the final HDF5 analysis is in our Python scripts. Welch PSD and MVDR follow the standard methods in references [5] and [6]. The supplied files do not establish a complete third-party code/license inventory; retain any original copyright and license notices and verify redistribution rights for the bundled public dataset and participant data before publication.

## 13. References

1. F. Adib, H. Mao, Z. Kabelac, D. Katabi, and R. C. Miller, “Smart Homes that Monitor Breathing and Heart Rate,” ACM CHI, 2015. [DOI: 10.1145/2702123.2702200](https://doi.org/10.1145/2702123.2702200).
2. Analog Devices, *EV-TINYRAD24G User Guide*, UG-1709, 2020. [TinyRadTool](https://github.com/analogdevicesinc/TinyRadTool).
3. G. Lei et al., “FMCW radar-based multi-person vital sign monitoring data,” Mendeley Data, v1, 2024. [DOI: 10.17632/684v4r8wfr.1](https://doi.org/10.17632/684v4r8wfr.1).
4. D. Katabi et al., “Vital signs monitoring via radio reflections,” U.S. Patent 10,746,852 B2, 2020.
5. P. D. Welch, “The use of fast Fourier transform for the estimation of power spectra,” IEEE Transactions on Audio and Electroacoustics, 1967.
6. J. Capon, “High-resolution frequency-wavenumber spectrum analysis,” Proceedings of the IEEE, 1969.
7. Vernier Science Education, *Go Direct EKG Sensor (GDX-EKG) User Manual*.
