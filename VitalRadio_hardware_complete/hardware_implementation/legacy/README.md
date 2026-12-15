# TinyRad hardware implementation

Single-person experimental VitalRadio pipeline. No hardware is required for the synthetic test. Keep the existing TinyRadTool clone separate; this folder does not modify it or update firmware. Use the already configured 64-bit Python 3.10 virtual environment.

## PowerShell (from the VitalRadio repository root)

```powershell
& "D:\Fall 2026\Modern Communcation Systems\tinypod\TinyRadTool\.venv\Scripts\Activate.ps1"
cd hardware_implementation
python -m pip install -r requirements.txt
python data_acquisition.py --synthetic --output data/synthetic.npz
python process_capture.py data/synthetic.npz --output-dir results/synthetic
```

Synthetic truth: 15 breaths/min and 72 beats/min at 1.8 m, with four receive channels. This is an idealized real-IF signal, not actual TinyRad data. Synthetic success does not establish hardware performance.

## When hardware is available

Close the TinyRad GUI before using direct USB. Connect the radar with a data cable. If necessary, check Device Manager and the vendor driver. The default `--tool` path matches the previously supplied installation path; override it if necessary.

```powershell
python test_connection.py
python data_acquisition.py --seconds 5 --output data/reflector_test.npz
python check_range.py data/reflector_test.npz --output results/reflector_range.png
python data_acquisition.py --seconds 60 --output data/person_01.npz
python process_capture.py data/person_01.npz --range-min 1.0 --range-max 2.5 --output-dir results/person_01
```

Use a known-distance reflector first; inspect range profiles before attempting vital-sign processing. For the five-second test, use `check_range.py` to inspect `raw.shape` and the range profile (the main processing script deliberately requires 30+ seconds for BPM). Place the radar securely at chest height with the subject around 1.5–2 m away, facing it, and minimize movement. Measure respiration and heart rate independently during the same recording. Collect consent if recording another participant and follow your lab/course requirements.

## Configuration and format

24–24.25 GHz, 256 us ramp, 1 MHz ADC, 256 row slots, Tx1, four Rx. The proposed frame interval is 1 ms × 50 = 50 ms (nominal 20 Hz). The first row of each frame is a counter, so the FFT uses 255 real IF samples. Raw arrays are stored as (frames, 256, 4); the NPZ includes host receive timestamps, configuration, and explicit source label. No extra host sleep is used during capture. The actual TinyRadTool source uses `FrmMeasSiz`, not the manual's `FrmSizMeas`. Actual firmware limits and timing still need verification. Counter increment is inferred and must be confirmed for the firmware; consistent skipped frames may escape the check. Host timing is not a device timestamp. The script rejects inconsistent counters or average host rate differing from nominal by more than 15%.

The FFT retains complex coefficients; zero padding improves range grid spacing, not physical resolution (~0.60 m). A fixed range bin and strongest single Rx channel avoid uncalibrated coherent combination. Static clutter can distort phase, especially if it lies in the same range cell. Breathing harmonics can masquerade as heartbeat; the script reports a candidate, not a validated heart rate. No multi-person MVDR, calibration application, automatic motion rejection, or medical validation is implemented in this first version.

References: Analog Devices EV-TINYRAD24G UG-1709 pp. 12–14; INRA​S TinyRad PWM Framework; TinyRadTool source `src/cmd_modules/TinyRad.py`, `UsbADI.py`, `Connection.py`, `src/S14/S14_ModFmcw.py` and `src/proc_modes/ModFmcw.py` at https://github.com/analogdevicesinc/TinyRadTool .
