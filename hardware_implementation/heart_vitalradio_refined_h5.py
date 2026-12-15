#!/usr/bin/env python3
"""
heart_vitalradio_refined_h5.py

Vital-Radio-inspired heart-rate estimator for TinyRad H5 recordings.

Pipeline
--------
1. Load TinyRad IF data.
2. Extract the complex slow-time signal at a selected range FFT bin/RX.
3. Split around timing gaps and use the longest continuous segment.
4. Process overlapping 10 s windows.
5. Reject poor/non-periodic windows using FFT peak sharpness.
6. Restrict HR search to 40-200 BPM.
7. Choose the strongest LOCAL maximum (not the first/absolute band edge).
8. Keep the peak FFT bin plus its two neighbors.
9. IFFT those bins to a complex time-domain sinusoid.
10. Estimate HR from linear regression on its unwrapped phase.
11. Return the median refined HR across accepted windows.

Ground truth is NOT used anywhere in the selection.
"""

import argparse
import h5py
import numpy as np
from scipy import signal

C = 299_792_458.0


def get_scalar(group, name, default=None):
    try:
        x = np.asarray(group[name][()]).squeeze()
        return float(x)
    except Exception:
        return default


def load_complex_slowtime(path, target_bin, rx, nfft=2048):
    with h5py.File(path, "r") as f:
        raw_flat = np.asarray(f["If"])
        tim = np.asarray(f["Tim"]).squeeze()

        if raw_flat.ndim != 2:
            raise ValueError(f"Expected If to be 2-D, got {raw_flat.shape}")

        frames, width = raw_flat.shape
        if width % 4 != 0:
            raise ValueError(
                f"If width {width} is not divisible by 4 RX channels."
            )

        n_adc = width // 4

        # TinyRad files store [RX1 samples, RX2 samples, RX3 samples, RX4 samples]
        # per frame. Convert to frames x ADC samples x RX.
        raw = raw_flat.reshape(frames, 4, n_adc)
        raw = np.transpose(raw, (0, 2, 1))

        # First ADC value of each RX block is used as frame/meta counter
        # in these recordings. Exclude it from range processing.
        x = raw[:, 1:, rx - 1].astype(np.float64)

        # Remove each chirp's DC component.
        x = x - np.mean(x, axis=1, keepdims=True)

        win = np.hanning(x.shape[1])
        X = np.fft.fft(x * win[None, :], n=nfft, axis=1)

        if target_bin < 0 or target_bin >= nfft:
            raise ValueError("Target FFT bin is outside FFT range.")

        z = X[:, target_bin]

        # Optional radar config, only for printing approximate range.
        approx_range = None
        if "BrdCfg" in f:
            cfg = f["BrdCfg"]
            fs = get_scalar(cfg, "fs")
            f0 = get_scalar(cfg, "FreqStrt")
            f1 = get_scalar(cfg, "FreqStop")
            tup = get_scalar(cfg, "TimUp")

            if fs and f0 is not None and f1 is not None and tup:
                slope = (f1 - f0) / tup
                beat = target_bin * fs / nfft
                approx_range = C * beat / (2.0 * slope)

    return tim.astype(float), z, approx_range


def longest_continuous_segment(t, z):
    if len(t) < 3:
        return t, z, 0, np.nan

    dt = np.diff(t)
    positive = dt[dt > 0]
    if len(positive) == 0:
        return t, z, 0, np.nan

    med_dt = np.median(positive)
    gap_threshold = 3.0 * med_dt
    gaps = np.where(dt > gap_threshold)[0]

    starts = np.r_[0, gaps + 1]
    ends = np.r_[gaps + 1, len(t)]

    lengths = ends - starts
    k = int(np.argmax(lengths))

    a, b = starts[k], ends[k]
    return t[a:b], z[a:b], len(gaps), med_dt


def uniform_phase(t, z, fs):
    phase = np.unwrap(np.angle(z))
    phase = signal.detrend(phase)

    tu = np.arange(t[0], t[-1], 1.0 / fs)
    pu = np.interp(tu, t, phase)
    return tu, pu


def refine_peak_phase_regression(x, fs, peak_idx, nfft):
    """
    Keep positive-frequency peak bin and its two adjacent bins.
    IFFT without conjugate counterpart => complex analytic narrowband signal.
    Phase slope gives refined frequency.
    """
    X = np.fft.fft(x * np.hanning(len(x)), n=nfft)

    keep = np.zeros(nfft, dtype=complex)
    for k in (peak_idx - 1, peak_idx, peak_idx + 1):
        if 1 <= k < nfft // 2:
            keep[k] = X[k]

    s = np.fft.ifft(keep)

    phi = np.unwrap(np.angle(s))
    tt = np.arange(nfft) / fs

    # Ignore weak edge portions introduced by finite-window filtering.
    lo = int(0.10 * nfft)
    hi = int(0.90 * nfft)
    if hi - lo < 20:
        lo, hi = 0, nfft

    slope, intercept = np.polyfit(tt[lo:hi], phi[lo:hi], 1)
    f_hz = slope / (2.0 * np.pi)
    return f_hz * 60.0


def estimate_windows(
    t,
    phase,
    fs,
    window_sec=10.0,
    step_sec=2.0,
    min_bpm=40.0,
    max_bpm=200.0,
    periodicity_threshold=5.0,
):
    nwin = int(round(window_sec * fs))
    nstep = max(1, int(round(step_sec * fs)))

    results = []

    if nwin < 16 or len(phase) < nwin:
        return results

    # Fine zero-padding gives smooth peak location; actual resolution still
    # comes from the window duration.
    nfft = 1
    while nfft < 8 * nwin:
        nfft *= 2

    freq = np.fft.fftfreq(nfft, d=1.0 / fs)
    pos = (freq > 0) & (freq <= fs / 2)

    for start in range(0, len(phase) - nwin + 1, nstep):
        stop = start + nwin

        x = phase[start:stop].copy()
        x = signal.detrend(x)

        # Robustly reduce occasional phase spikes.
        med = np.median(x)
        mad = np.median(np.abs(x - med)) + 1e-12
        lim = 8.0 * 1.4826 * mad
        x = np.clip(x, med - lim, med + lim)

        X = np.fft.fft(x * np.hanning(nwin), n=nfft)
        mag = np.abs(X)

        # Periodicity/motion-quality test over vital-motion frequencies.
        vital = pos & (freq >= 0.10) & (freq <= max_bpm / 60.0)
        vital_vals = mag[vital]

        if len(vital_vals) < 5:
            continue

        peak_all = float(np.max(vital_vals))
        avg_all = float(np.mean(vital_vals)) + 1e-12
        sharpness = peak_all / avg_all

        if sharpness < periodicity_threshold:
            continue

        # Heart-rate search band.
        hrmask = pos & (freq >= min_bpm / 60.0) & (freq <= max_bpm / 60.0)
        idx = np.where(hrmask)[0]
        if len(idx) < 5:
            continue

        band_mag = mag[idx]

        # The paper specifically chooses a LOCAL peak rather than the
        # absolute first value after the 40 BPM cutoff.
        peaks, props = signal.find_peaks(
            band_mag,
            prominence=max(np.max(band_mag) * 0.02, 1e-12),
        )

        if len(peaks) == 0:
            continue

        peak_global_indices = idx[peaks]
        peak_magnitudes = mag[peak_global_indices]

        # strongest local maximum
        j = int(np.argmax(peak_magnitudes))
        k = int(peak_global_indices[j])

        coarse_bpm = freq[k] * 60.0
        refined_bpm = refine_peak_phase_regression(x, fs, k, nfft)

        # Reject regression failures/out-of-band estimates.
        if not (min_bpm <= refined_bpm <= max_bpm):
            continue

        center_time = 0.5 * (t[start] + t[stop - 1])

        results.append(
            {
                "time": center_time,
                "coarse_bpm": coarse_bpm,
                "refined_bpm": refined_bpm,
                "sharpness": sharpness,
            }
        )

    return results


def robust_summary(results):
    if not results:
        return None, []

    vals = np.array([r["refined_bpm"] for r in results], dtype=float)

    # First robust center.
    center = np.median(vals)
    mad = np.median(np.abs(vals - center))

    if mad > 1e-9:
        good = np.abs(vals - center) <= 3.0 * 1.4826 * mad
    else:
        good = np.ones_like(vals, dtype=bool)

    filtered = [r for r, keep in zip(results, good) if keep]
    if not filtered:
        filtered = results

    final = float(np.median([r["refined_bpm"] for r in filtered]))
    return final, filtered


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("file")
    ap.add_argument("--bin", type=int, required=True)
    ap.add_argument("--rx", type=int, required=True, choices=[1, 2, 3, 4])
    ap.add_argument("--window", type=float, default=10.0)
    ap.add_argument("--step", type=float, default=2.0)
    ap.add_argument("--min-bpm", type=float, default=40.0)
    ap.add_argument("--max-bpm", type=float, default=200.0)
    ap.add_argument(
        "--periodicity-threshold",
        type=float,
        default=5.0,
        help="FFT peak/mean threshold for accepting quasi-static windows",
    )
    args = ap.parse_args()

    t, z, approx_range = load_complex_slowtime(
        args.file, args.bin, args.rx
    )

    t, z, ngaps, med_dt = longest_continuous_segment(t, z)

    if not np.isfinite(med_dt) or med_dt <= 0:
        raise SystemExit("Could not determine valid slow-time sampling interval.")

    fs = 1.0 / med_dt
    tu, phase = uniform_phase(t, z, fs)

    results = estimate_windows(
        tu,
        phase,
        fs,
        window_sec=args.window,
        step_sec=args.step,
        min_bpm=args.min_bpm,
        max_bpm=args.max_bpm,
        periodicity_threshold=args.periodicity_threshold,
    )

    final, filtered = robust_summary(results)

    print("\n" + "=" * 64)
    print("VITAL-RADIO-INSPIRED HEART-RATE ESTIMATION")
    print("=" * 64)
    print(f"File                     : {args.file}")
    print(f"Target FFT bin           : {args.bin}")
    if approx_range is not None:
        print(f"Approx. target range     : {approx_range:.3f} m")
    print(f"RX                       : {args.rx}")
    print(f"Slow-time sampling rate  : {fs:.4f} Hz")
    print(f"Timing gaps detected     : {ngaps}")
    print(f"Continuous duration      : {tu[-1]-tu[0]:.2f} s")
    print(f"Window / step            : {args.window:.1f} / {args.step:.1f} s")
    print(f"Periodicity threshold    : {args.periodicity_threshold:.2f}")
    print(f"Accepted windows         : {len(results)}")

    if not results:
        print("\nNo windows passed the periodicity/HR tests.")
        print("Try --periodicity-threshold 3 only as a diagnostic.")
        return

    print("\nAccepted window estimates:")
    for r in results:
        print(
            f"{r['time']:8.2f} s : "
            f"coarse={r['coarse_bpm']:7.2f} BPM | "
            f"refined={r['refined_bpm']:7.2f} BPM | "
            f"sharpness={r['sharpness']:5.2f}"
        )

    print("\n" + "=" * 64)
    print("FINAL RESULT")
    print("=" * 64)
    print(f"Accepted before robust filter : {len(results)}")
    print(f"Accepted after robust filter  : {len(filtered)}")
    print(f"Radar heart rate              : {final:.2f} BPM")
    print("=" * 64)


if __name__ == "__main__":
    main()
