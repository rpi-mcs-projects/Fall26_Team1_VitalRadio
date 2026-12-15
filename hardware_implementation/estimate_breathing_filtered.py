#!/usr/bin/env python3
"""
estimate_breathing_filtered.py

Estimate breathing rate from the filtered breathing-band signal saved by
filter_vital_signs_h5.py.

Method:
1. Load breathing-band signal from NPZ.
2. Estimate whole-record PSD using Welch.
3. Find dominant peak inside 0.10-0.50 Hz.
4. Estimate breathing in 30 s sliding windows.
5. Report median and mean of valid window estimates.

Ground truth is NOT used.
"""

import argparse
import numpy as np
from scipy import signal


def dominant_breathing_rate(x, fs, low=0.10, high=0.50):
    nperseg = min(len(x), int(round(30.0 * fs)))
    nperseg = max(nperseg, 64)

    f, pxx = signal.welch(
        x,
        fs=fs,
        window="hann",
        nperseg=nperseg,
        noverlap=nperseg // 2,
        detrend="constant",
        scaling="density",
    )

    mask = (f >= low) & (f <= high)
    if not np.any(mask):
        return None, None, None

    fm = f[mask]
    pm = pxx[mask]

    peaks, _ = signal.find_peaks(pm)

    if len(peaks) == 0:
        idx = int(np.argmax(pm))
    else:
        idx = int(peaks[np.argmax(pm[peaks])])

    fb = float(fm[idx])
    br = 60.0 * fb
    return fb, br, float(pm[idx])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("file")
    ap.add_argument("--low", type=float, default=0.10)
    ap.add_argument("--high", type=float, default=0.50)
    ap.add_argument("--window", type=float, default=30.0)
    ap.add_argument("--step", type=float, default=10.0)
    args = ap.parse_args()

    d = np.load(args.file)

    t = np.asarray(d["time"], dtype=float)
    x = np.asarray(d["breathing"], dtype=float)
    fs = float(np.asarray(d["fs"]).squeeze())

    fb, br, peak_power = dominant_breathing_rate(
        x, fs, args.low, args.high
    )

    nwin = int(round(args.window * fs))
    nstep = max(1, int(round(args.step * fs)))

    estimates = []

    for start in range(0, len(x) - nwin + 1, nstep):
        stop = start + nwin
        seg = x[start:stop]

        fbi, bri, p = dominant_breathing_rate(
            seg, fs, args.low, args.high
        )

        if bri is None:
            continue

        center = 0.5 * (t[start] + t[stop - 1])

        estimates.append(
            {
                "time": center,
                "freq": fbi,
                "rate": bri,
                "power": p,
            }
        )

    print("\n" + "=" * 64)
    print("BREATHING ESTIMATION FROM FILTERED SIGNAL")
    print("=" * 64)
    print(f"File                    : {args.file}")
    print(f"Sampling rate           : {fs:.4f} Hz")
    print(f"Breathing search band   : {args.low:.2f}-{args.high:.2f} Hz")
    print(f"Window / step           : {args.window:.1f} / {args.step:.1f} s")

    if br is not None:
        print(f"\nWhole-record frequency  : {fb:.5f} Hz")
        print(f"Whole-record BR         : {br:.2f} breaths/min")

    print("\nSliding-window estimates:")
    for e in estimates:
        print(
            f"{e['time']:7.2f} s : "
            f"{e['freq']:.5f} Hz  ->  "
            f"{e['rate']:.2f} breaths/min"
        )

    if estimates:
        vals = np.array([e["rate"] for e in estimates], dtype=float)

        med = float(np.median(vals))
        mean = float(np.mean(vals))
        std = float(np.std(vals))

        # Robust filtering around median using MAD.
        mad = float(np.median(np.abs(vals - med)))

        if mad > 1e-9:
            sigma = 1.4826 * mad
            keep = np.abs(vals - med) <= 3.0 * sigma
            robust = vals[keep]
        else:
            robust = vals

        robust_med = float(np.median(robust))
        robust_mean = float(np.mean(robust))
        robust_std = float(np.std(robust))

        print("\n" + "=" * 64)
        print("FINAL BREATHING SUMMARY")
        print("=" * 64)
        print(f"Valid windows           : {len(vals)}")
        print(f"Window median           : {med:.2f} breaths/min")
        print(f"Window mean             : {mean:.2f} breaths/min")
        print(f"Window std              : {std:.2f} breaths/min")
        print(f"Robust windows          : {len(robust)}")
        print(f"Robust median BR        : {robust_med:.2f} breaths/min")
        print(f"Robust mean BR          : {robust_mean:.2f} breaths/min")
        print(f"Robust std              : {robust_std:.2f} breaths/min")
        print("=" * 64)

    print("Ground truth used       : NO")


if __name__ == "__main__":
    main()
