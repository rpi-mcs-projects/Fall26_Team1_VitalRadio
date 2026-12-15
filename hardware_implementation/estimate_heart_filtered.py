#!/usr/bin/env python3
"""
estimate_heart_filtered.py

Heart-rate estimation from the filtered TinyRad data saved by
filter_vital_signs_h5.py.

Inputs in NPZ:
- time
- detrended_phase
- breathing
- heart_candidate
- fs

Method:
1. Work in overlapping 10 s windows.
2. Detect significant high-frequency peaks (>200 BPM) from detrended phase.
3. Generate candidate HR fundamentals from integer harmonic divisions.
4. Prefer candidates supported by BOTH 2nd and 3rd heart harmonics.
5. Refine the fundamental using the filtered heart-candidate signal.
6. Build temporal HR tracks across windows.
7. Rank tracks by:
   a) 2nd+3rd harmonic support
   b) smaller BPM spread
   c) longer consecutive streak
   d) more supporting windows
8. Report breathing-harmonic proximity only as a diagnostic.

Ground truth / EKG is NOT used.
"""

import argparse
import statistics
import numpy as np
from scipy import signal


def next_pow2(n):
    p = 1
    while p < n:
        p *= 2
    return p


def dominant_breathing_bpm(x, fs, low=0.10, high=0.50):
    nperseg = min(len(x), max(64, int(round(30.0 * fs))))
    f, pxx = signal.welch(
        x, fs=fs, window="hann",
        nperseg=nperseg,
        noverlap=nperseg // 2,
        detrend="constant"
    )
    m = (f >= low) & (f <= high)
    if not np.any(m):
        return np.nan

    fm = f[m]
    pm = pxx[m]
    return float(fm[np.argmax(pm)] * 60.0)


def detect_high_peaks(x, fs, min_bpm=200.0, max_bpm=650.0,
                      snr_threshold=4.0, max_peaks=12):
    n = len(x)
    nfft = next_pow2(max(8192, 16 * n))

    xx = signal.detrend(x)
    X = np.fft.rfft(xx * np.hanning(n), n=nfft)
    power = np.abs(X) ** 2 + 1e-18

    freq = np.fft.rfftfreq(nfft, d=1.0 / fs)
    bpm = freq * 60.0
    db = 10.0 * np.log10(power)

    max_bpm = min(max_bpm, 0.95 * fs * 30.0)
    valid = np.where((bpm >= min_bpm) & (bpm <= max_bpm))[0]

    if len(valid) < 10:
        return []

    bins_per_bpm = nfft / (fs * 60.0)
    guard = max(2, int(round(2.0 * bins_per_bpm)))
    side = max(10, int(round(15.0 * bins_per_bpm)))

    snr = np.full(len(db), -np.inf, dtype=float)

    for k in valid:
        bg = []
        a = max(1, k - side)
        b = max(1, k - guard)
        c = min(len(db), k + guard + 1)
        d = min(len(db), k + side + 1)

        if b > a:
            bg.extend(db[a:b])
        if d > c:
            bg.extend(db[c:d])

        if len(bg) >= 6:
            snr[k] = db[k] - np.median(bg)

    y = snr[valid]
    min_distance = max(1, int(round(6.0 * bins_per_bpm)))

    peaks, _ = signal.find_peaks(
        y,
        height=snr_threshold,
        distance=min_distance
    )

    out = []
    for p in peaks:
        k = valid[p]
        out.append({
            "bpm": float(bpm[k]),
            "snr": float(snr[k]),
            "bin": int(k),
        })

    out.sort(key=lambda q: q["snr"], reverse=True)
    return out[:max_peaks]


def candidate_groups(peaks, min_hr=40.0, max_hr=200.0,
                     max_order=6, tolerance=2.5):
    cand = []

    for peak_id, peak in enumerate(peaks):
        for order in range(2, max_order + 1):
            f0 = peak["bpm"] / order
            if min_hr <= f0 <= max_hr:
                cand.append({
                    "bpm": f0,
                    "order": order,
                    "peak_id": peak_id,
                    "source_bpm": peak["bpm"],
                    "snr": peak["snr"],
                })

    groups = []

    for seed in cand:
        c0 = seed["bpm"]
        members = [c for c in cand if abs(c["bpm"] - c0) <= tolerance]
        if len(members) < 2:
            continue

        center = statistics.median(c["bpm"] for c in members)
        members = [c for c in cand if abs(c["bpm"] - center) <= tolerance]

        unique_peaks = set(c["peak_id"] for c in members)
        unique_orders = set(c["order"] for c in members)

        if len(unique_peaks) < 2 or len(unique_orders) < 2:
            continue

        vals = [c["bpm"] for c in members]
        center = statistics.median(vals)
        radius = max(abs(v - center) for v in vals)
        spread = statistics.pstdev(vals)

        low_order = [c for c in members if c["order"] <= 3]
        low_order_peaks = len(set(c["peak_id"] for c in low_order))
        has2 = any(c["order"] == 2 for c in members)
        has3 = any(c["order"] == 3 for c in members)

        g = {
            "center": center,
            "radius": radius,
            "rel_radius": radius / center,
            "spread": spread,
            "source_count": len(unique_peaks),
            "order_count": len(unique_orders),
            "low_order_peaks": low_order_peaks,
            "has2": has2,
            "has3": has3,
            "avg_order": statistics.mean(c["order"] for c in members),
            "mean_snr": statistics.mean(c["snr"] for c in members),
        }

        if not any(abs(x["center"] - center) < 0.75 for x in groups):
            groups.append(g)

    groups.sort(key=lambda g: (
        -(1 if (g["has2"] and g["has3"]) else 0),
        -g["low_order_peaks"],
        g["rel_radius"],
        -g["source_count"],
        g["avg_order"],
        -g["center"],
        -g["mean_snr"],
    ))

    return groups


def refine_fundamental(x, fs, coarse_bpm):
    n = len(x)
    nfft = next_pow2(max(8192, 16 * n))

    xx = signal.detrend(x)
    X = np.fft.fft(xx * np.hanning(n), n=nfft)
    freq = np.fft.fftfreq(nfft, d=1.0 / fs)

    target_hz = coarse_bpm / 60.0
    pos = np.where(freq > 0)[0]
    k = pos[np.argmin(np.abs(freq[pos] - target_hz))]

    keep = np.zeros(nfft, dtype=complex)
    for kk in (k - 1, k, k + 1):
        if 1 <= kk < nfft // 2:
            keep[kk] = X[kk]

    s = np.fft.ifft(keep)
    phi = np.unwrap(np.angle(s))
    tt = np.arange(nfft) / fs

    lo = int(0.10 * nfft)
    hi = int(0.90 * nfft)
    slope, _ = np.polyfit(tt[lo:hi], phi[lo:hi], 1)

    return float(slope / (2.0 * np.pi) * 60.0)


def build_tracks(estimates, tolerance=5.0):
    if not estimates:
        return []

    tracks = []

    for seed in estimates:
        c0 = seed["refined"]
        members = [e for e in estimates if abs(e["refined"] - c0) <= tolerance]

        center = statistics.median(e["refined"] for e in members)
        members = [e for e in estimates if abs(e["refined"] - center) <= tolerance]

        vals = [e["refined"] for e in members]
        center = statistics.median(vals)
        spread = statistics.pstdev(vals) if len(vals) > 1 else 999.0

        ids = sorted(e["window_id"] for e in members)
        longest = 1
        cur = 1
        for a, b in zip(ids[:-1], ids[1:]):
            if b == a + 1:
                cur += 1
                longest = max(longest, cur)
            else:
                cur = 1

        both23 = statistics.mean(
            1.0 if e["has2"] and e["has3"] else 0.0
            for e in members
        )
        low_order_strength = statistics.mean(
            e["low_order_peaks"] for e in members
        )

        g = {
            "center": center,
            "members": members,
            "windows": len(members),
            "streak": longest,
            "spread": spread,
            "both23": both23,
            "low_order_strength": low_order_strength,
        }

        if not any(abs(x["center"] - center) < 1.0 for x in tracks):
            tracks.append(g)

    # Final consistent ranking.
    tracks.sort(key=lambda g: (
        -g["both23"],
        g["spread"],
        -g["streak"],
        -g["windows"],
        -g["low_order_strength"],
        -g["center"],
    ))

    return tracks


def nearest_breathing_harmonic(hr_bpm, br_bpm, max_order=20):
    if not np.isfinite(br_bpm) or br_bpm <= 0:
        return None, np.nan, np.nan

    orders = np.arange(2, max_order + 1)
    harmonics = orders * br_bpm
    idx = int(np.argmin(np.abs(harmonics - hr_bpm)))

    return int(orders[idx]), float(harmonics[idx]), float(abs(harmonics[idx] - hr_bpm))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("file")
    ap.add_argument("--window", type=float, default=10.0)
    ap.add_argument("--step", type=float, default=2.0)
    ap.add_argument("--min-hr", type=float, default=40.0)
    ap.add_argument("--max-hr", type=float, default=200.0)
    ap.add_argument("--high-min", type=float, default=200.0)
    ap.add_argument("--high-max", type=float, default=650.0)
    ap.add_argument("--snr-threshold", type=float, default=4.0)
    ap.add_argument("--max-peaks", type=int, default=12)
    ap.add_argument("--max-order", type=int, default=6)
    ap.add_argument("--cluster-tolerance", type=float, default=2.5)
    ap.add_argument("--track-tolerance", type=float, default=5.0)
    args = ap.parse_args()

    d = np.load(args.file)

    time = np.asarray(d["time"], dtype=float)
    phase = np.asarray(d["detrended_phase"], dtype=float)
    breathing = np.asarray(d["breathing"], dtype=float)
    heart = np.asarray(d["heart_candidate"], dtype=float)
    fs = float(np.asarray(d["fs"]).squeeze())

    br_bpm = dominant_breathing_bpm(breathing, fs)

    nwin = int(round(args.window * fs))
    nstep = max(1, int(round(args.step * fs)))

    estimates = []
    wid = 0

    for start in range(0, len(phase) - nwin + 1, nstep):
        stop = start + nwin

        raw_seg = phase[start:stop]
        heart_seg = heart[start:stop]

        peaks = detect_high_peaks(
            raw_seg, fs,
            min_bpm=args.high_min,
            max_bpm=args.high_max,
            snr_threshold=args.snr_threshold,
            max_peaks=args.max_peaks,
        )

        groups = candidate_groups(
            peaks,
            min_hr=args.min_hr,
            max_hr=args.max_hr,
            max_order=args.max_order,
            tolerance=args.cluster_tolerance,
        )

        if groups:
            best = groups[0]
            coarse = best["center"]

            try:
                refined = refine_fundamental(heart_seg, fs, coarse)
            except Exception:
                refined = coarse

            if args.min_hr <= refined <= args.max_hr:
                estimates.append({
                    "window_id": wid,
                    "time": 0.5 * (time[start] + time[stop - 1]),
                    "coarse": coarse,
                    "refined": refined,
                    "has2": best["has2"],
                    "has3": best["has3"],
                    "low_order_peaks": best["low_order_peaks"],
                })

        wid += 1

    tracks = build_tracks(estimates, tolerance=args.track_tolerance)

    print("\n" + "=" * 70)
    print("HEART-RATE ESTIMATION FROM FILTERED PROJECT DATA")
    print("=" * 70)
    print(f"File                    : {args.file}")
    print(f"Sampling rate           : {fs:.4f} Hz")
    print(f"Window / step           : {args.window:.1f} / {args.step:.1f} s")
    print(f"Estimated breathing rate: {br_bpm:.2f} breaths/min")
    print(f"Accepted HR windows     : {len(estimates)}")
    print("Ground truth used       : NO")

    print("\nTEMPORAL HR TRACKS")
    print("-" * 70)
    for i, g in enumerate(tracks[:8], 1):
        print(
            f"{i}: {g['center']:.2f} BPM | "
            f"windows={g['windows']} | "
            f"streak={g['streak']} | "
            f"spread={g['spread']:.2f} | "
            f"2nd+3rd={100*g['both23']:.1f}% | "
            f"low-order={g['low_order_strength']:.2f}"
        )

    print("\n" + "=" * 70)
    print("FINAL HEART-RATE RESULT")
    print("=" * 70)

    if not tracks:
        print("No reliable HR track found.")
        print("Ground truth used       : NO")
        print("=" * 70)
        return

    best = tracks[0]

    order, harmonic_bpm, delta = nearest_breathing_harmonic(
        best["center"], br_bpm
    )

    print(f"Final radar HR          : {best['center']:.2f} BPM")
    print(f"Supporting windows      : {best['windows']}")
    print(f"Longest streak          : {best['streak']}")
    print(f"Track spread            : {best['spread']:.2f} BPM")
    print(f"2nd+3rd harmonic support: {100*best['both23']:.1f}%")
    print(f"Low-order score         : {best['low_order_strength']:.2f}")

    if order is not None:
        print(
            f"Nearest breathing harmonic: "
            f"{order} x BR = {harmonic_bpm:.2f} BPM "
            f"(difference {delta:.2f} BPM)"
        )
        print(
            "NOTE: breathing-harmonic proximity is diagnostic only; "
            "it is not used to force/reject the HR."
        )

    if best["both23"] >= 0.8 and best["spread"] <= 4.0:
        print("Reliability             : GOOD")
    elif best["both23"] >= 0.6 and best["spread"] <= 6.0:
        print("Reliability             : MODERATE")
    else:
        print("Reliability             : LOW")

    print("Ground truth used       : NO")
    print("=" * 70)


if __name__ == "__main__":
    main()
