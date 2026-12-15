#!/usr/bin/env python3
"""
heart_harmonic_candidate_h5.py

Vital-Radio-inspired heart-rate estimation using high-frequency harmonics.

Why this exists
---------------
Breathing is not a perfect sinusoid, so its harmonics can fall inside the
40-200 BPM heart-rate band and can be much stronger than the heartbeat.
Instead of choosing the strongest peak inside 40-200 BPM, this script:

1. Extracts the slow-time phase signal at the selected range bin/RX.
2. Uses overlapping 10 s windows.
3. Detects significant spectral peaks ABOVE 200 BPM.
4. Treats those high-frequency peaks as possible heartbeat harmonics.
5. Divides each peak by integer harmonic orders to generate candidate
   fundamental heart rates in 40-200 BPM.
6. Clusters candidate fundamentals across all windows.
7. Selects the tight, repeatedly-supported cluster.
8. Uses the selected coarse fundamental plus adjacent FFT bins and
   phase-slope regression to obtain a refined HR estimate.

Ground truth / EKG is NOT used for selection.
"""

import argparse
import h5py
import numpy as np
from scipy import signal
import statistics

C = 299_792_458.0


def get_scalar(group, name, default=None):
    try:
        return float(np.asarray(group[name][()]).squeeze())
    except Exception:
        return default


def load_slowtime(path, target_bin, rx, nfft_range=2048):
    with h5py.File(path, "r") as f:
        raw_flat = np.asarray(f["If"])
        tim = np.asarray(f["Tim"]).squeeze().astype(float)

        frames, width = raw_flat.shape
        if width % 4 != 0:
            raise ValueError("Unexpected TinyRad IF width.")

        n_adc = width // 4
        raw = raw_flat.reshape(frames, 4, n_adc)
        raw = np.transpose(raw, (0, 2, 1))

        x = raw[:, 1:, rx - 1].astype(float)
        x -= np.mean(x, axis=1, keepdims=True)

        win = np.hanning(x.shape[1])
        X = np.fft.fft(x * win[None, :], n=nfft_range, axis=1)

        z = X[:, target_bin]

        approx_range = None
        if "BrdCfg" in f:
            cfg = f["BrdCfg"]
            fs_adc = get_scalar(cfg, "fs")
            f0 = get_scalar(cfg, "FreqStrt")
            f1 = get_scalar(cfg, "FreqStop")
            tup = get_scalar(cfg, "TimUp")

            if fs_adc and f0 is not None and f1 is not None and tup:
                slope = (f1 - f0) / tup
                beat = target_bin * fs_adc / nfft_range
                approx_range = C * beat / (2.0 * slope)

    return tim, z, approx_range


def longest_segment(t, z):
    dt = np.diff(t)
    valid = dt[dt > 0]
    if len(valid) == 0:
        raise ValueError("Invalid timestamps.")

    med_dt = np.median(valid)
    gap_idx = np.where(dt > 3.0 * med_dt)[0]

    starts = np.r_[0, gap_idx + 1]
    ends = np.r_[gap_idx + 1, len(t)]

    lengths = ends - starts
    k = int(np.argmax(lengths))
    a, b = int(starts[k]), int(ends[k])

    return t[a:b], z[a:b], len(gap_idx), med_dt


def uniform_phase(t, z, fs):
    phase = np.unwrap(np.angle(z))
    phase = signal.detrend(phase)

    tu = np.arange(t[0], t[-1], 1.0 / fs)
    pu = np.interp(tu, t, phase)
    return tu, pu


def next_pow2(n):
    p = 1
    while p < n:
        p *= 2
    return p


def find_high_frequency_peaks(
    x,
    fs,
    high_min_bpm=200.0,
    high_max_bpm=650.0,
    prominence_db=4.0,
    max_peaks=12,
):
    """
    Detect prominent peaks above the expected HR fundamental range.

    Uses log-power prominence as a practical peak-enhancement/SNR measure.
    """
    n = len(x)
    nfft = next_pow2(max(8192, 16 * n))

    w = np.hanning(n)
    X = np.fft.rfft(signal.detrend(x) * w, n=nfft)
    power = np.abs(X) ** 2 + 1e-18

    freq_hz = np.fft.rfftfreq(nfft, d=1.0 / fs)
    bpm = freq_hz * 60.0
    db = 10.0 * np.log10(power)

    upper = min(high_max_bpm, 0.95 * fs * 30.0)
    mask = (bpm >= high_min_bpm) & (bpm <= upper)

    idx = np.where(mask)[0]
    if len(idx) < 5:
        return []

    y = db[idx]

    # Require spectral prominence. Minimum spacing of about 6 BPM avoids
    # counting many zero-padding samples from one physical peak.
    bin_per_bpm = nfft / (fs * 60.0)
    min_distance = max(1, int(round(6.0 * bin_per_bpm)))

    peaks, props = signal.find_peaks(
        y,
        prominence=prominence_db,
        distance=min_distance,
    )

    if len(peaks) == 0:
        return []

    result = []
    for j, p in enumerate(peaks):
        gi = idx[p]
        result.append(
            {
                "bpm": float(bpm[gi]),
                "prominence_db": float(props["prominences"][j]),
                "power_db": float(db[gi]),
            }
        )

    result.sort(key=lambda q: q["prominence_db"], reverse=True)
    return result[:max_peaks]


def generate_candidates(peaks, window_id, min_hr=40.0, max_hr=200.0, max_order=12):
    candidates = []

    for peak_id, p in enumerate(peaks):
        fbpm = p["bpm"]

        for order in range(2, max_order + 1):
            fundamental = fbpm / order

            if min_hr <= fundamental <= max_hr:
                candidates.append(
                    {
                        "fundamental": fundamental,
                        "source_peak_bpm": fbpm,
                        "order": order,
                        "prominence_db": p["prominence_db"],
                        "window_id": window_id,
                        "peak_id": peak_id,
                    }
                )

    return candidates


def cluster_candidates(candidates, tolerance=2.5):
    """
    Greedy clustering in BPM.

    Each group is scored by:
      1) number of independent windows supporting it
      2) number of independent source spectral peaks supporting it
      3) smaller cluster radius/spread
      4) higher median frequency if otherwise tied
    """
    if not candidates:
        return []

    vals = sorted(candidates, key=lambda x: x["fundamental"])
    groups = []

    for seed in vals:
        center = seed["fundamental"]
        members = [x for x in vals if abs(x["fundamental"] - center) <= tolerance]

        # Recenter once using median.
        center2 = statistics.median(x["fundamental"] for x in members)
        members = [x for x in vals if abs(x["fundamental"] - center2) <= tolerance]

        bpms = [x["fundamental"] for x in members]
        median_bpm = statistics.median(bpms)
        mean_bpm = statistics.mean(bpms)
        spread = statistics.pstdev(bpms) if len(bpms) > 1 else 999.0
        radius = max(abs(v - median_bpm) for v in bpms) if bpms else 999.0

        unique_windows = len(set(x["window_id"] for x in members))
        unique_sources = len(set((x["window_id"], x["source_peak_bpm"]) for x in members))
        avg_prom = statistics.mean(x["prominence_db"] for x in members)

        g = {
            "members": members,
            "median_bpm": median_bpm,
            "mean_bpm": mean_bpm,
            "spread": spread,
            "radius": radius,
            "windows": unique_windows,
            "sources": unique_sources,
            "avg_prominence_db": avg_prom,
        }

        duplicate = any(
            abs(existing["median_bpm"] - median_bpm) < 0.75
            for existing in groups
        )
        if not duplicate:
            groups.append(g)

    groups.sort(
        key=lambda g: (
            -g["windows"],
            -g["sources"],
            g["radius"],
            g["spread"],
            -g["median_bpm"],
            -g["avg_prominence_db"],
        )
    )
    return groups


def refine_frequency_from_phase(x, fs, coarse_bpm):
    """
    Refine around the selected fundamental using peak +/- one FFT bin,
    inverse FFT and linear phase regression.
    """
    n = len(x)
    nfft = next_pow2(max(8192, 16 * n))

    xx = signal.detrend(x)
    X = np.fft.fft(xx * np.hanning(n), n=nfft)
    freq = np.fft.fftfreq(nfft, d=1.0 / fs)

    target_hz = coarse_bpm / 60.0
    pos_idx = np.where(freq > 0)[0]
    k = pos_idx[np.argmin(np.abs(freq[pos_idx] - target_hz))]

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

    bpm = (slope / (2.0 * np.pi)) * 60.0
    return float(bpm)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("file")
    ap.add_argument("--bin", type=int, required=True)
    ap.add_argument("--rx", type=int, required=True, choices=[1, 2, 3, 4])

    ap.add_argument("--window", type=float, default=10.0)
    ap.add_argument("--step", type=float, default=2.0)

    ap.add_argument("--min-hr", type=float, default=40.0)
    ap.add_argument("--max-hr", type=float, default=200.0)

    ap.add_argument("--high-min", type=float, default=200.0)
    ap.add_argument("--high-max", type=float, default=650.0)

    ap.add_argument("--prominence-db", type=float, default=4.0)
    ap.add_argument("--max-peaks", type=int, default=12)
    ap.add_argument("--max-order", type=int, default=12)
    ap.add_argument("--cluster-tolerance", type=float, default=2.5)
    args = ap.parse_args()

    t, z, approx_range = load_slowtime(args.file, args.bin, args.rx)
    t, z, ngaps, med_dt = longest_segment(t, z)

    fs = 1.0 / med_dt
    tu, phase = uniform_phase(t, z, fs)

    nwin = int(round(args.window * fs))
    nstep = max(1, int(round(args.step * fs)))

    all_candidates = []
    per_window_peaks = []

    wid = 0
    for start in range(0, len(phase) - nwin + 1, nstep):
        stop = start + nwin
        x = phase[start:stop]

        peaks = find_high_frequency_peaks(
            x,
            fs,
            high_min_bpm=args.high_min,
            high_max_bpm=args.high_max,
            prominence_db=args.prominence_db,
            max_peaks=args.max_peaks,
        )

        if peaks:
            per_window_peaks.append((wid, start, stop, peaks))
            all_candidates.extend(
                generate_candidates(
                    peaks,
                    wid,
                    min_hr=args.min_hr,
                    max_hr=args.max_hr,
                    max_order=args.max_order,
                )
            )
        wid += 1

    groups = cluster_candidates(
        all_candidates,
        tolerance=args.cluster_tolerance,
    )

    print("\n" + "=" * 68)
    print("HARMONIC-CANDIDATE HEART-RATE ESTIMATION")
    print("=" * 68)
    print(f"File                     : {args.file}")
    print(f"Target FFT bin           : {args.bin}")
    if approx_range is not None:
        print(f"Approx. target range     : {approx_range:.3f} m")
    print(f"RX                       : {args.rx}")
    print(f"Slow-time sampling rate  : {fs:.4f} Hz")
    print(f"Timing gaps detected     : {ngaps}")
    print(f"Continuous duration      : {tu[-1] - tu[0]:.2f} s")
    print(f"Window / step            : {args.window:.1f} / {args.step:.1f} s")
    print(f"High-harmonic search     : {args.high_min:.1f} to "
          f"{min(args.high_max, 0.95 * fs * 30):.1f} BPM")
    print(f"Peak prominence threshold: {args.prominence_db:.1f} dB")
    print(f"Windows with high peaks  : {len(per_window_peaks)}")
    print(f"Candidate fundamentals   : {len(all_candidates)}")

    if not groups:
        print("\nNo harmonic consensus group was found.")
        print("As a diagnostic only, try --prominence-db 3")
        return

    print("\n" + "=" * 68)
    print("TOP CANDIDATE FUNDAMENTAL CLUSTERS")
    print("=" * 68)

    for i, g in enumerate(groups[:10], 1):
        print(
            f"{i:2d}: {g['median_bpm']:7.2f} BPM | "
            f"windows={g['windows']:3d} | "
            f"sources={g['sources']:3d} | "
            f"radius={g['radius']:5.2f} | "
            f"spread={g['spread']:5.2f} | "
            f"avg prominence={g['avg_prominence_db']:5.2f} dB"
        )

    best = groups[0]
    coarse = best["median_bpm"]

    refined = []
    supporting_windows = sorted(set(m["window_id"] for m in best["members"]))

    for wid, start, stop, peaks in per_window_peaks:
        if wid not in supporting_windows:
            continue

        try:
            bpm = refine_frequency_from_phase(
                phase[start:stop],
                fs,
                coarse,
            )
            if args.min_hr <= bpm <= args.max_hr:
                refined.append(bpm)
        except Exception:
            pass

    if refined:
        final = float(np.median(refined))
        refined_std = float(np.std(refined))
    else:
        final = coarse
        refined_std = float("nan")

    print("\n" + "=" * 68)
    print("FINAL RADAR HEART-RATE RESULT")
    print("=" * 68)
    print(f"Selected coarse cluster  : {coarse:.2f} BPM")
    print(f"Supporting windows       : {best['windows']}")
    print(f"Independent source peaks : {best['sources']}")
    print(f"Cluster radius           : {best['radius']:.2f} BPM")
    print(f"Refined window estimates : {len(refined)}")
    print(f"Final radar HR           : {final:.2f} BPM")
    if np.isfinite(refined_std):
        print(f"Refined estimate std     : {refined_std:.2f} BPM")
    print("Ground truth used        : NO")
    print("=" * 68)


if __name__ == "__main__":
    main()
