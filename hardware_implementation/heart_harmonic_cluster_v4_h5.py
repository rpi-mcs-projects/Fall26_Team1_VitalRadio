#!/usr/bin/env python3
"""
heart_harmonic_cluster_v3_h5.py

Improved HR estimator for the TinyRad recordings.

Main improvements over V2
-------------------------
1. Uses high-frequency peaks above 200 BPM.
2. Generates candidate HR fundamentals by integer division.
3. Requires support from DIFFERENT harmonic orders.
4. Strongly prefers LOW-ORDER heart-harmonic evidence (2nd and 3rd).
5. Produces one HR candidate per 10 s window.
6. Clusters those window estimates over time and selects the most
   persistent, stable temporal HR track.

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

        rw = np.hanning(x.shape[1])
        X = np.fft.fft(x * rw[None, :], n=nfft_range, axis=1)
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

    med_dt = float(np.median(valid))
    gaps = np.where(dt > 3.0 * med_dt)[0]

    starts = np.r_[0, gaps + 1]
    ends = np.r_[gaps + 1, len(t)]
    k = int(np.argmax(ends - starts))
    a, b = int(starts[k]), int(ends[k])

    return t[a:b], z[a:b], len(gaps), med_dt


def uniform_phase(t, z, fs):
    p = np.unwrap(np.angle(z))
    p = signal.detrend(p)

    tu = np.arange(t[0], t[-1], 1.0 / fs)
    pu = np.interp(tu, t, p)
    return tu, pu


def next_pow2(n):
    p = 1
    while p < n:
        p *= 2
    return p


def detect_high_peaks(x, fs, min_bpm=200.0, max_bpm=650.0,
                      snr_threshold=4.0, max_peaks=12):
    n = len(x)
    nfft = next_pow2(max(8192, 16 * n))

    xx = signal.detrend(x)
    X = np.fft.rfft(xx * np.hanning(n), n=nfft)
    power = np.abs(X)**2 + 1e-18

    freq = np.fft.rfftfreq(nfft, d=1.0/fs)
    bpm = freq * 60.0
    db = 10.0*np.log10(power)

    max_bpm = min(max_bpm, 0.95 * fs * 30.0)
    valid = np.where((bpm >= min_bpm) & (bpm <= max_bpm))[0]

    if len(valid) < 10:
        return []

    snr = np.full(len(db), -np.inf)

    bins_per_bpm = nfft / (fs * 60.0)
    guard = max(2, int(round(2.0 * bins_per_bpm)))
    side = max(10, int(round(15.0 * bins_per_bpm)))

    for k in valid:
        bg = []
        a = max(1, k-side)
        b = max(1, k-guard)
        c = min(len(db), k+guard+1)
        d = min(len(db), k+side+1)

        if b > a:
            bg.extend(db[a:b])
        if d > c:
            bg.extend(db[c:d])

        if len(bg) >= 6:
            snr[k] = db[k] - np.median(bg)

    y = snr[valid]
    min_distance = max(1, int(round(6.0 * bins_per_bpm)))

    peaks, props = signal.find_peaks(
        y,
        height=snr_threshold,
        distance=min_distance
    )

    result = []
    for p in peaks:
        k = valid[p]
        result.append({
            "bpm": float(bpm[k]),
            "snr": float(snr[k]),
            "bin": int(k),
        })

    result.sort(key=lambda q: q["snr"], reverse=True)
    return result[:max_peaks]


def make_candidate_groups(peaks, min_hr=40.0, max_hr=200.0,
                          max_order=6, tolerance=2.5):
    candidates = []

    for peak_id, peak in enumerate(peaks):
        for order in range(2, max_order+1):
            f0 = peak["bpm"] / order
            if min_hr <= f0 <= max_hr:
                candidates.append({
                    "bpm": f0,
                    "order": order,
                    "peak_id": peak_id,
                    "source_bpm": peak["bpm"],
                    "snr": peak["snr"],
                })

    groups = []

    for seed in candidates:
        center0 = seed["bpm"]
        members = [c for c in candidates
                   if abs(c["bpm"] - center0) <= tolerance]

        if len(members) < 2:
            continue

        center = statistics.median(c["bpm"] for c in members)
        members = [c for c in candidates
                   if abs(c["bpm"] - center) <= tolerance]

        unique_peaks = set(c["peak_id"] for c in members)
        unique_orders = set(c["order"] for c in members)

        # Need at least 2 different spectral peaks and 2 different
        # harmonic orders. This prevents trivial low-frequency solutions.
        if len(unique_peaks) < 2 or len(unique_orders) < 2:
            continue

        vals = [c["bpm"] for c in members]
        center = statistics.median(vals)
        radius = max(abs(v-center) for v in vals)
        spread = statistics.pstdev(vals)

        low_order_members = [c for c in members if c["order"] <= 3]
        low_order_peaks = len(set(c["peak_id"] for c in low_order_members))
        has_order2 = any(c["order"] == 2 for c in members)
        has_order3 = any(c["order"] == 3 for c in members)
        avg_order = statistics.mean(c["order"] for c in members)
        mean_snr = statistics.mean(c["snr"] for c in members)

        g = {
            "center": center,
            "radius": radius,
            "rel_radius": radius / center,
            "spread": spread,
            "source_count": len(unique_peaks),
            "order_count": len(unique_orders),
            "low_order_peaks": low_order_peaks,
            "has_order2": has_order2,
            "has_order3": has_order3,
            "avg_order": avg_order,
            "mean_snr": mean_snr,
            "members": members,
        }

        duplicate = any(abs(x["center"]-center) < 0.75 for x in groups)
        if not duplicate:
            groups.append(g)

    # Primary evidence:
    # 1) both order-2 and order-3 support
    # 2) number of low-order source peaks
    # 3) cluster tightness
    # 4) total independent peaks
    # 5) lower average harmonic order
    # 6) higher candidate frequency to reject subharmonics
    groups.sort(key=lambda g: (
        -(1 if (g["has_order2"] and g["has_order3"]) else 0),
        -g["low_order_peaks"],
        g["rel_radius"],
        -g["source_count"],
        g["avg_order"],
        -g["center"],
        -g["mean_snr"],
    ))

    return groups


def refine_phase(x, fs, coarse_bpm):
    n = len(x)
    nfft = next_pow2(max(8192, 16*n))

    X = np.fft.fft(signal.detrend(x)*np.hanning(n), n=nfft)
    freq = np.fft.fftfreq(nfft, d=1.0/fs)

    target = coarse_bpm/60.0
    pos = np.where(freq > 0)[0]
    k = pos[np.argmin(np.abs(freq[pos]-target))]

    keep = np.zeros(nfft, dtype=complex)
    for kk in (k-1, k, k+1):
        if 1 <= kk < nfft//2:
            keep[kk] = X[kk]

    s = np.fft.ifft(keep)
    phi = np.unwrap(np.angle(s))
    tt = np.arange(nfft)/fs

    lo = int(0.10*nfft)
    hi = int(0.90*nfft)
    slope, _ = np.polyfit(tt[lo:hi], phi[lo:hi], 1)

    return float(slope/(2*np.pi)*60.0)


def cluster_temporal_estimates(estimates, tolerance=5.0):
    if not estimates:
        return []

    groups = []

    for seed in estimates:
        center0 = seed["refined"]
        members = [e for e in estimates
                   if abs(e["refined"]-center0) <= tolerance]

        center = statistics.median(e["refined"] for e in members)
        members = [e for e in estimates
                   if abs(e["refined"]-center) <= tolerance]

        vals = [e["refined"] for e in members]
        center = statistics.median(vals)
        spread = statistics.pstdev(vals) if len(vals)>1 else 999.0

        # longest consecutive accepted-window sequence
        ids = sorted(e["window_id"] for e in members)
        longest = 1
        cur = 1
        for a,b in zip(ids[:-1], ids[1:]):
            if b == a+1:
                cur += 1
                longest = max(longest, cur)
            else:
                cur = 1

        low_order_strength = statistics.mean(
            e["low_order_peaks"] for e in members
        )

        both23_fraction = statistics.mean(
            1.0 if e["has_order2"] and e["has_order3"] else 0.0
            for e in members
        )

        g = {
            "center": center,
            "members": members,
            "windows": len(members),
            "streak": longest,
            "spread": spread,
            "low_order_strength": low_order_strength,
            "both23_fraction": both23_fraction,
        }

        duplicate = any(abs(x["center"]-center) < 1.0 for x in groups)
        if not duplicate:
            groups.append(g)

    # Final temporal-track ranking:
    # 1) strongest 2nd+3rd harmonic support
    # 2) tightest/stablest BPM cluster
    # 3) longest consecutive streak
    # 4) number of supporting windows
    # 5) low-order harmonic strength
    #
    # This prevents a very common low-frequency/breathing-related track
    # from beating a cleaner heartbeat track simply because it appears
    # in more windows.
    groups.sort(key=lambda g: (
        -g["both23_fraction"],
        g["spread"],
        -g["streak"],
        -g["windows"],
        -g["low_order_strength"],
        -g["center"],
    ))

    return groups


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("file")
    ap.add_argument("--bin", type=int, required=True)
    ap.add_argument("--rx", type=int, required=True, choices=[1,2,3,4])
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

    t, z, approx_range = load_slowtime(args.file, args.bin, args.rx)
    t, z, ngaps, med_dt = longest_segment(t, z)

    fs = 1.0/med_dt
    tu, phase = uniform_phase(t, z, fs)

    nwin = int(round(args.window*fs))
    nstep = max(1, int(round(args.step*fs)))

    estimates = []
    wid = 0

    for start in range(0, len(phase)-nwin+1, nstep):
        stop = start+nwin
        x = phase[start:stop]

        peaks = detect_high_peaks(
            x, fs,
            min_bpm=args.high_min,
            max_bpm=args.high_max,
            snr_threshold=args.snr_threshold,
            max_peaks=args.max_peaks,
        )

        groups = make_candidate_groups(
            peaks,
            min_hr=args.min_hr,
            max_hr=args.max_hr,
            max_order=args.max_order,
            tolerance=args.cluster_tolerance,
        )

        if not groups:
            wid += 1
            continue

        best = groups[0]
        coarse = best["center"]

        try:
            refined = refine_phase(x, fs, coarse)
        except Exception:
            refined = coarse

        if args.min_hr <= refined <= args.max_hr:
            estimates.append({
                "window_id": wid,
                "time": (start+stop-1)/(2.0*fs),
                "coarse": coarse,
                "refined": refined,
                "low_order_peaks": best["low_order_peaks"],
                "has_order2": best["has_order2"],
                "has_order3": best["has_order3"],
                "radius": best["radius"],
                "rel_radius": best["rel_radius"],
                "source_count": best["source_count"],
            })

        wid += 1

    tracks = cluster_temporal_estimates(
        estimates,
        tolerance=args.track_tolerance
    )

    print("\n" + "="*72)
    print("LOW-ORDER HARMONIC + TEMPORAL HR ESTIMATION - V4")
    print("="*72)
    print(f"File                     : {args.file}")
    print(f"Target FFT bin           : {args.bin}")
    if approx_range is not None:
        print(f"Approx. target range     : {approx_range:.3f} m")
    print(f"RX                       : {args.rx}")
    print(f"Slow-time sampling rate  : {fs:.4f} Hz")
    print(f"Timing gaps detected     : {ngaps}")
    print(f"Continuous duration      : {tu[-1]-tu[0]:.2f} s")
    print(f"Accepted window estimates: {len(estimates)}")
    print("Ground truth used        : NO")

    print("\nPer-window estimates:")
    for e in estimates:
        tag = ""
        if e["has_order2"] and e["has_order3"]:
            tag = " [2nd+3rd]"
        print(
            f"{e['time']:7.2f} s : "
            f"coarse={e['coarse']:7.2f} | "
            f"refined={e['refined']:7.2f} BPM | "
            f"lowOrderPeaks={e['low_order_peaks']} | "
            f"sources={e['source_count']}"
            f"{tag}"
        )

    print("\n" + "="*72)
    print("TEMPORAL HR TRACKS")
    print("="*72)

    for i,g in enumerate(tracks[:8],1):
        print(
            f"{i}: {g['center']:.2f} BPM | "
            f"windows={g['windows']} | "
            f"streak={g['streak']} | "
            f"spread={g['spread']:.2f} | "
            f"2nd+3rd fraction={100*g['both23_fraction']:.1f}% | "
            f"low-order strength={g['low_order_strength']:.2f}"
        )

    print("\n" + "="*72)
    print("FINAL RADAR HEART-RATE RESULT")
    print("="*72)

    if not tracks:
        print("No stable HR track found.")
    else:
        best = tracks[0]
        print(f"Final radar HR           : {best['center']:.2f} BPM")
        print(f"Supporting windows       : {best['windows']}")
        print(f"Longest streak           : {best['streak']}")
        print(f"Track spread             : {best['spread']:.2f} BPM")
        print(f"2nd+3rd support          : {100*best['both23_fraction']:.1f}%")
        print(f"Low-order harmonic score : {best['low_order_strength']:.2f}")
        if best["both23_fraction"] < 0.8:
            print("Reliability              : LOW (weak 2nd+3rd harmonic support)")
        elif best["spread"] > 4.0:
            print("Reliability              : LOW (track spread is large)")
        else:
            print("Reliability              : GOOD")

    print("Ground truth used        : NO")
    print("="*72)


if __name__ == "__main__":
    main()
