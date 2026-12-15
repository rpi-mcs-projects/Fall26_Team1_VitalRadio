#!/usr/bin/env python3
"""
heart_harmonic_cluster_v2_h5.py

Improved Vital-Radio-inspired HR estimator.

Key correction versus the previous version:
- Candidate clusters are formed INSIDE each 10 s window.
- A valid cluster must be supported by >=2 different high-frequency peaks.
- Clusters are ranked by normalized tightness (radius / center), then
  number of independent source peaks, then HIGHER fundamental frequency.
  The high-frequency tie-break rejects lower subharmonic solutions.
- Final HR is the median of the accepted per-window estimates.

Ground truth / EKG is NOT used in selection.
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

        # Drop TinyRad frame/meta sample.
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
    positive = dt[dt > 0]
    if len(positive) == 0:
        raise ValueError("Invalid timestamps.")

    med_dt = float(np.median(positive))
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


def enhanced_high_peaks(
    x, fs,
    high_min_bpm=200.0,
    high_max_bpm=650.0,
    snr_threshold_db=4.0,
    max_peaks=10
):
    """
    Peak enhancement:
    compare each FFT-bin power to nearby background power.
    """
    n = len(x)
    nfft = next_pow2(max(8192, 16 * n))

    xx = signal.detrend(x)
    X = np.fft.rfft(xx * np.hanning(n), n=nfft)
    power = np.abs(X) ** 2 + 1e-18

    freq = np.fft.rfftfreq(nfft, d=1.0 / fs)
    bpm = freq * 60.0

    nyq_bpm = fs * 30.0
    high_max_bpm = min(high_max_bpm, 0.95 * nyq_bpm)

    valid = np.where(
        (bpm >= high_min_bpm) &
        (bpm <= high_max_bpm)
    )[0]

    if len(valid) < 10:
        return []

    db = 10.0 * np.log10(power)

    # Estimate local background around each bin while excluding the
    # immediate peak neighborhood.
    snr = np.full_like(db, -np.inf, dtype=float)

    guard = max(2, int(round((2.0 / 60.0) * nfft / fs)))
    side = max(8, int(round((12.0 / 60.0) * nfft / fs)))

    for k in valid:
        l1 = max(1, k - side)
        l2 = max(1, k - guard)
        r1 = min(len(db) - 1, k + guard + 1)
        r2 = min(len(db), k + side + 1)

        bg = np.r_[db[l1:l2], db[r1:r2]]
        if len(bg) >= 4:
            snr[k] = db[k] - np.median(bg)

    y = snr[valid]

    bins_per_bpm = nfft / (fs * 60.0)
    min_distance = max(1, int(round(6.0 * bins_per_bpm)))

    peaks, _ = signal.find_peaks(
        y,
        height=snr_threshold_db,
        distance=min_distance
    )

    result = []
    for p in peaks:
        k = valid[p]
        result.append({
            "bpm": float(bpm[k]),
            "snr_db": float(snr[k]),
            "bin": int(k),
        })

    result.sort(key=lambda q: q["snr_db"], reverse=True)
    return result[:max_peaks]


def candidate_clusters(peaks, min_hr=40.0, max_hr=200.0,
                       max_order=8, tolerance=2.5):
    candidates = []

    for peak_id, peak in enumerate(peaks):
        p = peak["bpm"]

        for order in range(2, max_order + 1):
            f0 = p / order
            if min_hr <= f0 <= max_hr:
                candidates.append({
                    "bpm": f0,
                    "peak_id": peak_id,
                    "source_bpm": p,
                    "order": order,
                    "snr_db": peak["snr_db"],
                })

    if not candidates:
        return []

    groups = []

    for seed in candidates:
        c0 = seed["bpm"]
        members = [c for c in candidates
                   if abs(c["bpm"] - c0) <= tolerance]

        if len(members) < 2:
            continue

        center = statistics.median(c["bpm"] for c in members)

        members = [c for c in candidates
                   if abs(c["bpm"] - center) <= tolerance]

        # Need at least two DIFFERENT spectral peaks.
        source_ids = set(c["peak_id"] for c in members)
        if len(source_ids) < 2:
            continue

        vals = [c["bpm"] for c in members]
        center = statistics.median(vals)
        radius = max(abs(v - center) for v in vals)
        spread = statistics.pstdev(vals) if len(vals) > 1 else 999.0

        # Normalization matters because dividing by a larger integer
        # mechanically shrinks absolute cluster radius.
        rel_radius = radius / center
        rel_spread = spread / center

        # Count unique harmonic evidence.
        source_count = len(source_ids)
        orders = len(set(c["order"] for c in members))
        mean_snr = statistics.mean(c["snr_db"] for c in members)

        g = {
            "center": center,
            "radius": radius,
            "rel_radius": rel_radius,
            "spread": spread,
            "rel_spread": rel_spread,
            "source_count": source_count,
            "orders": orders,
            "mean_snr": mean_snr,
            "members": members,
        }

        duplicate = any(abs(x["center"] - center) < 0.75 for x in groups)
        if not duplicate:
            groups.append(g)

    # Vital-Radio logic:
    # tight cluster -> more independent harmonic peaks -> prefer HIGHER
    # frequency when subharmonic solutions compete.
    groups.sort(key=lambda g: (
        g["rel_radius"],
        -g["source_count"],
        -g["orders"],
        -g["center"],
        g["rel_spread"],
        -g["mean_snr"],
    ))

    return groups


def select_window_cluster(groups, radius_slack=1.35):
    if not groups:
        return None

    best_rel = groups[0]["rel_radius"]

    # Treat nearly equally-tight groups as competing harmonic/subharmonic
    # solutions. Choose the highest-frequency one, as in Vital-Radio's
    # subharmonic rejection logic.
    near_best = [
        g for g in groups
        if g["rel_radius"] <= max(best_rel * radius_slack, best_rel + 0.002)
    ]

    # First prefer at least 2 independent peaks; already guaranteed.
    # Then prefer more sources, then higher fundamental.
    near_best.sort(key=lambda g: (
        -g["source_count"],
        -g["center"],
        g["rel_radius"],
        -g["mean_snr"],
    ))

    return near_best[0]


def refine_phase(x, fs, coarse_bpm):
    n = len(x)
    nfft = next_pow2(max(8192, 16 * n))

    xx = signal.detrend(x)
    X = np.fft.fft(xx * np.hanning(n), n=nfft)
    freq = np.fft.fftfreq(nfft, d=1.0 / fs)

    target = coarse_bpm / 60.0
    pos = np.where(freq > 0)[0]
    k = pos[np.argmin(abs(freq[pos] - target))]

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


def robust_final(values):
    if not values:
        return None, []

    a = np.asarray(values, dtype=float)
    med = np.median(a)
    mad = np.median(np.abs(a - med))

    if mad < 1e-9:
        keep = np.ones(len(a), dtype=bool)
    else:
        sigma = 1.4826 * mad
        keep = np.abs(a - med) <= 3.0 * sigma

    kept = a[keep]
    if len(kept) == 0:
        kept = a

    return float(np.median(kept)), kept.tolist()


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
    ap.add_argument("--max-peaks", type=int, default=10)
    ap.add_argument("--max-order", type=int, default=8)
    ap.add_argument("--cluster-tolerance", type=float, default=2.5)
    args = ap.parse_args()

    t, z, approx_range = load_slowtime(args.file, args.bin, args.rx)
    t, z, ngaps, med_dt = longest_segment(t, z)

    fs = 1.0 / med_dt
    tu, phase = uniform_phase(t, z, fs)

    nwin = int(round(args.window * fs))
    nstep = max(1, int(round(args.step * fs)))

    estimates = []
    details = []

    window_id = 0

    for start in range(0, len(phase) - nwin + 1, nstep):
        stop = start + nwin
        x = phase[start:stop]

        peaks = enhanced_high_peaks(
            x, fs,
            high_min_bpm=args.high_min,
            high_max_bpm=args.high_max,
            snr_threshold_db=args.snr_threshold,
            max_peaks=args.max_peaks
        )

        groups = candidate_clusters(
            peaks,
            min_hr=args.min_hr,
            max_hr=args.max_hr,
            max_order=args.max_order,
            tolerance=args.cluster_tolerance
        )

        selected = select_window_cluster(groups)
        if selected is None:
            window_id += 1
            continue

        coarse = selected["center"]

        try:
            refined = refine_phase(x, fs, coarse)
        except Exception:
            refined = coarse

        if not (args.min_hr <= refined <= args.max_hr):
            window_id += 1
            continue

        rel_time = (start + stop - 1) / (2.0 * fs)

        estimates.append(refined)
        details.append({
            "time": rel_time,
            "coarse": coarse,
            "refined": refined,
            "sources": selected["source_count"],
            "orders": selected["orders"],
            "radius": selected["radius"],
            "rel_radius": selected["rel_radius"],
            "snr": selected["mean_snr"],
        })

        window_id += 1

    final, kept = robust_final(estimates)

    print("\n" + "=" * 70)
    print("VITAL-RADIO HARMONIC CLUSTER HR ESTIMATION - V2")
    print("=" * 70)
    print(f"File                     : {args.file}")
    print(f"Target FFT bin           : {args.bin}")
    if approx_range is not None:
        print(f"Approx. target range     : {approx_range:.3f} m")
    print(f"RX                       : {args.rx}")
    print(f"Slow-time sampling rate  : {fs:.4f} Hz")
    print(f"Timing gaps detected     : {ngaps}")
    print(f"Continuous duration      : {tu[-1] - tu[0]:.2f} s")
    print(f"Window / step            : {args.window:.1f} / {args.step:.1f} s")
    print(f"High harmonic band       : {args.high_min:.1f} to "
          f"{min(args.high_max, 0.95*fs*30.0):.1f} BPM")
    print(f"Local SNR threshold      : {args.snr_threshold:.1f} dB")
    print(f"Accepted windows         : {len(details)}")

    print("\nAccepted per-window HR estimates:")
    for d in details:
        print(
            f"{d['time']:7.2f} s : "
            f"coarse={d['coarse']:7.2f} | "
            f"refined={d['refined']:7.2f} BPM | "
            f"sources={d['sources']} | "
            f"orders={d['orders']} | "
            f"radius={d['radius']:.2f} | "
            f"relRadius={100*d['rel_radius']:.2f}% | "
            f"SNR={d['snr']:.2f} dB"
        )

    print("\n" + "=" * 70)
    print("FINAL RADAR HEART-RATE RESULT")
    print("=" * 70)

    if final is None:
        print("No reliable HR estimate found.")
        print("Ground truth used        : NO")
        print("=" * 70)
        return

    print(f"Accepted before robust filter : {len(estimates)}")
    print(f"Accepted after robust filter  : {len(kept)}")
    print(f"Final radar HR                : {final:.2f} BPM")
    if len(kept) > 1:
        print(f"Window estimate std           : {np.std(kept):.2f} BPM")
    print("Ground truth used              : NO")
    print("=" * 70)


if __name__ == "__main__":
    main()
