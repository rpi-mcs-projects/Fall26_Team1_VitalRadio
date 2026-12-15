from pathlib import Path
import argparse

import h5py
import numpy as np
import matplotlib.pyplot as plt

from scipy.signal import (
    butter,
    sosfiltfilt,
    detrend,
    find_peaks
)


C = 299_792_458.0


# =========================================================
# Load TinyRad H5
# =========================================================

def load_h5(path):

    with h5py.File(path, "r") as f:

        raw_flat = f["If"][:]
        time_s = f["Tim"][:]

        N = int(f["BrdCfg/N"][()])
        adc_fs = float(f["BrdCfg/fs"][()])
        f_start = float(f["BrdCfg/FreqStrt"][()])
        f_stop = float(f["BrdCfg/FreqStop"][()])
        t_ramp = float(f["BrdCfg/TimUp"][()])

    raw = raw_flat.reshape(
        raw_flat.shape[0],
        4,
        N
    )

    raw = np.transpose(
        raw,
        (0, 2, 1)
    )

    return (
        raw,
        time_s,
        adc_fs,
        f_start,
        f_stop,
        t_ramp
    )


# =========================================================
# Range FFT
# =========================================================

def range_fft(
    raw,
    adc_fs,
    f_start,
    f_stop,
    t_ramp,
    nfft=2048
):

    # Remove TinyRad frame-counter sample
    x = raw[:, 1:, :].astype(float)

    # Remove DC
    x -= np.mean(
        x,
        axis=1,
        keepdims=True
    )

    # Window
    window = np.hanning(
        x.shape[1]
    )

    # Complex range FFT
    z = np.fft.rfft(
        x * window[None, :, None],
        n=nfft,
        axis=1
    )

    bandwidth = (
        f_stop - f_start
    )

    slope = (
        bandwidth / t_ramp
    )

    beat_frequency = np.fft.rfftfreq(
        nfft,
        d=1 / adc_fs
    )

    ranges = (
        C * beat_frequency
        / (2 * slope)
    )

    return ranges, z


# =========================================================
# Find longest section without a large timestamp gap
# =========================================================

def find_longest_continuous_segment(
    time_s,
    gap_factor=3.0
):

    t = (
        time_s
        - time_s[0]
    )

    dt = np.diff(t)

    median_dt = np.median(
        dt
    )

    threshold = (
        gap_factor
        * median_dt
    )

    gap_indices = np.where(
        dt > threshold
    )[0]

    starts = [0]
    stops = []

    for gap in gap_indices:

        stops.append(
            gap + 1
        )

        starts.append(
            gap + 1
        )

    stops.append(
        len(t)
    )

    segments = list(
        zip(
            starts,
            stops
        )
    )

    longest = max(
        segments,
        key=lambda x:
        t[x[1] - 1]
        - t[x[0]]
    )

    return (
        t,
        median_dt,
        gap_indices,
        longest
    )


# =========================================================
# Measure longest consecutive appearance of a cluster
# =========================================================

def longest_streak(
    window_indices
):

    if len(window_indices) == 0:
        return 0

    longest = 1
    current = 1

    for i in range(
        1,
        len(window_indices)
    ):

        if (
            window_indices[i]
            ==
            window_indices[i - 1] + 1
        ):

            current += 1

        else:

            current = 1

        longest = max(
            longest,
            current
        )

    return longest


# =========================================================
# Build one BPM cluster
# =========================================================

def build_cluster(
    seed_bpm,
    all_windows,
    tolerance=4.0,
    iterations=5
):

    center = seed_bpm

    # -----------------------------------------
    # Refine cluster center using median
    # -----------------------------------------

    for _ in range(
        iterations
    ):

        matched_bpms = []

        for candidates in all_windows:

            if len(candidates) == 0:
                continue

            values = np.array([
                item["bpm"]
                for item in candidates
            ])

            differences = np.abs(
                values - center
            )

            closest = np.argmin(
                differences
            )

            if (
                differences[closest]
                <= tolerance
            ):

                matched_bpms.append(
                    values[closest]
                )

        if len(
            matched_bpms
        ) == 0:

            return None

        new_center = float(
            np.median(
                matched_bpms
            )
        )

        if abs(
            new_center
            - center
        ) < 1e-6:

            center = new_center
            break

        center = new_center

    # -----------------------------------------
    # Final matching using refined center
    # -----------------------------------------

    matched_bpms = []
    matched_ranks = []
    matched_windows = []

    for window_index, candidates in enumerate(
        all_windows
    ):

        if len(
            candidates
        ) == 0:

            continue

        values = np.array([
            item["bpm"]
            for item in candidates
        ])

        differences = np.abs(
            values - center
        )

        closest = np.argmin(
            differences
        )

        if (
            differences[closest]
            <= tolerance
        ):

            candidate = candidates[
                closest
            ]

            matched_bpms.append(
                candidate["bpm"]
            )

            matched_ranks.append(
                candidate["rank"]
            )

            matched_windows.append(
                window_index
            )

    if len(
        matched_bpms
    ) == 0:

        return None

    matched_bpms = np.asarray(
        matched_bpms
    )

    # -----------------------------------------
    # Persistence metrics
    # -----------------------------------------

    hits = len(
        matched_bpms
    )

    persistence = (
        hits
        / len(all_windows)
    )

    # Rank 1 contributes 1.0
    # Rank 2 contributes 0.5
    # Rank 3 contributes 0.333...
    rank_score = np.mean([
        1.0 / rank
        for rank in matched_ranks
    ])

    spread = np.std(
        matched_bpms
    )

    streak = longest_streak(
        matched_windows
    )

    final_bpm = float(
        np.median(
            matched_bpms
        )
    )

    return {
        "center": final_bpm,
        "hits": hits,
        "persistence": persistence,
        "rank_score": rank_score,
        "spread": spread,
        "streak": streak,
        "matched_bpms": matched_bpms,
        "matched_windows": matched_windows,
        "matched_ranks": matched_ranks
    }


# =========================================================
# Main
# =========================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "file",
        type=Path
    )

    parser.add_argument(
        "--bin",
        type=int,
        required=True
    )

    parser.add_argument(
        "--rx",
        type=int,
        required=True
    )

    parser.add_argument(
        "--ekg-bpm",
        type=float,
        default=None,
        help=(
            "Optional ground truth. "
            "Used only for validation, "
            "never for radar selection."
        )
    )

    parser.add_argument(
        "--cluster-tolerance",
        type=float,
        default=4.0
    )

    args = parser.parse_args()

    # =====================================================
    # Load radar
    # =====================================================

    (
        raw,
        time_s,
        adc_fs,
        f_start,
        f_stop,
        t_ramp
    ) = load_h5(
        args.file
    )

    ranges, fft_data = range_fft(
        raw,
        adc_fs,
        f_start,
        f_stop,
        t_ramp
    )

    z = fft_data[
        :,
        args.bin,
        args.rx - 1
    ]

    phase = np.unwrap(
        np.angle(z)
    )

    # =====================================================
    # Timing
    # =====================================================

    (
        t,
        median_dt,
        gap_indices,
        segment
    ) = find_longest_continuous_segment(
        time_s
    )

    fs = (
        1.0
        / median_dt
    )

    start, stop = segment

    segment_t = t[
        start:stop
    ]

    segment_phase = phase[
        start:stop
    ]

    segment_phase = detrend(
        segment_phase
    )

    # =====================================================
    # Uniform slow-time grid
    # =====================================================

    t_uniform = np.arange(
        segment_t[0],
        segment_t[-1],
        median_dt
    )

    phase_uniform = np.interp(
        t_uniform,
        segment_t,
        segment_phase
    )

    # =====================================================
    # Heart band
    #
    # 40 - 200 BPM
    # =====================================================

    low_hz = (
        40.0 / 60.0
    )

    high_hz = (
        200.0 / 60.0
    )

    sos = butter(
        4,
        [low_hz, high_hz],
        btype="bandpass",
        fs=fs,
        output="sos"
    )

    heart_signal = sosfiltfilt(
        sos,
        phase_uniform
    )

    # =====================================================
    # Sliding 10-second windows
    # =====================================================

    window_seconds = 10.0
    step_seconds = 2.0

    window_samples = int(
        window_seconds
        * fs
    )

    step_samples = int(
        step_seconds
        * fs
    )

    all_windows = []
    window_times = []

    print()
    print("==============================")
    print("RADAR WINDOW CANDIDATES")
    print("==============================")

    print(
        "Selected range:",
        ranges[args.bin],
        "m"
    )

    print(
        "Selected RX:",
        args.rx
    )

    print(
        "Slow-time rate:",
        fs,
        "Hz"
    )

    print(
        "Timing gaps:",
        len(gap_indices)
    )

    print(
        "Clean segment duration:",
        t_uniform[-1]
        - t_uniform[0],
        "s"
    )

    print()

    for start_index in range(
        0,
        len(heart_signal)
        - window_samples + 1,
        step_samples
    ):

        stop_index = (
            start_index
            + window_samples
        )

        x = heart_signal[
            start_index:stop_index
        ]

        w = np.hanning(
            len(x)
        )

        spectrum = np.abs(
            np.fft.rfft(
                x * w,
                n=8192
            )
        )

        frequencies = np.fft.rfftfreq(
            8192,
            d=1 / fs
        )

        valid = np.where(
            (frequencies >= low_hz)
            &
            (frequencies <= high_hz)
        )[0]

        local_spectrum = spectrum[
            valid
        ]

        peaks, _ = find_peaks(
            local_spectrum,
            prominence=(
                np.max(local_spectrum)
                * 0.05
            )
        )

        candidate_indices = (
            valid[peaks]
        )

        # Strongest spectral candidates first
        candidate_indices = sorted(
            candidate_indices,
            key=lambda i:
            spectrum[i],
            reverse=True
        )

        # Keep top 5
        candidates = []

        for rank, index in enumerate(
            candidate_indices[:5],
            start=1
        ):

            frequency = (
                frequencies[index]
            )

            bpm = (
                frequency * 60
            )

            candidates.append({
                "bpm": bpm,
                "frequency": frequency,
                "rank": rank,
                "magnitude": spectrum[index]
            })

        center_time = (
            t_uniform[start_index]
            +
            t_uniform[
                stop_index - 1
            ]
        ) / 2

        all_windows.append(
            candidates
        )

        window_times.append(
            center_time
        )

        text = ", ".join([
            f"{c['bpm']:.1f}"
            for c in candidates
        ])

        print(
            f"{center_time:6.1f} s : "
            f"{text} BPM"
        )

    # =====================================================
    # Create candidate cluster seeds
    # =====================================================

    seeds = []

    for candidates in all_windows:

        for candidate in candidates:

            seeds.append(
                candidate["bpm"]
            )

    clusters = []

    for seed in seeds:

        cluster = build_cluster(
            seed,
            all_windows,
            tolerance=args.cluster_tolerance
        )

        if cluster is not None:

            clusters.append(
                cluster
            )

    # =====================================================
    # Sort clusters
    #
    # Selection order:
    #
    # 1. Most windows
    # 2. Longest consecutive streak
    # 3. Better average spectral rank
    # 4. Smaller BPM spread
    # =====================================================

    clusters = sorted(
        clusters,
        key=lambda c: (
            -c["hits"],
            -c["streak"],
            -c["rank_score"],
            c["spread"]
        )
    )

    # =====================================================
    # Remove duplicate clusters
    # =====================================================

    unique_clusters = []

    for cluster in clusters:

        duplicate = False

        for existing in unique_clusters:

            if abs(
                cluster["center"]
                -
                existing["center"]
            ) < args.cluster_tolerance:

                duplicate = True
                break

        if not duplicate:

            unique_clusters.append(
                cluster
            )

    if len(
        unique_clusters
    ) == 0:

        print(
            "No persistent heart-rate "
            "clusters found."
        )

        return

    # =====================================================
    # RADAR-ONLY SELECTION
    # =====================================================

    selected = (
        unique_clusters[0]
    )

    selected_bpm = (
        selected["center"]
    )

    # =====================================================
    # Print clusters
    # =====================================================

    print()
    print("==============================")
    print("PERSISTENT HEART-RATE CLUSTERS")
    print("==============================")

    for number, cluster in enumerate(
        unique_clusters[:8],
        start=1
    ):

        print(
            f"{number}: "
            f"{cluster['center']:.2f} BPM  | "
            f"windows={cluster['hits']}/"
            f"{len(all_windows)}  | "
            f"persistence="
            f"{100*cluster['persistence']:.1f}%  | "
            f"streak={cluster['streak']}  | "
            f"rank score="
            f"{cluster['rank_score']:.3f}  | "
            f"spread="
            f"{cluster['spread']:.2f} BPM"
        )

    print()
    print("==============================")
    print("AUTOMATIC RADAR RESULT")
    print("==============================")

    print(
        "Selected radar heart rate:",
        selected_bpm,
        "BPM"
    )

    print(
        "Detected in:",
        selected["hits"],
        "of",
        len(all_windows),
        "windows"
    )

    print(
        "Persistence:",
        100
        * selected["persistence"],
        "%"
    )

    print(
        "Longest consecutive streak:",
        selected["streak"],
        "windows"
    )

    print(
        "Cluster spread:",
        selected["spread"],
        "BPM"
    )

    # =====================================================
    # EKG validation ONLY
    # =====================================================

    if args.ekg_bpm is not None:

        error = abs(
            selected_bpm
            - args.ekg_bpm
        )

        print()
        print(
            "EKG ground truth:",
            args.ekg_bpm,
            "BPM"
        )

        print(
            "Absolute error:",
            error,
            "BPM"
        )

    print()
    print("==============================")

    # =====================================================
    # Plot
    # =====================================================

    plt.figure(
        figsize=(12, 6)
    )

    # Plot all candidate points
    for window_index, candidates in enumerate(
        all_windows
    ):

        for candidate in candidates:

            plt.scatter(
                window_times[
                    window_index
                ],
                candidate["bpm"],
                alpha=0.35
            )

    # Selected radar result
    plt.axhline(
        selected_bpm,
        linestyle="-",
        linewidth=2,
        label=(
            f"Automatic radar HR "
            f"= {selected_bpm:.1f} BPM"
        )
    )

    # Ground truth is ONLY shown for validation
    if args.ekg_bpm is not None:

        plt.axhline(
            args.ekg_bpm,
            linestyle="--",
            linewidth=2,
            label=(
                f"EKG ground truth "
                f"= {args.ekg_bpm:.1f} BPM"
            )
        )

    plt.xlabel(
        "Time (s)"
    )

    plt.ylabel(
        "Heart-rate candidate (BPM)"
    )

    plt.title(
        "Automatic Persistent "
        "Heart-Rate Selection"
    )

    plt.ylim(
        40,
        200
    )

    plt.grid(True)

    plt.legend()

    plt.tight_layout()

    plt.savefig(
        "automatic_heart_selection.png",
        dpi=200
    )

    plt.show()


if __name__ == "__main__":
    main()