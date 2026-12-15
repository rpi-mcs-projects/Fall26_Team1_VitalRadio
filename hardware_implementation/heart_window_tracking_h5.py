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


def range_fft(
    raw,
    adc_fs,
    f_start,
    f_stop,
    t_ramp,
    nfft=2048
):

    x = raw[:, 1:, :].astype(float)

    x -= np.mean(
        x,
        axis=1,
        keepdims=True
    )

    window = np.hanning(
        x.shape[1]
    )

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


def find_longest_continuous_segment(
    time_s,
    gap_factor=3.0
):

    t = (
        time_s
        - time_s[0]
    )

    dt = np.diff(t)

    median_dt = np.median(dt)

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
        longest
    )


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
        default=None
    )

    args = parser.parse_args()

    # ==================================
    # Load radar
    # ==================================

    (
        raw,
        time_s,
        adc_fs,
        f_start,
        f_stop,
        t_ramp
    ) = load_h5(args.file)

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

    # ==================================
    # Find longest clean timing section
    # ==================================

    (
        t,
        median_dt,
        segment
    ) = find_longest_continuous_segment(
        time_s
    )

    fs = (
        1.0 / median_dt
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

    # ==================================
    # Uniform sampling
    # ==================================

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

    # ==================================
    # Heart-rate band
    #
    # Similar to Vital-Radio:
    # approximately 40 - 200 BPM
    # ==================================

    low_hz = (
        40 / 60
    )

    high_hz = (
        200 / 60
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

    # ==================================
    # Sliding windows
    # ==================================

    window_seconds = 10.0

    # Use 2-second steps for now.
    #
    # Vital-Radio used much more
    # heavily overlapping windows.
    # This simpler step makes our
    # debugging output easier to read.
    step_seconds = 2.0

    window_samples = int(
        window_seconds
        * fs
    )

    step_samples = int(
        step_seconds
        * fs
    )

    results = []

    print()
    print("==============================")
    print("10-SECOND HEART WINDOWS")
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

        # ------------------------------
        # Hanning window
        # ------------------------------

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

        # ------------------------------
        # LOCAL peaks only
        # ------------------------------

        peaks, properties = find_peaks(
            local_spectrum,
            prominence=(
                np.max(local_spectrum)
                * 0.05
            )
        )

        candidate_indices = (
            valid[peaks]
        )

        candidate_indices = sorted(
            candidate_indices,
            key=lambda i:
            spectrum[i],
            reverse=True
        )

        center_time = (
            t_uniform[start_index]
            +
            t_uniform[stop_index - 1]
        ) / 2

        candidates = []

        for index in candidate_indices[
            :5
        ]:

            frequency = (
                frequencies[index]
            )

            bpm = (
                frequency * 60
            )

            candidates.append(
                bpm
            )

        results.append(
            (
                center_time,
                candidates
            )
        )

        text = ", ".join(
            f"{bpm:.1f}"
            for bpm in candidates
        )

        print(
            f"{center_time:6.1f} s : "
            f"{text} BPM"
        )

    # ==================================
    # Plot candidate tracks
    # ==================================

    plt.figure(
        figsize=(12, 6)
    )

    for rank in range(5):

        times = []
        bpms = []

        for (
            center_time,
            candidates
        ) in results:

            if len(
                candidates
            ) > rank:

                times.append(
                    center_time
                )

                bpms.append(
                    candidates[
                        rank
                    ]
                )

        if len(times) > 0:

            plt.scatter(
                times,
                bpms,
                label=(
                    f"Candidate rank "
                    f"{rank + 1}"
                )
            )

    # ----------------------------------
    # Ground truth shown ONLY for
    # validation, not for selection.
    # ----------------------------------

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
        "Radar candidate heart rate "
        "(BPM)"
    )

    plt.title(
        "Radar Heart-Rate Candidates "
        "Across 10-Second Windows"
    )

    plt.ylim(
        40,
        200
    )

    plt.grid(True)

    plt.legend()

    plt.tight_layout()

    plt.savefig(
        "heart_window_candidates.png",
        dpi=200
    )

    plt.show()


if __name__ == "__main__":
    main()