from pathlib import Path
import argparse

import h5py
import numpy as np
import matplotlib.pyplot as plt

from scipy.signal import (
    butter,
    sosfiltfilt,
    detrend,
    welch,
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


def find_continuous_segments(
    time_s,
    gap_factor=3.0
):

    t = (
        time_s
        - time_s[0]
    )

    dt = np.diff(t)

    median_dt = np.median(dt)

    gap_threshold = (
        gap_factor
        * median_dt
    )

    gap_indices = np.where(
        dt > gap_threshold
    )[0]

    segments = []

    start = 0

    for gap in gap_indices:

        stop = gap + 1

        segments.append(
            (start, stop)
        )

        start = stop

    segments.append(
        (
            start,
            len(t)
        )
    )

    return (
        t,
        median_dt,
        gap_threshold,
        gap_indices,
        segments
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
        "--breathing-hz",
        type=float,
        required=True
    )

    parser.add_argument(
        "--ekg-bpm",
        type=float,
        required=True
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
    # Timing analysis
    # ==================================

    (
        t,
        median_dt,
        gap_threshold,
        gap_indices,
        segments
    ) = find_continuous_segments(
        time_s
    )

    fs = (
        1.0 / median_dt
    )

    print()
    print("==============================")
    print("TIMING")
    print("==============================")

    print(
        "Median frame interval:",
        median_dt,
        "s"
    )

    print(
        "Slow-time sampling rate:",
        fs,
        "Hz"
    )

    print(
        "Gap threshold:",
        gap_threshold,
        "s"
    )

    print(
        "Detected timing gaps:",
        len(gap_indices)
    )

    for index in gap_indices:

        print(
            "Gap after frame",
            index,
            ":",
            t[index + 1] - t[index],
            "s"
        )

    # ==================================
    # Heart band
    # ==================================

    low = 0.8
    high = 2.5

    sos = butter(
        4,
        [low, high],
        btype="bandpass",
        fs=fs,
        output="sos"
    )

    # ==================================
    # Process each continuous section
    # independently
    # ==================================

    all_psd = []
    all_weights = []

    freq_axis = None

    print()
    print("==============================")
    print("CONTINUOUS SEGMENTS")
    print("==============================")

    for number, (
        start,
        stop
    ) in enumerate(
        segments,
        start=1
    ):

        segment_t = t[
            start:stop
        ]

        segment_phase = phase[
            start:stop
        ]

        if len(
            segment_t
        ) < 10:

            continue

        duration = (
            segment_t[-1]
            - segment_t[0]
        )

        print(
            f"Segment {number}: "
            f"{duration:.2f} s"
        )

        # Ignore extremely short sections
        if duration < 8:

            print(
                "  -> ignored "
                "(too short)"
            )

            continue

        # ----------------------------------
        # Remove trend separately
        # ----------------------------------

        segment_phase = detrend(
            segment_phase
        )

        # ----------------------------------
        # Uniform time axis for THIS segment
        # ----------------------------------

        uniform_t = np.arange(
            segment_t[0],
            segment_t[-1],
            median_dt
        )

        uniform_phase = np.interp(
            uniform_t,
            segment_t,
            segment_phase
        )

        # ----------------------------------
        # Heart bandpass
        # ----------------------------------

        heart = sosfiltfilt(
            sos,
            uniform_phase
        )

        # ----------------------------------
        # Welch spectrum
        # ----------------------------------

        nperseg = min(
            int(20 * fs),
            len(heart)
        )

        if nperseg < 20:

            continue

        noverlap = (
            nperseg // 2
        )

        frequencies, psd = welch(
            heart,
            fs=fs,
            window="hann",
            nperseg=nperseg,
            noverlap=noverlap,
            nfft=8192
        )

        if freq_axis is None:

            freq_axis = (
                frequencies
            )

        all_psd.append(
            psd
        )

        all_weights.append(
            duration
        )

    if len(all_psd) == 0:

        print(
            "No valid continuous "
            "segments found."
        )

        return

    # ==================================
    # Weighted average PSD
    # ==================================

    all_psd = np.asarray(
        all_psd
    )

    all_weights = np.asarray(
        all_weights
    )

    averaged_psd = np.average(
        all_psd,
        axis=0,
        weights=all_weights
    )

    # ==================================
    # Find ALL candidate peaks
    #
    # IMPORTANT:
    # We do NOT reject breathing
    # harmonics here.
    # ==================================

    valid = np.where(
        (freq_axis >= low)
        &
        (freq_axis <= high)
    )[0]

    local_psd = averaged_psd[
        valid
    ]

    peaks, properties = find_peaks(
        local_psd,
        prominence=(
            np.max(local_psd)
            * 0.02
        )
    )

    candidate_indices = (
        valid[peaks]
    )

    # Strongest first
    candidate_indices = sorted(
        candidate_indices,
        key=lambda i:
        averaged_psd[i],
        reverse=True
    )

    # ==================================
    # EKG ground truth
    #
    # This is NOT used to choose a peak.
    # It is used ONLY for validation.
    # ==================================

    ekg_frequency = (
        args.ekg_bpm
        / 60.0
    )

    print()
    print("==============================")
    print("RADAR HEART CANDIDATES")
    print("==============================")

    print(
        "EKG ground truth:",
        args.ekg_bpm,
        "BPM"
    )

    print(
        "EKG frequency:",
        ekg_frequency,
        "Hz"
    )

    print()

    print(
        "Radar candidates "
        "(strongest first):"
    )

    print()

    for number, index in enumerate(
        candidate_indices[:10],
        start=1
    ):

        frequency = (
            freq_axis[index]
        )

        bpm = (
            frequency * 60
        )

        error = abs(
            bpm
            - args.ekg_bpm
        )

        # --------------------------------
        # Check whether this frequency is
        # near a breathing harmonic.
        #
        # We only LABEL it.
        # We DO NOT reject it.
        # --------------------------------

        harmonic_text = ""

        closest_harmonic = None
        closest_difference = None

        for harmonic in range(
            2,
            13
        ):

            harmonic_frequency = (
                harmonic
                * args.breathing_hz
            )

            difference = abs(
                frequency
                - harmonic_frequency
            )

            if (
                closest_difference is None
                or
                difference
                < closest_difference
            ):

                closest_difference = (
                    difference
                )

                closest_harmonic = (
                    harmonic
                )

        if (
            closest_difference
            < 0.04
        ):

            harmonic_text = (
                f"  <-- near "
                f"{closest_harmonic}x "
                f"breathing harmonic"
            )

        print(
            f"{number:2d}: "
            f"{frequency:.4f} Hz  "
            f"{bpm:6.1f} BPM  "
            f"PSD={averaged_psd[index]:.4e}  "
            f"EKG error={error:5.1f} BPM"
            f"{harmonic_text}"
        )

    # ==================================
    # Candidate closest to EKG
    #
    # Again:
    # validation only
    # ==================================

    if len(
        candidate_indices
    ) > 0:

        closest_index = min(
            candidate_indices,
            key=lambda i:
            abs(
                freq_axis[i]
                - ekg_frequency
            )
        )

        closest_frequency = (
            freq_axis[
                closest_index
            ]
        )

        closest_bpm = (
            closest_frequency
            * 60
        )

        print()
        print(
            "Closest radar candidate "
            "to EKG:"
        )

        print(
            closest_frequency,
            "Hz"
        )

        print(
            closest_bpm,
            "BPM"
        )

        print(
            "Absolute error:",
            abs(
                closest_bpm
                - args.ekg_bpm
            ),
            "BPM"
        )

    print()
    print("==============================")

    # ==================================
    # Plot
    # ==================================

    plt.figure(
        figsize=(12, 6)
    )

    plt.plot(
        freq_axis,
        averaged_psd,
        label="Radar Welch PSD"
    )

    # ----------------------------------
    # Mark strongest radar candidates
    # ----------------------------------

    for number, index in enumerate(
        candidate_indices[:8],
        start=1
    ):

        frequency = (
            freq_axis[index]
        )

        bpm = (
            frequency * 60
        )

        plt.plot(
            frequency,
            averaged_psd[index],
            "o"
        )

        plt.text(
            frequency,
            averaged_psd[index],
            f"{bpm:.0f}"
        )

    # ----------------------------------
    # Ground-truth EKG line
    # ----------------------------------

    plt.axvline(
        ekg_frequency,
        linestyle="--",
        linewidth=2,
        label=(
            f"EKG ground truth "
            f"= {args.ekg_bpm:.1f} BPM"
        )
    )

    plt.xlim(
        0.75,
        2.55
    )

    plt.xlabel(
        "Frequency (Hz)"
    )

    plt.ylabel(
        "Power spectral density"
    )

    plt.title(
        "Radar Heart-Rate Candidates "
        "vs EKG Ground Truth"
    )

    plt.grid(True)

    plt.legend()

    plt.tight_layout()

    plt.savefig(
        "heart_candidates_vs_ekg.png",
        dpi=200
    )

    plt.show()


if __name__ == "__main__":
    main()
    