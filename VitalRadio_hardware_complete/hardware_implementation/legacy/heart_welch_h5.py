from pathlib import Path
import argparse

import h5py
import numpy as np
import matplotlib.pyplot as plt

from signal_preprocessing import keep_longest_segment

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

    frequencies = np.fft.rfftfreq(
        nfft,
        d=1 / adc_fs
    )

    ranges = (
        C * frequencies
        / (2 * slope)
    )

    return ranges, z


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
        default=None
    )

    args = parser.parse_args()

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

    # ----------------------------------
    # Complex slow-time signal
    # ----------------------------------

    z = fft_data[
        :,
        args.bin,
        args.rx - 1
    ]

    original_start = time_s[0]
    z, time_s = keep_longest_segment(z, time_s)

    phase = np.unwrap(
        np.angle(z)
    )

    phase = detrend(
        phase
    )

    # ----------------------------------
    # Real timestamps
    # ----------------------------------

    t_original = (
        time_s - time_s[0]
    )

    median_dt = np.median(
        np.diff(t_original)
    )

    fs = (
        1.0 / median_dt
    )

    t_uniform = np.arange(
        0,
        t_original[-1],
        median_dt
    )

    phase_uniform = np.interp(
        t_uniform,
        t_original,
        phase
    )

    # ----------------------------------
    # Heart band
    # ----------------------------------

    low = 0.8
    high = 2.5

    sos = butter(
        4,
        [low, high],
        btype="bandpass",
        fs=fs,
        output="sos"
    )

    heart = sosfiltfilt(
        sos,
        phase_uniform
    )

    # ----------------------------------
    # Welch power spectrum
    #
    # Approximately 30-second segments
    # with 50% overlap
    # ----------------------------------

    nperseg = min(int(30 * fs), len(heart))

    noverlap = (
        nperseg // 2
    )

    f, psd = welch(
        heart,
        fs=fs,
        window="hann",
        nperseg=nperseg,
        noverlap=noverlap,
        nfft=4096
    )

    # ----------------------------------
    # Heart-rate search region
    # ----------------------------------

    valid = (
        (f >= low)
        &
        (f <= high)
    )

    valid_indices = np.where(
        valid
    )[0]

    local_psd = psd[
        valid_indices
    ]

    peaks, _ = find_peaks(
        local_psd
    )

    candidates = (
        valid_indices[peaks]
    )

    candidates = sorted(
        candidates,
        key=lambda i: psd[i],
        reverse=True
    )

    # ----------------------------------
    # Reject breathing harmonics
    # ----------------------------------

    accepted = []
    rejected = {}

    for candidate in candidates:

        frequency = f[
            candidate
        ]

        reject = False

        if args.breathing_hz is not None:

            for harmonic in range(
                2,
                12
            ):

                harmonic_frequency = (
                    harmonic
                    * args.breathing_hz
                )

                if abs(
                    frequency
                    - harmonic_frequency
                ) < 0.04:

                    reject = True
                    rejected[candidate] = harmonic
                    break

        if not reject:

            accepted.append(
                candidate
            )

    # ----------------------------------
    # Show strongest candidates
    # ----------------------------------

    print()
    print("==============================")
    print("WELCH HEART-RATE ANALYSIS")
    print("==============================")

    print("Valid frames:", len(time_s))
    print("Valid duration:", time_s[-1] - time_s[0], "s")
    print("Segment start/end (s):", time_s[0] - original_start,
          time_s[-1] - original_start)
    print("Welch segment duration:", nperseg / fs, "s")
    print("Welch segments:", 1 + (len(heart) - nperseg) // (nperseg - noverlap))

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

    if args.breathing_hz is not None:

        print(
            "Breathing frequency:",
            args.breathing_hz,
            "Hz"
        )

    print()
    print(
        "Strongest non-breathing candidates:"
    )

    for number, index in enumerate(
        accepted[:5],
        start=1
    ):

        frequency = f[index]
        bpm = frequency * 60

        print(
            f"{number}: "
            f"{frequency:.4f} Hz "
            f"= {bpm:.1f} BPM "
            f"(PSD={psd[index]:.4e})"
        )

    print("\nAll spectral peaks in the heart band (ranked by PSD):")
    for index in candidates:
        frequency = f[index]
        status = (f"rejected: breathing harmonic {rejected[index]}"
                  if index in rejected else "accepted")
        print(f"{frequency:.4f} Hz = {frequency * 60:.1f} BPM "
              f"(PSD={psd[index]:.4e}) | {status}")

    if len(accepted) == 0:

        print(
            "No valid heart-rate peak found."
        )

        return

    best = accepted[0]

    heart_frequency = f[
        best
    ]

    heart_rate = (
        heart_frequency * 60
    )

    print()
    print(
        "Selected heart frequency:",
        heart_frequency,
        "Hz"
    )

    print(
        "Selected heart rate:",
        heart_rate,
        "BPM"
    )

    print("==============================")

    # ----------------------------------
    # Plot
    # ----------------------------------

    plt.figure(
        figsize=(10, 5)
    )

    plt.plot(
        f,
        psd
    )

    plt.axvline(
        heart_frequency,
        linestyle="--",
        label=(
            f"{heart_frequency:.3f} Hz "
            f"= {heart_rate:.1f} BPM"
        )
    )

    # Mark breathing harmonics
    if args.breathing_hz is not None:

        for harmonic in range(
            2,
            12
        ):

            harmonic_frequency = (
                harmonic
                * args.breathing_hz
            )

            if (
                low
                <= harmonic_frequency
                <= high
            ):

                plt.axvline(
                    harmonic_frequency,
                    linestyle=":",
                    alpha=0.4
                )

    if accepted:
        plt.scatter(f[accepted], psd[accepted], s=22, marker="o",
                    label="Accepted peaks", zorder=3)
    if rejected:
        rejected_indices = list(rejected)
        plt.scatter(f[rejected_indices], psd[rejected_indices], s=30,
                    marker="x", label="Rejected harmonics", zorder=3)

    plt.xlim(
        0.7,
        2.6
    )

    plt.xlabel(
        "Frequency (Hz)"
    )

    plt.ylabel(
        "Power spectral density"
    )

    plt.title(
        "Welch Heart-Rate Spectrum"
    )

    plt.grid(True)

    plt.legend()

    plt.tight_layout()

    plt.savefig(
        "1m_heart_welch.png",
        dpi=200
    )

    plt.show()


if __name__ == "__main__":
    main()