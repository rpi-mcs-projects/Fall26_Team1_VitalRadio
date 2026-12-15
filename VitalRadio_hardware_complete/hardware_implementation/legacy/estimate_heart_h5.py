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


from signal_preprocessing import keep_longest_segment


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

    # Remove TinyRad frame counter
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

    bandwidth = f_stop - f_start
    slope = bandwidth / t_ramp

    beat_frequency = np.fft.rfftfreq(
        nfft,
        d=1 / adc_fs
    )

    ranges = (
        C * beat_frequency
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

    # -----------------------------------
    # Extract complex slow-time signal
    # -----------------------------------

    z = fft_data[
        :,
        args.bin,
        args.rx - 1
    ]

    # Remove recording gaps before phase unwrapping.
    original_start = time_s[0]
    z, time_s = keep_longest_segment(z, time_s)

    # -----------------------------------
    # Phase
    # -----------------------------------

    phase = np.unwrap(
        np.angle(z)
    )

    phase = detrend(
        phase
    )

    # -----------------------------------
    # Actual timestamps
    # -----------------------------------

    t_original = (
        time_s - time_s[0]
    )

    dt = np.diff(
        t_original
    )

    median_dt = np.median(dt)

    fs = 1.0 / median_dt

    # -----------------------------------
    # Uniform time grid
    # -----------------------------------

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

    # -----------------------------------
    # HEART-RATE BAND
    #
    # 0.8 - 2.5 Hz
    # 48 - 150 BPM
    # -----------------------------------

    low = 0.8
    high = 2.5

    sos = butter(
        4,
        [low, high],
        btype="bandpass",
        fs=fs,
        output="sos"
    )

    heart_signal = sosfiltfilt(
        sos,
        phase_uniform
    )

    # -----------------------------------
    # Frequency spectrum
    # -----------------------------------

    N = len(
        heart_signal
    )

    window = np.hanning(N)

    spectrum = np.abs(
        np.fft.rfft(
            heart_signal * window
        )
    )

    frequencies = np.fft.rfftfreq(
        N,
        d=1 / fs
    )

    region = (
        (frequencies >= low)
        &
        (frequencies <= high)
    )

    indices = np.where(
        region
    )[0]

    # -----------------------------------
    # Find candidate peaks
    # -----------------------------------

    local_spectrum = spectrum[
        indices
    ]

    peaks, properties = find_peaks(
        local_spectrum,
        prominence=0
    )

    candidate_indices = (
        indices[peaks]
    )

    # If no local peaks are found,
    # use maximum spectrum value
    if len(candidate_indices) == 0:

        peak_index = indices[
            np.argmax(
                spectrum[indices]
            )
        ]

    else:

        # Sort peaks from strongest to weakest
        candidate_indices = sorted(
            candidate_indices,
            key=lambda i: spectrum[i],
            reverse=True
        )

        peak_index = None

        # -----------------------------------
        # Avoid breathing harmonics
        # -----------------------------------

        for candidate in candidate_indices:

            f = frequencies[
                candidate
            ]

            reject = False

            if args.breathing_hz is not None:

                for harmonic in range(
                    2,
                    9
                ):

                    harmonic_freq = (
                        harmonic
                        * args.breathing_hz
                    )

                    # Reject frequency near a
                    # breathing harmonic
                    if abs(
                        f - harmonic_freq
                    ) < 0.05:

                        reject = True
                        break

            if not reject:

                peak_index = candidate
                break

        # If everything was rejected,
        # use strongest candidate
        if peak_index is None:

            peak_index = (
                candidate_indices[0]
            )

    # -----------------------------------
    # Heart-rate result
    # -----------------------------------

    heart_frequency = frequencies[
        peak_index
    ]

    heart_rate = (
        heart_frequency * 60
    )

    print()
    print("==============================")
    print("HEART-RATE ESTIMATION")
    print("==============================")
    print("Valid frames:", len(time_s))
    print("Valid duration:", time_s[-1] - time_s[0], "s")
    print("Segment start/end (s):", time_s[0] - original_start, time_s[-1] - original_start)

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
        "Slow-time sampling rate:",
        fs,
        "Hz"
    )

    if args.breathing_hz is not None:

        print(
            "Breathing frequency used:",
            args.breathing_hz,
            "Hz"
        )

    print(
        "Dominant heart frequency:",
        heart_frequency,
        "Hz"
    )

    print(
        "Estimated heart rate:",
        heart_rate,
        "BPM"
    )

    print("==============================")

    # -----------------------------------
    # Plot heartbeat waveform
    # -----------------------------------

    plt.figure(
        figsize=(11, 5)
    )

    plt.plot(
        t_uniform + (time_s[0] - original_start),
        heart_signal
    )

    plt.xlabel(
        "Time (s)"
    )

    plt.ylabel(
        "Filtered phase (rad)"
    )

    plt.title(
        "Filtered Heartbeat Component"
    )

    plt.grid(True)

    plt.tight_layout()

    plt.savefig(
        "1m_heartbeat_waveform.png",
        dpi=200
    )

    # -----------------------------------
    # Heart spectrum
    # -----------------------------------

    plt.figure(
        figsize=(10, 5)
    )

    plt.plot(
        frequencies,
        spectrum
    )

    plt.axvline(
        heart_frequency,
        linestyle="--",
        label=(
            f"{heart_frequency:.3f} Hz "
            f"= {heart_rate:.1f} BPM"
        )
    )

    plt.xlim(
        0.7,
        2.6
    )

    plt.xlabel(
        "Frequency (Hz)"
    )

    plt.ylabel(
        "Magnitude"
    )

    plt.title(
        "Heart-Rate Frequency Spectrum"
    )

    plt.grid(True)

    plt.legend()

    plt.tight_layout()

    plt.savefig(
        "1m_heart_spectrum.png",
        dpi=200
    )

    plt.show()


if __name__ == "__main__":
    main()