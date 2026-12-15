from pathlib import Path
import argparse

import h5py
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import detrend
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

    # Convert:
    # (frames, 1024)
    # ->
    # (frames, 256, 4)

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

    # Remove DC separately for every frame/channel
    x -= np.mean(
        x,
        axis=1,
        keepdims=True
    )

    # Hanning window
    window = np.hanning(
        x.shape[1]
    )

    # Keep COMPLEX FFT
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
        default=17
    )

    parser.add_argument(
        "--rx",
        type=int,
        default=1
    )

    args = parser.parse_args()

    # ---------------------------------
    # Load H5
    # ---------------------------------

    (
        raw,
        time_s,
        adc_fs,
        f_start,
        f_stop,
        t_ramp
    ) = load_h5(args.file)

    # ---------------------------------
    # Range FFT
    # ---------------------------------

    ranges, fft_data = range_fft(
        raw,
        adc_fs,
        f_start,
        f_stop,
        t_ramp
    )

    target_bin = args.bin

    # User enters RX as 1,2,3,4
    rx_index = args.rx - 1

    # ---------------------------------
    # Extract complex slow-time signal
    # ---------------------------------

    chest_signal = fft_data[
        :,
        target_bin,
        rx_index
    ]

    # Keep only the longest continuous recording segment
    # before phase unwrapping and detrending.
    original_start = time_s[0]
    chest_signal, time_s = keep_longest_segment(
        chest_signal, time_s
    )

    # I and Q
    I = np.real(chest_signal)
    Q = np.imag(chest_signal)

    # ---------------------------------
    # Phase
    # ---------------------------------

    raw_phase = np.angle(
        chest_signal
    )

    unwrapped_phase = np.unwrap(
        raw_phase
    )

    # Remove slow linear trend
    phase_detrended = detrend(
        unwrapped_phase
    )

    # ---------------------------------
    # Convert phase to displacement
    # ---------------------------------

    fc = (
        f_start + f_stop
    ) / 2

    wavelength = C / fc

    displacement_m = (
        wavelength
        / (4 * np.pi)
        * phase_detrended
    )

    displacement_mm = (
        displacement_m * 1000
    )

    # Plot time relative to the original recording start
    # to retain the offset of the selected segment.
    t = time_s - original_start
    duration = time_s[-1] - time_s[0]

    # ---------------------------------
    # Print information
    # ---------------------------------

    print()
    print("==============================")
    print("PHASE EXTRACTION")
    print("==============================")

    print(
        "Selected FFT bin:",
        target_bin
    )

    print(
        "Selected range:",
        ranges[target_bin],
        "m"
    )

    print(
        "Selected RX:",
        args.rx
    )

    print(
        "Number of slow-time samples:",
        len(chest_signal)
    )

    print(
        "Valid recording duration:",
        duration,
        "seconds"
    )

    print(
        "Segment start/end (s):",
        t[0],
        t[-1]
    )

    print(
        "Phase min/max:",
        phase_detrended.min(),
        phase_detrended.max(),
        "rad"
    )

    print(
        "Displacement min/max:",
        displacement_mm.min(),
        displacement_mm.max(),
        "mm"
    )

    print("==============================")

    # ---------------------------------
    # Plot 1: I/Q
    # ---------------------------------

    plt.figure(figsize=(10, 5))

    plt.plot(
        t,
        I,
        label="I"
    )

    plt.plot(
        t,
        Q,
        label="Q"
    )

    plt.xlabel("Time (s)")
    plt.ylabel("Amplitude")

    plt.title(
        "Complex Slow-Time Signal at Human Range Bin"
    )

    plt.grid(True)
    plt.legend()

    plt.tight_layout()

    plt.savefig(
        "1m_IQ_signal.png",
        dpi=200
    )

    # ---------------------------------
    # Plot 2: Raw phase
    # ---------------------------------

    plt.figure(figsize=(10, 5))

    plt.plot(
        t,
        raw_phase
    )

    plt.xlabel("Time (s)")
    plt.ylabel("Phase (rad)")

    plt.title(
        "Raw Phase at Human Range Bin"
    )

    plt.grid(True)

    plt.tight_layout()

    plt.savefig(
        "1m_raw_phase.png",
        dpi=200
    )

    # ---------------------------------
    # Plot 3: Unwrapped/detrended phase
    # ---------------------------------

    plt.figure(figsize=(10, 5))

    plt.plot(
        t,
        phase_detrended
    )

    plt.xlabel("Time (s)")
    plt.ylabel("Phase (rad)")

    plt.title(
        "Unwrapped and Detrended Chest Phase"
    )

    plt.grid(True)

    plt.tight_layout()

    plt.savefig(
        "1m_unwrapped_phase.png",
        dpi=200
    )

    # ---------------------------------
    # Plot 4: Relative displacement
    # ---------------------------------

    plt.figure(figsize=(10, 5))

    plt.plot(
        t,
        displacement_mm
    )

    plt.xlabel("Time (s)")
    plt.ylabel(
        "Relative displacement (mm)"
    )

    plt.title(
        "Phase-Derived Chest Displacement"
    )

    plt.grid(True)

    plt.tight_layout()

    plt.savefig(
        "1m_chest_displacement.png",
        dpi=200
    )

    plt.show()


if __name__ == "__main__":
    main()
    