from pathlib import Path
import argparse

import h5py
import numpy as np
import matplotlib.pyplot as plt

from scipy.signal import (
    butter,
    sosfiltfilt,
    detrend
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

    # Hanning window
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

    # -----------------------------------
    # Load recording
    # -----------------------------------

    (
        raw,
        time_s,
        adc_fs,
        f_start,
        f_stop,
        t_ramp
    ) = load_h5(args.file)

    # -----------------------------------
    # Range FFT
    # -----------------------------------

    ranges, fft_data = range_fft(
        raw,
        adc_fs,
        f_start,
        f_stop,
        t_ramp
    )

    rx_index = args.rx - 1

    # Complex signal from selected target
    z = fft_data[
        :,
        args.bin,
        rx_index
    ]

    # Remove recording gaps before phase unwrapping.
    original_start = time_s[0]
    z, time_s = keep_longest_segment(z, time_s)

    # -----------------------------------
    # Extract phase
    # -----------------------------------

    phase = np.unwrap(
        np.angle(z)
    )

    phase = detrend(
        phase
    )

    # -----------------------------------
    # Use actual timestamps
    # -----------------------------------

    t_original = (
        time_s - time_s[0]
    )

    dt = np.diff(
        t_original
    )

    median_dt = np.median(dt)

    fs_slow = 1.0 / median_dt

    print()
    print("Measured slow-time rate:")
    print(fs_slow, "Hz")

    # -----------------------------------
    # Create UNIFORM time axis
    # -----------------------------------

    t_uniform = np.arange(
        t_original[0],
        t_original[-1],
        median_dt
    )

    # Interpolate phase onto uniform grid
    phase_uniform = np.interp(
        t_uniform,
        t_original,
        phase
    )

    # -----------------------------------
    # Breathing bandpass filter
    #
    # 0.1 - 0.5 Hz
    # = 6 - 30 breaths/min
    # -----------------------------------

    low = 0.1
    high = 0.5

    sos = butter(
        4,
        [low, high],
        btype="bandpass",
        fs=fs_slow,
        output="sos"
    )

    breathing_phase = sosfiltfilt(
        sos,
        phase_uniform
    )

    # -----------------------------------
    # Convert filtered phase to
    # relative chest displacement
    # -----------------------------------

    fc = (
        f_start + f_stop
    ) / 2

    wavelength = C / fc

    breathing_mm = (
        wavelength
        / (4 * np.pi)
        * breathing_phase
        * 1000
    )

    # -----------------------------------
    # Frequency spectrum
    # -----------------------------------

    N = len(
        breathing_phase
    )

    window = np.hanning(N)

    spectrum = np.abs(
        np.fft.rfft(
            breathing_phase * window
        )
    )

    frequencies = np.fft.rfftfreq(
        N,
        d=1 / fs_slow
    )

    # Only search breathing region
    breathing_region = (
        (frequencies >= low)
        &
        (frequencies <= high)
    )

    indices = np.where(
        breathing_region
    )[0]

    peak_index = indices[
        np.argmax(
            spectrum[indices]
        )
    ]

    breathing_frequency = (
        frequencies[peak_index]
    )

    breathing_rate = (
        breathing_frequency * 60
    )

    # -----------------------------------
    # Print results
    # -----------------------------------

    print()
    print("==============================")
    print("BREATHING ESTIMATION")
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
        fs_slow,
        "Hz"
    )

    print(
        "Dominant breathing frequency:",
        breathing_frequency,
        "Hz"
    )

    print(
        "Estimated breathing rate:",
        breathing_rate,
        "breaths/min"
    )

    print("==============================")

    # -----------------------------------
    # Plot 1:
    # Filtered breathing waveform
    # -----------------------------------

    plt.figure(
        figsize=(11, 5)
    )

    plt.plot(
        t_uniform + (time_s[0] - original_start),
        breathing_mm
    )

    plt.xlabel(
        "Time (s)"
    )

    plt.ylabel(
        "Relative displacement (mm)"
    )

    plt.title(
        "Filtered Breathing Motion"
    )

    plt.grid(True)

    plt.tight_layout()

    plt.savefig(
        "1m_breathing_waveform.png",
        dpi=200
    )

    # -----------------------------------
    # Plot 2:
    # Breathing spectrum
    # -----------------------------------

    plt.figure(
        figsize=(10, 5)
    )

    plt.plot(
        frequencies,
        spectrum
    )

    plt.axvline(
        breathing_frequency,
        linestyle="--",
        label=(
            f"{breathing_frequency:.3f} Hz "
            f"= {breathing_rate:.1f} breaths/min"
        )
    )

    plt.xlim(
        0.05,
        0.6
    )

    plt.xlabel(
        "Frequency (Hz)"
    )

    plt.ylabel(
        "Magnitude"
    )

    plt.title(
        "Breathing Frequency Spectrum"
    )

    plt.grid(True)

    plt.legend()

    plt.tight_layout()

    plt.savefig(
        "1m_breathing_spectrum.png",
        dpi=200
    )

    plt.show()


if __name__ == "__main__":
    main()
