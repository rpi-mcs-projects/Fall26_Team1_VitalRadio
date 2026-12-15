from pathlib import Path
import argparse

import h5py
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import butter, sosfiltfilt, detrend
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

    raw = np.transpose(raw, (0, 2, 1))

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


def estimate_rate(segment, fs):

    low = 0.1
    high = 0.5

    sos = butter(
        4,
        [low, high],
        btype="bandpass",
        fs=fs,
        output="sos"
    )

    filtered = sosfiltfilt(
        sos,
        segment
    )

    N = len(filtered)

    window = np.hanning(N)

    spectrum = np.abs(
        np.fft.rfft(
            filtered * window
        )
    )

    frequencies = np.fft.rfftfreq(
        N,
        d=1 / fs
    )

    valid = np.where(
        (frequencies >= low)
        &
        (frequencies <= high)
    )[0]

    peak = valid[
        np.argmax(
            spectrum[valid]
        )
    ]

    frequency = frequencies[peak]

    return frequency * 60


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

    parser.add_argument("--window-seconds", type=float, default=30.0,
                        help="Sliding window duration (default: 30 s)")
    parser.add_argument("--step-seconds", type=float, default=15.0,
                        help="Time between window starts (default: 15 s)")
    args = parser.parse_args()
    if not np.isfinite(args.window_seconds) or args.window_seconds < 10:
        parser.error("--window-seconds must be finite and at least 10 s")
    if not np.isfinite(args.step_seconds) or args.step_seconds <= 0:
        parser.error("--step-seconds must be finite and positive")
    if not 1 <= args.rx <= 4:
        parser.error("--rx must be between 1 and 4")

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

    if not 0 <= args.bin < fft_data.shape[1]:
        parser.error("--bin is outside the range FFT")

    z = fft_data[
        :,
        args.bin,
        args.rx - 1
    ]

    original_start = time_s[0]
    z, time_s = keep_longest_segment(z, time_s)
    segment_offset = time_s[0] - original_start

    phase = np.unwrap(
        np.angle(z)
    )

    phase = detrend(phase)

    # ----------------------------------
    # Make time uniformly sampled
    # ----------------------------------

    t_original = (
        time_s - time_s[0]
    )

    median_dt = np.median(
        np.diff(t_original)
    )

    fs = 1 / median_dt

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
    # Sliding windows
    # ----------------------------------

    window_seconds = args.window_seconds
    step_seconds = args.step_seconds

    window_samples = int(
        window_seconds * fs
    )

    step_samples = int(
        step_seconds * fs
    )

    if step_samples < 1:
        parser.error("--step-seconds is shorter than one sample interval")
    if window_samples < 28 or fs <= 1.0:
        parser.error("Too few samples or insufficient sampling rate for breathing filter")
    if len(phase_uniform) < window_samples:
        parser.error("No complete sliding window fits the continuous recording; reduce --window-seconds")

    print(f"Valid frames: {len(time_s)}")
    print(f"Valid duration: {time_s[-1] - time_s[0]:.6f} s")
    print(f"Selected range: {ranges[args.bin]:.6f} m")
    print(f"Selected RX: {args.rx}")
    print(f"Slow-time sampling rate: {fs:.6f} Hz")
    print(f"Window duration: {window_samples / fs:.3f} s")
    print(f"Step duration: {step_samples / fs:.3f} s")
    print(f"FFT bin spacing: {60 * fs / window_samples:.3f} breaths/min")

    times = []
    rates = []

    for start in range(
        0,
        len(phase_uniform) - window_samples + 1,
        step_samples
    ):

        stop = (
            start + window_samples
        )

        segment = phase_uniform[
            start:stop
        ]

        bpm = estimate_rate(
            segment,
            fs
        )

        center_time = (
            t_uniform[start]
            + t_uniform[stop - 1]
        ) / 2 + segment_offset

        times.append(
            center_time
        )

        rates.append(
            bpm
        )

        print(
            f"{center_time:6.1f} s : "
            f"{bpm:5.1f} breaths/min"
        )

    rates = np.asarray(rates)

    print()
    print("==============================")
    print("BREATHING STABILITY")
    print("==============================")
    print("Complete windows:", len(rates))
    if len(rates) < 2:
        print("Warning: one window is insufficient to assess stability.")

    print(
        "Mean breathing rate:",
        np.mean(rates)
    )

    print(
        "Median breathing rate:",
        np.median(rates)
    )

    print(
        "Standard deviation:",
        np.std(rates) if len(rates) >= 2 else float("nan")
    )

    print("==============================")

    # ----------------------------------
    # Plot stability
    # ----------------------------------

    plt.figure(figsize=(10, 5))

    plt.plot(
        times,
        rates,
        marker="o"
    )

    plt.axhline(
        np.median(rates),
        linestyle="--",
        label=(
            f"Median = "
            f"{np.median(rates):.1f} breaths/min"
        )
    )

    plt.xlabel(
        "Time since original recording start (s)"
    )

    plt.ylabel(
        "Estimated breathing rate "
        "(breaths/min)"
    )

    plt.title(
        f"Breathing Rate Stability Over Time (RX{args.rx}, bin {args.bin})"
    )

    plt.ylim(
        5,
        30
    )

    plt.grid(True)

    plt.legend()

    plt.tight_layout()

    plt.savefig(
        "1m_breathing_stability.png",
        dpi=200
    )

    # Save window estimates for later comparison without rounding.
    np.savetxt(
        "1m_breathing_stability.csv",
        np.column_stack((times, rates)),
        delimiter=",",
        header="window_center_s,breathing_rate_bpm",
        comments=""
    )
    plt.show()


if __name__ == "__main__":
    main()
