from pathlib import Path
import argparse

import h5py
import numpy as np
import matplotlib.pyplot as plt


C = 299_792_458.0


def load_h5(path):
    with h5py.File(path, "r") as f:

        raw_flat = f["If"][:]

        N = int(f["BrdCfg/N"][()])
        adc_fs = float(f["BrdCfg/fs"][()])
        f_start = float(f["BrdCfg/FreqStrt"][()])
        f_stop = float(f["BrdCfg/FreqStop"][()])
        t_ramp = float(f["BrdCfg/TimUp"][()])

    # Convert:
    # (frames, 1024)
    #
    # to:
    # (frames, 256, 4)

    raw = raw_flat.reshape(
        raw_flat.shape[0],
        4,
        N
    )

    raw = np.transpose(raw, (0, 2, 1))

    return raw, adc_fs, f_start, f_stop, t_ramp


def calculate_range_profile(
    raw,
    adc_fs,
    f_start,
    f_stop,
    t_ramp,
    nfft=2048
):

    # First sample contains the TinyRad frame counter.
    # Remove it.
    x = raw[:, 1:, :].astype(float)

    # Remove DC component independently
    # for each frame and RX channel.
    x = x - np.mean(
        x,
        axis=1,
        keepdims=True
    )

    # Hanning window
    window = np.hanning(x.shape[1])

    x_windowed = (
        x
        * window[None, :, None]
    )

    # Complex range FFT
    range_fft = np.fft.rfft(
        x_windowed,
        n=nfft,
        axis=1
    )

    # FMCW slope
    bandwidth = f_stop - f_start

    slope = bandwidth / t_ramp

    # FFT frequency axis
    beat_freq = np.fft.rfftfreq(
        nfft,
        d=1 / adc_fs
    )

    # Convert beat frequency to range
    ranges = (
        C * beat_freq
        / (2 * slope)
    )

    # Average power:
    # average over frames and RX channels
    power = np.mean(
        np.abs(range_fft) ** 2,
        axis=(0, 2)
    )

    return ranges, power


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "empty",
        type=Path
    )

    parser.add_argument(
        "person",
        type=Path
    )

    args = parser.parse_args()

    # -----------------------------
    # Load empty room
    # -----------------------------

    (
        empty_raw,
        adc_fs,
        f_start,
        f_stop,
        t_ramp
    ) = load_h5(args.empty)

    # -----------------------------
    # Load 1 m person
    # -----------------------------

    (
        person_raw,
        adc_fs2,
        f_start2,
        f_stop2,
        t_ramp2
    ) = load_h5(args.person)

    # -----------------------------
    # Range FFT
    # -----------------------------

    ranges, empty_power = calculate_range_profile(
        empty_raw,
        adc_fs,
        f_start,
        f_stop,
        t_ramp
    )

    ranges2, person_power = calculate_range_profile(
        person_raw,
        adc_fs2,
        f_start2,
        f_stop2,
        t_ramp2
    )

    # Convert to dB
    eps = 1e-20

    empty_db = 10 * np.log10(
        empty_power + eps
    )

    person_db = 10 * np.log10(
        person_power + eps
    )

    # Difference:
    # person minus empty room
    difference_db = (
        person_db - empty_db
    )

    # -----------------------------
    # Find strongest human-related
    # response between 0.5 and 2 m
    # -----------------------------

    search = (
        (ranges >= 0.5)
        & (ranges <= 2.0)
    )

    indices = np.where(search)[0]

    peak_index = indices[
        np.argmax(
            difference_db[indices]
        )
    ]

    detected_range = ranges[
        peak_index
    ]

    increase_db = difference_db[
        peak_index
    ]

    print()
    print("===== RANGE RESULT =====")

    print(
        "Strongest human-related range:",
        detected_range,
        "m"
    )

    print(
        "Increase over empty room:",
        increase_db,
        "dB"
    )

    # -----------------------------
    # Plot 1:
    # Empty vs person
    # -----------------------------

    plt.figure(figsize=(10, 6))

    plt.plot(
        ranges,
        empty_db,
        label="Empty room"
    )

    plt.plot(
        ranges2,
        person_db,
        label="Person at 1 m"
    )

    plt.axvline(
        detected_range,
        linestyle="--",
        label=f"Detected = {detected_range:.2f} m"
    )

    plt.xlim(0.5, 5)

    plt.xlabel("Range (m)")
    plt.ylabel("Mean FFT Power (dB)")

    plt.title(
        "TinyRad Range Profile: Empty vs Person at 1 m"
    )

    plt.grid(True)
    plt.legend()

    plt.tight_layout()

    plt.savefig(
        "range_1m_comparison.png",
        dpi=200
    )

    # -----------------------------
    # Plot 2:
    # Human minus empty
    # -----------------------------

    plt.figure(figsize=(10, 6))

    plt.plot(
        ranges,
        difference_db
    )

    plt.axvline(
        detected_range,
        linestyle="--",
        label=f"Peak = {detected_range:.2f} m"
    )

    plt.xlim(0.5, 5)

    plt.xlabel("Range (m)")
    plt.ylabel(
        "Person - Empty Difference (dB)"
    )

    plt.title(
        "Human-Related Range Response"
    )

    plt.grid(True)
    plt.legend()

    plt.tight_layout()

    plt.savefig(
        "range_1m_difference.png",
        dpi=200
    )

    plt.show()


if __name__ == "__main__":
    main()