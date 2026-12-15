from pathlib import Path
import argparse

import h5py
import numpy as np
import csv
from scipy.signal import butter, sosfiltfilt, detrend, welch, find_peaks
from signal_preprocessing import keep_longest_segment


C = 299_792_458.0


def load_h5(path):

    with h5py.File(path, "r") as f:

        raw_flat = f["If"][:]

        N = int(f["BrdCfg/N"][()])
        adc_fs = float(f["BrdCfg/fs"][()])
        f_start = float(f["BrdCfg/FreqStrt"][()])
        f_stop = float(f["BrdCfg/FreqStop"][()])
        t_ramp = float(f["BrdCfg/TimUp"][()])

    # -------------------------------------------------
    # Convert saved TinyRad format:
    #
    # (frames, 1024)
    #
    # to:
    #
    # (frames, 256, 4)
    # -------------------------------------------------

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

    # -------------------------------------------------
    # Remove TinyRad frame-counter sample
    # -------------------------------------------------

    x = raw[:, 1:, :].astype(float)

    # -------------------------------------------------
    # Remove DC component independently
    # for each frame and RX channel
    # -------------------------------------------------

    x -= np.mean(
        x,
        axis=1,
        keepdims=True
    )

    # -------------------------------------------------
    # Apply Hanning window
    # -------------------------------------------------

    window = np.hanning(
        x.shape[1]
    )

    # -------------------------------------------------
    # Complex range FFT
    #
    # IMPORTANT:
    # Keep the COMPLEX FFT values because we need
    # phase later for breathing / heart-rate analysis.
    # -------------------------------------------------

    z = np.fft.rfft(
        x * window[None, :, None],
        n=nfft,
        axis=1
    )

    # -------------------------------------------------
    # FMCW range calculation
    # -------------------------------------------------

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


def scan_vital_candidates(path, person_fft, ranges, difference_db,
                          indices, target_bin, neighbors, breathing_hz):
    """Compare bins and channels without using an ECG reference."""
    with h5py.File(path, "r") as f:
        time_s = f["Tim"][:]
    bins = indices[np.abs(indices - target_bin) <= neighbors]
    data, time_s = keep_longest_segment(person_fft[:, bins, :], time_s)
    t = time_s - time_s[0]
    dt = np.median(np.diff(t))
    fs = 1.0 / dt
    uniform_t = np.arange(0, t[-1], dt)
    if t[-1] < 20 or fs <= 5:
        raise ValueError("Vital scan requires at least 20 s and fs > 5 Hz.")
    heart_sos = butter(4, [0.8, 2.5], btype="bandpass", fs=fs, output="sos")
    nperseg = min(int(30 * fs), len(uniform_t))
    overlap = nperseg // 2
    rows = []
    print("\n===== MULTI-BIN / MULTI-RX DIAGNOSTIC =====")
    print(f"Common breathing frequency: {breathing_hz:.6f} Hz")
    print(f"Welch segments per candidate: {1 + (len(uniform_t)-nperseg)//(nperseg-overlap)}")
    print("Bin   Range(m) RX  Increase(dB)  Top accepted peaks (BPM)")
    for j, b in enumerate(bins):
        for rx in range(data.shape[2]):
            z = data[:, j, rx]
            phase = detrend(np.unwrap(np.angle(z)))
            phase = np.interp(uniform_t, t, phase)
            heart = sosfiltfilt(heart_sos, phase)
            f, psd = welch(heart, fs=fs, window="hann", nperseg=nperseg,
                           noverlap=overlap, nfft=4096)
            band = np.flatnonzero((f >= 0.8) & (f <= 2.5))
            peaks = band[find_peaks(psd[band])[0]]
            peaks = sorted(peaks, key=lambda k: psd[k], reverse=True)
            accepted = [k for k in peaks if all(abs(f[k]-h*breathing_hz) >= 0.04
                                                  for h in range(2, 12))]
            top = accepted[:3]
            peak_text = ", ".join(f"{60*f[k]:.1f}" for k in top) or "none"
            print(f"{b:3d}   {ranges[b]:7.3f}  {rx+1:2d}  {difference_db[b,rx]:12.2f}  {peak_text}")
            for rank, k in enumerate(peaks, 1):
                harmonic = next((h for h in range(2, 12)
                                 if abs(f[k]-h*breathing_hz) < 0.04), None)
                rows.append(dict(bin=int(b), range_m=float(ranges[b]), rx=rx+1,
                                 increase_db=float(difference_db[b,rx]),
                                 peak_rank_by_psd=rank, frequency_hz=float(f[k]),
                                 bpm=float(60*f[k]), psd=float(psd[k]),
                                 harmonic_rejected=harmonic is not None,
                                 harmonic_number=harmonic if harmonic is not None else ""))
    fields = ["bin", "range_m", "rx", "increase_db", "peak_rank_by_psd",
              "frequency_hz", "bpm", "psd", "harmonic_rejected", "harmonic_number"]
    output = Path("target_vital_scan.csv")
    with output.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f"All spectral peaks saved to: {output.resolve()}")
    print("Diagnostic only: reflection-based target retained; no validated heart-rate selection.")


def main():

    parser = argparse.ArgumentParser(
        description=(
            "Select the strongest human-related "
            "TinyRad range bin and RX channel."
        )
    )

    # -------------------------------------------------
    # Input files
    # -------------------------------------------------

    parser.add_argument(
        "empty",
        type=Path,
        help="Empty-room TinyRad H5 recording"
    )

    parser.add_argument(
        "person",
        type=Path,
        help="TinyRad H5 recording containing a person"
    )

    # -------------------------------------------------
    # Configurable target search range
    # -------------------------------------------------

    parser.add_argument(
        "--range-min",
        type=float,
        default=0.5,
        help="Minimum range to search in meters"
    )

    parser.add_argument(
        "--range-max",
        type=float,
        default=2.0,
        help="Maximum range to search in meters"
    )

    parser.add_argument("--scan-vitals", action="store_true",
                        help="Compare vital spectra in neighboring bins and all RX channels")
    parser.add_argument("--neighbor-bins", type=int, default=3,
                        help="Number of FFT bins on either side of reflection target")
    parser.add_argument("--breathing-hz", type=float, default=None,
                        help="Common breathing frequency for harmonic rejection in scan")
    args = parser.parse_args()
    if args.neighbor_bins < 0:
        parser.error("--neighbor-bins must be nonnegative")
    if args.scan_vitals and (args.breathing_hz is None or
                             not np.isfinite(args.breathing_hz) or
                             not 0.1 <= args.breathing_hz <= 0.5):
        parser.error("--scan-vitals requires --breathing-hz between 0.1 and 0.5")

    # -------------------------------------------------
    # Validate range arguments
    # -------------------------------------------------

    if args.range_min < 0:
        parser.error(
            "--range-min must be >= 0"
        )

    if args.range_max <= args.range_min:
        parser.error(
            "--range-max must be greater than --range-min"
        )

    # -------------------------------------------------
    # Load empty-room recording
    # -------------------------------------------------

    (
        empty_raw,
        adc_fs,
        f_start,
        f_stop,
        t_ramp
    ) = load_h5(args.empty)

    # -------------------------------------------------
    # Load person recording
    # -------------------------------------------------

    (
        person_raw,
        person_adc_fs,
        person_f_start,
        person_f_stop,
        person_t_ramp
    ) = load_h5(args.person)

    # -------------------------------------------------
    # Make sure both recordings use the
    # same radar configuration
    # -------------------------------------------------

    if not np.isclose(
        adc_fs,
        person_adc_fs
    ):
        raise ValueError(
            "ADC sampling rates do not match."
        )

    if not np.isclose(
        f_start,
        person_f_start
    ):
        raise ValueError(
            "Start frequencies do not match."
        )

    if not np.isclose(
        f_stop,
        person_f_stop
    ):
        raise ValueError(
            "Stop frequencies do not match."
        )

    if not np.isclose(
        t_ramp,
        person_t_ramp
    ):
        raise ValueError(
            "Chirp durations do not match."
        )

    # -------------------------------------------------
    # Complex range FFT
    # -------------------------------------------------

    ranges, empty_fft = range_fft(
        empty_raw,
        adc_fs,
        f_start,
        f_stop,
        t_ramp
    )

    _, person_fft = range_fft(
        person_raw,
        adc_fs,
        f_start,
        f_stop,
        t_ramp
    )

    # -------------------------------------------------
    # Calculate mean power PER RX CHANNEL
    #
    # Shape:
    # range bins x 4 RX channels
    # -------------------------------------------------

    empty_power = np.mean(
        np.abs(empty_fft) ** 2,
        axis=0
    )

    person_power = np.mean(
        np.abs(person_fft) ** 2,
        axis=0
    )

    eps = 1e-20

    empty_db = (
        10
        * np.log10(
            empty_power + eps
        )
    )

    person_db = (
        10
        * np.log10(
            person_power + eps
        )
    )

    # -------------------------------------------------
    # Difference between person and empty room
    #
    # Positive value means stronger response
    # when the person is present.
    # -------------------------------------------------

    difference_db = (
        person_db
        - empty_db
    )

    # -------------------------------------------------
    # Search only inside user-specified range
    # -------------------------------------------------

    search = (
        (ranges >= args.range_min)
        &
        (ranges <= args.range_max)
    )

    indices = np.where(
        search
    )[0]

    if len(indices) == 0:
        raise ValueError(
            "No FFT bins found inside the "
            "selected range window."
        )

    # -------------------------------------------------
    # Find best combination:
    #
    # target range bin + RX channel
    # -------------------------------------------------

    search_difference = (
        difference_db[
            indices,
            :
        ]
    )

    flat_index = np.argmax(
        search_difference
    )

    local_bin, rx = np.unravel_index(
        flat_index,
        search_difference.shape
    )

    target_bin = indices[
        local_bin
    ]

    target_range = ranges[
        target_bin
    ]

    increase = difference_db[
        target_bin,
        rx
    ]

    # -------------------------------------------------
    # Print results
    # -------------------------------------------------

    print()
    print("==============================")
    print("TARGET SELECTION RESULT")
    print("==============================")

    print(
        "Search range:",
        args.range_min,
        "to",
        args.range_max,
        "m"
    )

    print(
        "Target FFT bin:",
        target_bin
    )

    print(
        "Target range:",
        target_range,
        "m"
    )

    print(
        "Selected RX channel:",
        rx + 1
    )

    print(
        "Human increase:",
        increase,
        "dB"
    )

    print()
    print(
        "Difference at target range:"
    )

    for ch in range(4):

        print(
            f"RX{ch + 1}:",
            f"{difference_db[target_bin, ch]:.2f}",
            "dB"
        )

    print()
    print("==============================")

    if args.scan_vitals:
        scan_vital_candidates(args.person, person_fft, ranges, difference_db,
                              indices, target_bin, args.neighbor_bins, args.breathing_hz)


if __name__ == "__main__":
    main()