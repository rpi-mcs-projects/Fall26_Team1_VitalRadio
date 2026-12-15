"""Shared timing preprocessing for TinyRad slow-time signals."""

import numpy as np


def keep_longest_segment(signal, time_s, gap_factor=3.0):
    """Return the longest continuous segment and its original timestamps."""
    signal = np.asarray(signal)
    time_s = np.asarray(time_s, dtype=float)

    if time_s.ndim != 1 or len(time_s) < 2:
        raise ValueError("Expected at least two 1-D timestamps.")
    if signal.ndim == 0 or signal.shape[0] != len(time_s):
        raise ValueError("Signal and timestamp lengths must match.")
    if not np.all(np.isfinite(time_s)):
        raise ValueError("Timestamps must be finite.")
    if not np.isfinite(gap_factor) or gap_factor <= 1:
        raise ValueError("gap_factor must be finite and greater than 1.")

    dt = np.diff(time_s)
    if np.any(dt <= 0):
        raise ValueError("Timestamps must be strictly increasing.")

    threshold = gap_factor * np.median(dt)
    gaps = np.flatnonzero(dt > threshold)

    # Split between frames on either side of a large gap.
    boundaries = np.r_[0, gaps + 1, len(time_s)]
    segments = list(zip(boundaries[:-1], boundaries[1:]))
    start, stop = max(segments, key=lambda s: s[1] - s[0])
    if stop - start < 2:
        raise ValueError("No continuous segment with at least two frames.")

    # Keep the original timestamps for later ECG alignment.
    signal_valid = signal[start:stop]
    time_valid = time_s[start:stop]

    print("\n===== TIMING PREPROCESSING =====")
    print(f"Original frames: {len(time_s)}")
    print(f"Gap threshold: {threshold:.6f} s")
    print(f"Number of large gaps: {len(gaps)}")
    for i in gaps:
        print(f"Frame {i} -> {i + 1}: {dt[i]:.6f} s")
    print(f"Selected frames: {start} to {stop - 1}")
    print(f"Valid frames: {len(time_valid)}")
    print(f"Discarded frames: {len(time_s) - len(time_valid)}")
    print(f"Segment starts at: {time_valid[0] - time_s[0]:.2f} s")
    print(f"Valid duration: {time_valid[-1] - time_valid[0]:.2f} s")
    print(f"Median frame rate: {1 / np.median(np.diff(time_valid)):.2f} Hz")
    print("================================")

    return signal_valid, time_valid


if __name__ == "__main__":
    import argparse
    import h5py

    parser = argparse.ArgumentParser(description="Check continuous radar data.")
    parser.add_argument("file", help="Path to the TinyRad H5 recording")
    args = parser.parse_args()

    with h5py.File(args.file, "r") as f:
        time_s = f["Tim"][:]
        raw = f["If"][:]

    keep_longest_segment(raw, time_s)
