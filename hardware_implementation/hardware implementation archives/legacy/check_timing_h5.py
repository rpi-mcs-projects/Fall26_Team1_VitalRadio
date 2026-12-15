from pathlib import Path
import argparse

import h5py
import numpy as np


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "file",
        type=Path
    )

    args = parser.parse_args()

    with h5py.File(args.file, "r") as f:
        t = f["Tim"][:]

    # Start time from zero
    t = t - t[0]

    dt = np.diff(t)

    print()
    print("==============================")
    print("TIMING ANALYSIS")
    print("==============================")

    print(
        "Frames:",
        len(t)
    )

    print(
        "Recording duration:",
        t[-1],
        "seconds"
    )

    print()

    print(
        "Mean dt:",
        np.mean(dt),
        "s"
    )

    print(
        "Median dt:",
        np.median(dt),
        "s"
    )

    print(
        "Minimum dt:",
        np.min(dt),
        "s"
    )

    print(
        "Maximum dt:",
        np.max(dt),
        "s"
    )

    print()

    print(
        "Mean frame rate:",
        1 / np.mean(dt),
        "Hz"
    )

    print(
        "Median frame rate:",
        1 / np.median(dt),
        "Hz"
    )

    print()

    # Percentiles
    print("dt percentiles:")

    for p in [
        50,
        75,
        90,
        95,
        99,
        99.5,
        99.9
    ]:

        print(
            f"{p:5.1f}% :",
            np.percentile(dt, p),
            "s"
        )

    # ---------------------------------
    # Find unusually large gaps
    # ---------------------------------

    median_dt = np.median(dt)

    threshold = (
        3 * median_dt
    )

    large_gaps = np.where(
        dt > threshold
    )[0]

    print()
    print(
        "Large-gap threshold:",
        threshold,
        "s"
    )

    print(
        "Number of large gaps:",
        len(large_gaps)
    )

    print()

    if len(large_gaps) > 0:

        print("Large gaps:")

        for index in large_gaps:

            print(
                f"Frame {index} -> {index + 1}:",
                f"{dt[index]:.6f} s",
                f"at t = {t[index]:.2f} s"
            )

    print()
    print("==============================")


if __name__ == "__main__":
    main()