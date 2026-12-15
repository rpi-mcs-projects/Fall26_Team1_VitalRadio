from pathlib import Path
import argparse
import h5py
import numpy as np


def load_tinyrad_h5(path):
    with h5py.File(path, "r") as f:

        # Read saved data
        raw_flat = f["If"][:]
        time_s = f["Tim"][:]

        # Read radar configuration
        N = int(f["BrdCfg/N"][()])
        fs_adc = float(f["BrdCfg/fs"][()])
        f_start = float(f["BrdCfg/FreqStrt"][()])
        f_stop = float(f["BrdCfg/FreqStop"][()])
        tim_up = float(f["BrdCfg/TimUp"][()])

        nr_channels = 4

        print("\n--- H5 FILE INFORMATION ---")
        print("File:", path)
        print("Stored IF shape:", raw_flat.shape)
        print("Timestamp shape:", time_s.shape)

        print("\n--- RADAR CONFIGURATION ---")
        print("ADC samples per channel:", N)
        print("RX channels:", nr_channels)
        print("ADC sampling rate:", fs_adc, "Hz")
        print("Start frequency:", f_start / 1e9, "GHz")
        print("Stop frequency:", f_stop / 1e9, "GHz")
        print("Chirp duration:", tim_up * 1e6, "us")

        # TinyRad saved each frame as:
        # RX1 samples, RX2 samples, RX3 samples, RX4 samples
        #
        # Convert:
        # (frames, 1024)
        #
        # into:
        # (frames, 256, 4)

        expected = N * nr_channels

        if raw_flat.shape[1] != expected:
            raise ValueError(
                f"Expected {expected} samples per frame, "
                f"but found {raw_flat.shape[1]}"
            )

        raw = raw_flat.reshape(
            raw_flat.shape[0],
            nr_channels,
            N
        )

        raw = np.transpose(raw, (0, 2, 1))

        print("\n--- RESHAPED DATA ---")
        print("Raw shape:", raw.shape)

        # Timing information
        if len(time_s) > 1:
            dt = np.diff(time_s)

            print("\n--- SLOW-TIME TIMING ---")
            print("Recording duration:",
                  time_s[-1] - time_s[0], "seconds")

            print("Mean frame interval:",
                  np.mean(dt), "seconds")

            print("Mean frame rate:",
                  1 / np.mean(dt), "Hz")

        return raw, time_s


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "file",
        type=Path,
        help="TinyRad .h5 file"
    )

    args = parser.parse_args()

    load_tinyrad_h5(args.file)


if __name__ == "__main__":
    main()