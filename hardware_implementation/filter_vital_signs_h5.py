#!/usr/bin/env python3
"""
filter_vital_signs_h5.py

Common preprocessing/filtering pipeline for TinyRad FMCW vital-sign data.

Pipeline:
Raw IF -> Range FFT -> selected range bin/RX -> complex slow-time signal
-> unwrap phase -> detrend -> uniform resampling -> band-pass filtering

Outputs:
- raw unwrapped phase
- detrended phase
- breathing-band signal
- heart-band signal
- optional PNG plot
- optional NPZ file for later BR/HR estimation

Important:
The heart-band signal is only a cardiac CANDIDATE signal. Respiratory
harmonics may still exist inside the heart band and must be handled later.
"""

import argparse
from pathlib import Path

import h5py
import numpy as np
import matplotlib.pyplot as plt
from scipy import signal

C = 299_792_458.0


def get_scalar(group, name, default=None):
    try:
        return float(np.asarray(group[name][()]).squeeze())
    except Exception:
        return default


def load_target_slowtime(path, target_bin, rx, nfft=2048):
    with h5py.File(path, "r") as f:
        raw_flat = np.asarray(f["If"])
        tim = np.asarray(f["Tim"]).squeeze().astype(float)

        if raw_flat.ndim != 2:
            raise ValueError(f"Expected 2-D If array, got {raw_flat.shape}")

        frames, width = raw_flat.shape
        if width % 4 != 0:
            raise ValueError(f"Unexpected IF width: {width}")

        n_adc = width // 4

        # Stored as [RX1 block, RX2 block, RX3 block, RX4 block].
        raw = raw_flat.reshape(frames, 4, n_adc)
        raw = np.transpose(raw, (0, 2, 1))  # frames x ADC x RX

        # First ADC item contains TinyRad frame/meta information.
        x = raw[:, 1:, rx - 1].astype(np.float64)

        # Remove chirp DC.
        x -= np.mean(x, axis=1, keepdims=True)

        # Fast-time range FFT.
        w = np.hanning(x.shape[1])
        X = np.fft.fft(x * w[None, :], n=nfft, axis=1)

        if target_bin < 0 or target_bin >= nfft:
            raise ValueError("Selected FFT bin is outside FFT range.")

        z = X[:, target_bin]

        approx_range = None
        if "BrdCfg" in f:
            cfg = f["BrdCfg"]
            fs_adc = get_scalar(cfg, "fs")
            f0 = get_scalar(cfg, "FreqStrt")
            f1 = get_scalar(cfg, "FreqStop")
            tup = get_scalar(cfg, "TimUp")

            if fs_adc and f0 is not None and f1 is not None and tup:
                slope = (f1 - f0) / tup
                beat = target_bin * fs_adc / nfft
                approx_range = C * beat / (2.0 * slope)

    return tim, z, approx_range


def longest_continuous_segment(t, z):
    if len(t) < 3:
        raise ValueError("Too few timestamps.")

    dt = np.diff(t)
    positive = dt[dt > 0]
    if len(positive) == 0:
        raise ValueError("No valid positive timestamp differences.")

    median_dt = float(np.median(positive))
    gap_threshold = 3.0 * median_dt

    gaps = np.where(dt > gap_threshold)[0]

    starts = np.r_[0, gaps + 1]
    ends = np.r_[gaps + 1, len(t)]

    lengths = ends - starts
    k = int(np.argmax(lengths))
    a, b = int(starts[k]), int(ends[k])

    return t[a:b], z[a:b], gaps, median_dt


def make_uniform(t, y, fs):
    tu = np.arange(t[0], t[-1], 1.0 / fs)
    yu = np.interp(tu, t, y)
    return tu, yu


def bandpass_sos(x, fs, low_hz, high_hz, order=4):
    nyq = fs / 2.0

    if low_hz <= 0 or high_hz >= nyq:
        raise ValueError(
            f"Invalid filter {low_hz}-{high_hz} Hz for fs={fs:.3f} Hz"
        )

    sos = signal.butter(
        order,
        [low_hz, high_hz],
        btype="bandpass",
        fs=fs,
        output="sos",
    )

    return signal.sosfiltfilt(sos, x)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("file")
    ap.add_argument("--bin", type=int, required=True)
    ap.add_argument("--rx", type=int, required=True, choices=[1, 2, 3, 4])

    ap.add_argument("--breath-low", type=float, default=0.10)
    ap.add_argument("--breath-high", type=float, default=0.50)

    ap.add_argument("--heart-low", type=float, default=0.70)
    ap.add_argument("--heart-high", type=float, default=3.30)

    ap.add_argument("--order", type=int, default=4)

    ap.add_argument("--save-plot", default=None)
    ap.add_argument("--save-data", default=None)

    args = ap.parse_args()

    t, z, approx_range = load_target_slowtime(
        args.file, args.bin, args.rx
    )

    t, z, gaps, median_dt = longest_continuous_segment(t, z)

    fs = 1.0 / median_dt

    # Phase contains chest displacement information.
    phase = np.unwrap(np.angle(z))

    # Remove long-term linear drift.
    phase_detrended = signal.detrend(phase)

    # Interpolate onto a uniform time grid before digital filtering.
    tu, pu = make_uniform(t, phase_detrended, fs)

    breathing = bandpass_sos(
        pu,
        fs,
        args.breath_low,
        args.breath_high,
        args.order,
    )

    heart = bandpass_sos(
        pu,
        fs,
        args.heart_low,
        args.heart_high,
        args.order,
    )

    # Use relative seconds for plots/output.
    trel = tu - tu[0]

    print("\n" + "=" * 66)
    print("FMCW VITAL-SIGN FILTERING")
    print("=" * 66)
    print(f"File                    : {args.file}")
    print(f"Target FFT bin          : {args.bin}")

    if approx_range is not None:
        print(f"Approx. target range    : {approx_range:.3f} m")

    print(f"Selected RX             : {args.rx}")
    print(f"Frames in clean segment : {len(t)}")
    print(f"Timing gaps detected    : {len(gaps)}")
    print(f"Slow-time sampling rate : {fs:.4f} Hz")
    print(f"Clean duration          : {trel[-1]:.2f} s")
    print(
        f"Breathing band          : "
        f"{args.breath_low:.2f}-{args.breath_high:.2f} Hz "
        f"({args.breath_low*60:.1f}-{args.breath_high*60:.1f} breaths/min)"
    )
    print(
        f"Heart candidate band    : "
        f"{args.heart_low:.2f}-{args.heart_high:.2f} Hz "
        f"({args.heart_low*60:.0f}-{args.heart_high*60:.0f} BPM)"
    )
    print(f"Filter                  : Butterworth order {args.order}, zero-phase")
    print("=" * 66)

    if args.save_data:
        out = Path(args.save_data)
        out.parent.mkdir(parents=True, exist_ok=True)

        np.savez(
            out,
            time=trel,
            detrended_phase=pu,
            breathing=breathing,
            heart_candidate=heart,
            fs=fs,
            target_bin=args.bin,
            rx=args.rx,
            approximate_range=(
                np.nan if approx_range is None else approx_range
            ),
        )
        print(f"Saved filtered data     : {out}")

    if args.save_plot:
        out = Path(args.save_plot)
        out.parent.mkdir(parents=True, exist_ok=True)

        fig, axes = plt.subplots(3, 1, figsize=(12, 8), sharex=True)

        axes[0].plot(trel, pu)
        axes[0].set_ylabel("Phase (rad)")
        axes[0].set_title("Detrended Unwrapped Phase")
        axes[0].grid(True, alpha=0.3)

        axes[1].plot(trel, breathing)
        axes[1].set_ylabel("Amplitude")
        axes[1].set_title(
            f"Breathing Band: {args.breath_low:.2f}-{args.breath_high:.2f} Hz"
        )
        axes[1].grid(True, alpha=0.3)

        axes[2].plot(trel, heart)
        axes[2].set_ylabel("Amplitude")
        axes[2].set_xlabel("Time (s)")
        axes[2].set_title(
            f"Heart Candidate Band: {args.heart_low:.2f}-{args.heart_high:.2f} Hz"
        )
        axes[2].grid(True, alpha=0.3)

        fig.tight_layout()
        fig.savefig(out, dpi=160, bbox_inches="tight")
        plt.close(fig)

        print(f"Saved filtering plot    : {out}")

    print(
        "\nNOTE: The heart-band output may still contain breathing harmonics.\n"
        "Do not select HR from the strongest heart-band peak yet."
    )


if __name__ == "__main__":
    main()
