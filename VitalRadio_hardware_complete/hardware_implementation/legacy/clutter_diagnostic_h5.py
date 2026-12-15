"""Compare original phase and complex-mean subtraction on TinyRad data.

Diagnostic only: neither method nor receiver is selected using ECG.
Requires the existing estimate_heart_h5.py and signal_preprocessing.py.
"""
import argparse
import csv
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import butter, sosfiltfilt, detrend, find_peaks

from estimate_heart_h5 import load_h5, range_fft
from signal_preprocessing import keep_longest_segment


def spectrum(phase, fs, band):
    filt = sosfiltfilt(butter(4, band, btype='bandpass', fs=fs,
                             output='sos'), phase)
    f = np.fft.rfftfreq(len(filt), 1 / fs)
    mag = np.abs(np.fft.rfft(filt * np.hanning(len(filt))))
    return f, mag


def breathing(phase, fs):
    f, mag = spectrum(phase, fs, (0.1, 0.5))
    idx = np.flatnonzero((f >= 0.1) & (f <= 0.5))
    if not len(idx) or np.max(mag[idx]) <= 0:
        return np.nan
    return f[idx[np.argmax(mag[idx])]]


def heart(phase, fs, br, max_harmonic):
    f, mag = spectrum(phase, fs, (0.8, 2.5))
    idx = np.flatnonzero((f >= 0.8) & (f <= 2.5))
    candidates = idx[find_peaks(mag[idx])[0]]
    for k in sorted(candidates, key=lambda k: mag[k], reverse=True):
        if np.isfinite(br) and all(abs(f[k] - h * br) >= 0.05
                                  for h in range(2, max_harmonic + 1)):
            return f[k] * 60, f, mag
    # Do not silently promote a rejected peak.
    return np.nan, f, mag


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('file', type=Path)
    p.add_argument('--bin', type=int, required=True)
    p.add_argument('--rx', type=int, choices=range(1, 5), required=True)
    p.add_argument('--window-seconds', type=float, default=20)
    p.add_argument('--step-seconds', type=float, default=10)
    p.add_argument('--show', action='store_true')
    a = p.parse_args()
    if not (np.isfinite(a.window_seconds) and a.window_seconds >= 10
            and np.isfinite(a.step_seconds) and a.step_seconds > 0):
        p.error('Window must be at least 10 s and step must be positive.')
    raw, time, adc_fs, f0, f1, ramp = load_h5(a.file)
    ranges, fft_data = range_fft(raw, adc_fs, f0, f1, ramp)
    if not 0 <= a.bin < len(ranges):
        p.error('Invalid FFT bin.')
    start = time[0]
    z, time = keep_longest_segment(fft_data[:, a.bin, a.rx - 1], time)
    dt = np.median(np.diff(time))
    fs = 1 / dt
    if fs <= 5:
        p.error('Sampling rate too low for the heart band.')
    t = np.arange(0, time[-1] - time[0], dt)
    offset = time[0] - start
    n = int(a.window_seconds * fs)
    step = int(a.step_seconds * fs)
    if step < 1 or len(t) < n:
        p.error('No complete window or invalid step.')
    print(f'Range: {ranges[a.bin]:.6f} m | RX{a.rx} | fs: {fs:.6f} Hz')
    print('Full FFT: harmonics 2-8; windows: harmonics 2-9; tolerance 0.05 Hz.')
    print('Breathing is estimated separately per method; no ECG input.')
    fig, ax = plt.subplots(2, 2, figsize=(12, 8))
    rows = []
    summary = []
    for name, x in [('original', z), ('mean_subtracted', z - np.mean(z))]:
        if np.max(np.abs(x)) <= np.finfo(float).eps:
            print(f'{name}: degenerate complex signal; skipped.')
            continue
        ph = detrend(np.unwrap(np.angle(x)))
        uniform = np.interp(t, time - time[0], ph)
        br = breathing(uniform, fs)
        hr, f, mag = heart(uniform, fs, br, 8)
        rates = []
        for i in range(0, len(t) - n + 1, step):
            rate, _, _ = heart(uniform[i:i+n], fs, br, 9)
            rates.append(rate)
            rows.append([name, 'window', offset+t[i], offset+t[i+n-1],
                         br*60, rate])
        valid = np.asarray(rates)[np.isfinite(rates)]
        avg = np.mean(valid) if len(valid) else np.nan
        sd = np.std(valid) if len(valid) >= 2 else np.nan
        rows.append([name, 'full', offset, offset+t[-1], br*60, hr])
        print(f'\n{name}:')
        print(f'  Breathing: {br*60:.2f} breaths/min')
        print(f'  Full FFT heart rate: {hr:.2f} BPM')
        print('  Window HR: ' + ', '.join(f'{v:.2f}' for v in rates))
        print(f'  Valid windows: {len(valid)}/{len(rates)}')
        print(f'  Window mean: {avg:.2f} BPM | SD: {sd:.2f} BPM')
        # Small complex magnitude can make phase highly sensitive to noise.
        ratio = np.percentile(np.abs(x), 5) / np.median(np.abs(x)) if np.median(np.abs(x)) else np.nan
        print(f'  5th percentile / median magnitude: {ratio:.3f}')
        summary.append([name, br*60, hr, len(valid), len(rates), avg, sd, ratio])
        ax[0,0].plot(x.real, x.imag, '.', ms=2, alpha=.5, label=name)
        ax[0,1].plot(t+offset, uniform, label=name)
        band = (f >= .8) & (f <= 2.5)
        norm = np.max(mag[band])
        ax[1,0].plot(f[band]*60, mag[band]/norm if norm else mag[band], label=name)
        centers = [offset+(t[i]+t[i+n-1])/2 for i in range(0,len(t)-n+1,step)]
        ax[1,1].plot(centers, rates, 'o-', label=name)
    ax[0,0].set(title='Complex I/Q', xlabel='I', ylabel='Q', aspect='equal')
    ax[0,1].set(title='Detrended phase', xlabel='Recording time (s)', ylabel='rad')
    ax[1,0].set(title='Normalized heart spectrum', xlabel='BPM', ylabel='Relative magnitude')
    ax[1,1].set(title='Window heart-rate candidates', xlabel='Recording time (s)', ylabel='BPM')
    for pane in ax.flat:
        pane.grid(alpha=.2)
        pane.legend()
    fig.tight_layout()
    stem = f'{a.file.stem}_bin{a.bin}_rx{a.rx}_clutter'
    fig.savefig(stem+'.png', dpi=160)
    with open(stem+'_windows.csv', 'w', newline='') as out:
        w = csv.writer(out)
        w.writerow(['method','interval','start_s','end_s','breaths_per_min','heart_bpm'])
        w.writerows(rows)
    with open(stem+'_summary.csv', 'w', newline='') as out:
        w = csv.writer(out)
        w.writerow(['method','breaths_per_min','heart_bpm','valid_windows','total_windows','window_mean_bpm','window_sd_bpm','magnitude_p05_over_median'])
        w.writerows(summary)
    print(f'\nSaved {stem}.png and two CSV files.')
    if a.show:
        plt.show()
    plt.close(fig)


if __name__ == '__main__':
    main()
