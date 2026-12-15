"""Compare original phase, mean subtraction and circle fitting on TinyRad data.

Diagnostic only: neither method nor receiver is selected using ECG.
Requires the existing estimate_heart_h5.py and signal_preprocessing.py.
"""
import argparse
import csv
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import butter, sosfiltfilt, detrend, find_peaks
from scipy.optimize import least_squares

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


def fit_circle(z):
    """Fit a geometric circle with a robust radial loss (diagnostic only)."""
    xy = np.column_stack((z.real, z.imag))
    origin = xy.mean(axis=0)
    scale = np.sqrt(np.mean(np.sum((xy - origin)**2, axis=1)))
    if not np.isfinite(scale) or scale <= np.finfo(float).eps:
        raise ValueError('Degenerate I/Q distribution.')
    q = (xy - origin) / scale
    design = np.column_stack((2*q, np.ones(len(q))))
    coeff, _, rank, _ = np.linalg.lstsq(design, np.sum(q*q, axis=1), rcond=None)
    if rank < 3:
        raise ValueError('I/Q points do not identify a circle.')
    a, b, c = coeff
    radius_sq = c + a*a + b*b
    if radius_sq <= 0:
        raise ValueError('Invalid initial circle radius.')
    fit = least_squares(
        lambda p: np.linalg.norm(q - p[:2], axis=1) - p[2],
        [a, b, np.sqrt(radius_sq)],
        bounds=([-np.inf, -np.inf, 1e-6], [np.inf, np.inf, np.inf]),
        loss='soft_l1', f_scale=0.1, max_nfev=2000)
    if not fit.success or not np.all(np.isfinite(fit.x)):
        raise ValueError('Circle fit did not converge.')
    center = complex(*(origin + scale*fit.x[:2]))
    radius = scale * fit.x[2]
    corrected = z - center
    residual = np.sqrt(np.mean((np.abs(corrected)-radius)**2))/radius
    angles = np.sort(np.angle(corrected) % (2*np.pi))
    coverage = np.degrees(2*np.pi - np.max(np.diff(np.r_[angles, angles[0]+2*np.pi])))
    condition = np.linalg.cond(fit.jac)
    ratio = np.percentile(np.abs(corrected), 5)/np.median(np.abs(corrected))
    return corrected, center, radius, residual, coverage, condition, ratio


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
    methods = [('original', z), ('mean_subtracted', z - np.mean(z))]
    fit_info = []
    try:
        corrected, center, radius, residual, coverage, condition, ratio = fit_circle(z)
        # Exploratory quality flags, not validated acceptance thresholds.
        flags = []
        if residual > 0.20:
            flags.append('large radial residual (>20%)')
        if coverage < 90:
            flags.append('short angular coverage (<90 deg)')
        if condition > 100:
            flags.append('ill-conditioned fit (>100)')
        if ratio < 0.20:
            flags.append('low corrected magnitude ratio (<0.20)')
        quality = '; '.join(flags) if flags else 'no exploratory flags; not validated'
        print('\n===== CIRCLE FIT DIAGNOSTIC =====')
        print(f'Center: {center.real:.3f} + j({center.imag:.3f})')
        print(f'Radius: {radius:.3f}')
        print(f'Normalized radial RMS residual: {100*residual:.2f}%')
        print(f'Angular coverage: {coverage:.2f} deg')
        print(f'Jacobian condition number: {condition:.2f}')
        print(f'Magnitude p05/median: {ratio:.3f}')
        print(f'Quality: {quality}')
        print('Exploratory fit only; not automatically selected.')
        fit_info.append([center.real,center.imag,radius,residual,coverage,condition,ratio,quality])
        methods.append(('circle_fitted', corrected))
        theta = np.linspace(0,2*np.pi,361)
        circle = center + radius*np.exp(1j*theta)
        ax[0,0].plot(circle.real,circle.imag,'k--',lw=1,label='fitted circle (original coordinates)')
        ax[0,0].plot(center.real,center.imag,'kx',label='fitted center')
    except (ValueError, np.linalg.LinAlgError) as exc:
        print(f'Circle fitting unavailable: {exc}')
    for name, x in methods:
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
    stem = f'{a.file.stem}_bin{a.bin}_rx{a.rx}_circle'
    fig.savefig(stem+'.png', dpi=160)
    with open(stem+'_windows.csv', 'w', newline='') as out:
        w = csv.writer(out)
        w.writerow(['method','interval','start_s','end_s','breaths_per_min','heart_bpm'])
        w.writerows(rows)
    with open(stem+'_summary.csv', 'w', newline='') as out:
        w = csv.writer(out)
        w.writerow(['method','breaths_per_min','heart_bpm','valid_windows','total_windows','window_mean_bpm','window_sd_bpm','magnitude_p05_over_median'])
        w.writerows(summary)
    with open(stem+'_fit.csv','w',newline='') as out:
        w=csv.writer(out)
        w.writerow(['center_i','center_q','radius','normalized_radial_rms','angular_coverage_deg','jacobian_condition','magnitude_p05_over_median','quality'])
        w.writerows(fit_info)
    print(f'\nSaved {stem}.png and three CSV files.')
    if a.show:
        plt.show()
    plt.close(fig)


if __name__ == '__main__':
    main()
