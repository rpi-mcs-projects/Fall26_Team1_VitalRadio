"""Exploratory ECG-blind ranking of TinyRad heart-rate candidates.
Requires the updated estimate_heart_h5.py and signal_preprocessing.py.
No automatic validated heart-rate output: scores are experimental.
"""
import argparse
import csv
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import butter, sosfiltfilt, detrend, find_peaks
from estimate_heart_h5 import load_h5, range_fft
from signal_preprocessing import keep_longest_segment


def spectrum(x, fs, band):
    x = sosfiltfilt(butter(4, band, btype='bandpass', fs=fs,
                           output='sos'), detrend(x))
    f = np.fft.rfftfreq(len(x), 1 / fs)
    power = np.abs(np.fft.rfft(x * np.hanning(len(x)))) ** 2
    return f, power


def heart_spectrum(x, fs, br):
    f, p = spectrum(x, fs, (0.8, 2.5))
    band = (f >= .8) & (f <= 2.5)
    # Same fixed rule for every full segment and window, using
    # channel-specific full-segment breathing frequency.
    harmonic = np.zeros(len(f), dtype=bool)
    for h in range(2, int(np.ceil(2.55 / br)) + 1):
        harmonic |= np.abs(f - h * br) < .05
    peaks = find_peaks(p)[0]
    peaks = peaks[band[peaks] & ~harmonic[peaks]]
    total = np.sum(p[band])
    if not np.isfinite(total) or total <= 0:
        return []
    # Normalize by all heart-band energy (including rejected peaks).
    return sorted([(float(f[k]), float(p[k] / total)) for k in peaks],
                  key=lambda item: item[1], reverse=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('empty', type=Path)
    parser.add_argument('person', type=Path)
    parser.add_argument('--range-min', type=float, default=.5)
    parser.add_argument('--range-max', type=float, default=2.)
    parser.add_argument('--neighbor-bins', type=int, default=3)
    parser.add_argument('--window-seconds', type=float, default=20.)
    parser.add_argument('--step-seconds', type=float, default=10.)
    parser.add_argument('--match-bpm', type=float, default=6.)
    a = parser.parse_args()
    if not (0 <= a.range_min < a.range_max and a.neighbor_bins >= 0
            and a.window_seconds >= 10 and a.step_seconds > 0 and a.match_bpm > 0):
        parser.error('Invalid search or window settings.')
    eraw, _, *ecfg = load_h5(a.empty)
    raw, time, *cfg = load_h5(a.person)
    if not np.allclose(ecfg, cfg, rtol=1e-8, atol=0):
        parser.error('Radar configurations differ.')
    ranges, z = range_fft(raw, *cfg)
    _, ez = range_fft(eraw, *ecfg)
    inc = 10*np.log10((np.mean(abs(z)**2, axis=0)+1e-20) /
                      (np.mean(abs(ez)**2, axis=0)+1e-20))
    allowed = np.flatnonzero((ranges >= a.range_min) & (ranges <= a.range_max))
    if not len(allowed):
        parser.error('No range bins in search interval.')
    j, r = np.unravel_index(np.argmax(inc[allowed]), inc[allowed].shape)
    center = int(allowed[j])
    bins = allowed[np.abs(allowed-center) <= a.neighbor_bins]
    data, time = keep_longest_segment(z[:, bins, :], time)
    t = time-time[0]
    dt = np.median(np.diff(t)); fs = 1/dt
    u = np.arange(0, t[-1], dt)
    n = int(a.window_seconds*fs); step = int(a.step_seconds*fs)
    if fs <= 5 or step < 1 or len(u) < n:
        parser.error('Insufficient continuous data for requested windows.')
    starts = list(range(0, len(u)-n+1, step))
    rows = []
    print(f'Reflection target: bin {center}, RX{r+1}; {len(starts)} complete windows')
    print('Rank uses no ECG: geometric mean of full peak power fraction and mean matched window power fraction.')
    for j, b in enumerate(bins):
        for rx in range(data.shape[2]):
            if inc[b, rx] <= 0:
                continue
            phase = detrend(np.unwrap(np.angle(data[:, j, rx])))
            phase = np.interp(u, t, phase)
            f, p = spectrum(phase, fs, (.1,.5))
            band = np.flatnonzero((f >= .1) & (f <= .5))
            if not len(band) or np.max(p[band]) <= 0:
                continue
            br = f[band[np.argmax(p[band])]]
            full = heart_spectrum(phase, fs, br)
            wins = [heart_spectrum(phase[i:i+n], fs, br) for i in starts]
            for freq, frac in full:
                matched = [max((q for v,q in w if abs(v-freq)*60 <= a.match_bpm),
                               default=0.) for w in wins]
                dominant = sum(bool(w) and abs(w[0][0]-freq)*60 <= a.match_bpm for w in wins)
                score = np.sqrt(frac*np.mean(matched))
                rows.append(dict(bin=int(b), range_m=float(ranges[b]), rx=rx+1,
                    increase_db=float(inc[b,rx]), breathing_bpm=float(br*60),
                    heart_candidate_bpm=freq*60, full_power_fraction=frac,
                    mean_window_power_fraction=float(np.mean(matched)),
                    dominant_windows=dominant, total_windows=len(wins), score=float(score),
                    window_top_bpm=';'.join(f'{w[0][0]*60:.2f}' if w else 'nan' for w in wins)))
    if not rows:
        parser.error('No accepted spectral candidates.')
    rows.sort(key=lambda row: row['score'], reverse=True)
    stem = a.person.stem+'_receiver_quality'
    with open(stem+'.csv','w',newline='',encoding='utf-8') as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print('\n===== ECG-BLIND CANDIDATE RANKING =====')
    print('Rank Bin RX  BR       HR       Score    Dominant windows')
    for i,row in enumerate(rows[:10],1):
        print(f"{i:4d} {row['bin']:3d} {row['rx']:2d} {row['breathing_bpm']:7.2f} {row['heart_candidate_bpm']:8.2f} {row['score']:8.4f} {row['dominant_windows']}/{row['total_windows']}")
    best = rows[0]
    alternative = next((r for r in rows if abs(r['heart_candidate_bpm']-best['heart_candidate_bpm']) > a.match_bpm),None)
    print(f"Top candidate: bin {best['bin']} RX{best['rx']}, {best['heart_candidate_bpm']:.2f} BPM")
    print('Window dominant BPM: '+best['window_top_bpm'])
    if alternative:
        print(f"Competing frequency: {alternative['heart_candidate_bpm']:.2f} BPM, score {alternative['score']:.4f}")
    print('Diagnostic only: scores are heuristic, not confidence probabilities; overlapping windows and bins are correlated.')
    print('No validated heart-rate selection. Compare frozen rules against independent trials.')
    top = rows[:10]
    fig, ax = plt.subplots(figsize=(9,5))
    labels = [f"bin {r['bin']} RX{r['rx']} | {r['heart_candidate_bpm']:.1f} BPM" for r in top]
    ax.barh(labels[::-1], [r['score'] for r in top[::-1]])
    ax.set(xlabel='Heuristic spectral persistence score',title='ECG-blind heart-rate candidate ranking')
    fig.tight_layout(); fig.savefig(stem+'.png',dpi=160); plt.close(fig)
    print(f'Saved {stem}.csv and {stem}.png')


if __name__ == '__main__':
    main()
