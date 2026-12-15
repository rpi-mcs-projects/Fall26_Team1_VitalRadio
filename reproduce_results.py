"""Reproduce radar results and report-style plots from the repository root.
Uses the existing final four-script implementation, not the EKG as estimator input.
"""
import argparse
import csv
import os
from pathlib import Path
import re
import subprocess
import sys
import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
HW = ROOT / 'hardware_implementation'
DATA = ROOT / 'data' / '2m new'
OUT = ROOT / 'results' / 'reproduction'
SELECTIONS = {1: (17, 1), 2: (34, 4), 3: (34, 4), 4: (49, 2), 5: (67, 4)}
# Published Table II EKG means. Used only after estimation to reproduce comparison.
REPORT_EKG = {1: 102.10, 2: 103.90, 3: 100.30, 4: 103.40}
sys.path.insert(0, str(HW))
from select_target_h5 import load_h5, range_fft


def run(script, *args):
    env = dict(os.environ, MPLBACKEND='Agg')
    result = subprocess.run([sys.executable, str(HW / script), *map(str, args)],
                            cwd=ROOT, env=env, text=True, capture_output=True)
    if result.returncode:
        raise RuntimeError(result.stdout + result.stderr)
    return result.stdout


def read_value(output, label):
    match = re.search(r'^' + re.escape(label) + r'\s*:\s*([\d.]+)', output, re.M)
    return float(match.group(1)) if match else float('nan')


def trial(distance, number):
    name = f'{distance}m_Run{number:02d}'
    b, rx = SELECTIONS[distance]
    npz = OUT / f'{name}.npz'
    logs = [run('filter_vital_signs_h5.py', DATA / f'{name}.h5', '--bin', b,
                '--rx', rx, '--save-data', npz)]
    logs.append(run('estimate_breathing_filtered.py', npz))
    logs.append(run('estimate_heart_filtered.py', npz))
    (OUT / f'{name}.txt').write_text('\n'.join(logs), encoding='utf-8')
    return dict(distance_m=distance, run=number, fft_bin=b, rx=rx,
                br=read_value(logs[1], 'Robust median BR'),
                hr=read_value(logs[2], 'Final radar HR'),
                windows=read_value(logs[2], 'Supporting windows'))


def save(fig, filename):
    fig.tight_layout()
    fig.savefig(OUT / filename, dpi=170)
    plt.close(fig)


def first_trial_figures(row):
    # Figure 3: same power calculation as target selection, new plot styling.
    def profile(path):
        ranges, z = range_fft(*load_h5(path))
        return ranges, 10 * np.log10(np.mean(np.abs(z)**2, axis=0) + 1e-20)
    r, empty = profile(DATA / 'Empty_Run01.h5')
    _, person = profile(DATA / '1m_Run01.h5')
    fig, ax = plt.subplots(2, 1, sharex=True)
    ax[0].plot(r, empty[:, 0], label='Empty RX1')
    ax[0].plot(r, person[:, 0], label='Person RX1')
    ax[0].set_ylabel('Mean power (dB)'); ax[0].legend()
    for i in range(4):
        ax[1].plot(r, person[:, i]-empty[:, i], label=f'RX{i+1}')
    ax[1].axvspan(.5, 1.5, alpha=.12); ax[1].axvline(r[17], ls='--')
    ax[1].set(xlabel='Range (m)', ylabel='Difference (dB)', xlim=(.5, 5.8)); ax[1].legend()
    save(fig, 'figure3_target_selection.png')
    with np.load(OUT / '1m_Run01.npz') as d:
        t, phase, breathing, heart = (d[k] for k in ('time','detrended_phase','breathing','heart_candidate'))
        fs = float(d['fs'])
    # Figure 4: displacement from phase, 20–60 s excerpt.
    factor = 299792458 / 24.125e9 / (4*np.pi) * 1000
    mask = (t >= 20) & (t <= 60)
    fig, ax = plt.subplots(3, 1, sharex=True)
    for a, signal, title in zip(ax, (phase, breathing, heart), ('Raw','Breathing','Heart candidate')):
        a.plot(t[mask], signal[mask]*factor); a.set_ylabel(f'{title} (mm)')
    ax[-1].set_xlabel('Time (s)'); save(fig, 'figure4_displacement.png')
    # Figure 5: 10 s phase spectrum starting at 18 s. Illustrative harmonic markers.
    x = phase[(t >= 18) & (t < 28)]; x = x - np.mean(x)
    nfft = 8192
    f = np.fft.rfftfreq(nfft, 1/fs)*60
    power = np.abs(np.fft.rfft(x*np.hanning(len(x)), nfft))**2
    fig, ax = plt.subplots()
    ax.plot(f, 10*np.log10(np.maximum(power/power.max(), 1e-12)))
    ax.axvspan(40, 200, alpha=.12, label='Conventional HR band')
    for i in range(1, 4): ax.axvline(i*row['hr'], ls='--', label='HR harmonics' if i==1 else None)
    for i in range(1, int(350/row['br'])+1): ax.axvline(i*row['br'], ls=':', alpha=.16)
    ax.set(xlim=(0, 350), ylim=(-70, 2), xlabel='Frequency (per minute)', ylabel='Relative power (dB)'); ax.legend()
    save(fig, 'figure5_phase_spectrum.png')


def compare(rows):
    first = [r for r in rows if r['distance_m']==1]
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].plot([r['run'] for r in first], [r['hr'] for r in first], 'o-', label='Radar')
    ax[0].plot([r['run'] for r in first], [REPORT_EKG[r['run']] for r in first], 's-', label='Report EKG')
    ax[0].set(xlabel='Run (1 m)', ylabel='Heart rate (BPM)'); ax[0].legend()
    for r in rows:
        good = r['windows'] >= 5
        ax[1].plot(r['hr'], r['distance_m'], marker='o', color='C0', fillstyle='full' if good else 'none')
    ax[1].axvspan(100.3, 103.9, alpha=.15); ax[1].set(xlabel='Radar HR (BPM)', ylabel='Distance (m)', yticks=range(1,6)); ax[1].invert_yaxis()
    save(fig, 'figure6_heart_rate.png')
    if len(first)==4:
        e = np.array([r['hr']-REPORT_EKG[r['run']] for r in first]); ref=np.array(list(REPORT_EKG.values()))
        print(f'Table II (published EKG means): MAE {np.mean(abs(e)):.2f}, RMSE {np.sqrt(np.mean(e**2)):.2f}, median error {np.median(abs(e)):.2f} BPM; median accuracy {100*np.median(1-abs(e)/ref):.2f}%')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--first-only', action='store_true', help='Smoke test with 1 m Run 1 only')
    args=p.parse_args(); OUT.mkdir(parents=True, exist_ok=True); start=time.perf_counter()
    pairs=[(1,1)] if args.first_only else [(d,n) for d in SELECTIONS for n in range(1,5)]
    rows=[]
    for d,n in pairs:
        row=trial(d,n); rows.append(row); print(row, flush=True)
    name='first_trial.csv' if args.first_only else 'hardware_summary.csv'
    with (OUT/name).open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    first_trial_figures(rows[0])
    if not args.first_only: compare(rows)
    print(f'Output: {OUT}; elapsed {time.perf_counter()-start:.1f} s')

if __name__ == '__main__':
    main()
