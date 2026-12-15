"""Vital-Radio-inspired periodicity diagnostic for recorded TinyRad H5 data.
Adib et al., CHI 2015, Step 2 and footnote 3.
Uses existing range FFT and gap preprocessing; no ECG input.
A passing window is periodic, not necessarily motion-free or cardiac.
"""
import argparse
import csv
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.signal import detrend
from estimate_heart_h5 import load_h5, range_fft
from signal_preprocessing import keep_longest_segment


def periodicity(phase, fs, band=None):
    # Rectangular, unpadded FFT: paper does not specify taper for Step 2.
    x = detrend(phase)
    f = np.fft.rfftfreq(len(x), 1/fs)
    p = abs(np.fft.rfft(x))**2
    mask = (f > 0) & (f < fs/2)  # exclude DC and Nyquist
    if band is not None:
        mask &= (f >= band[0]) & (f <= band[1])
    f, p = f[mask], p[mask]
    if len(p) < 2 or not np.all(np.isfinite(p)) or p.max() <= 0:
        return np.nan, np.nan, np.nan
    k = int(np.argmax(p))
    other = np.mean(np.delete(p,k))
    return (float(p[k]/other) if other > 0 else np.inf,
            float(f[k]), float(p[k]/p.sum()))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('file', type=Path)
    ap.add_argument('--bin', type=int, default=13, help='Use bin 13 (1.059 m in current setup) for consistent comparison.')
    ap.add_argument('--rx', type=int, choices=[1,2,3,4], default=None, help='Omit to test all four channels.')
    ap.add_argument('--window-seconds', type=float, default=30)
    ap.add_argument('--step-seconds', type=float, default=5)
    ap.add_argument('--threshold', type=float, default=5)
    a = ap.parse_args()
    if not all(np.isfinite([a.window_seconds,a.step_seconds,a.threshold])) or min(a.window_seconds,a.step_seconds,a.threshold)<=0:
        ap.error('Window, step and threshold must be positive and finite.')
    raw,time,*cfg=load_h5(a.file)
    ranges,z=range_fft(raw,*cfg)
    if not 0 <= a.bin < len(ranges):
        ap.error('Invalid range bin.')
    start=time[0]
    z,time=keep_longest_segment(z[:,a.bin,:],time)
    t=time-time[0]
    dt=np.median(np.diff(t)); fs=1/dt
    if fs <= 5:
        ap.error('Sampling rate too low for supplementary band test.')
    u=np.arange(0,t[-1],dt)
    n=int(round(a.window_seconds*fs)); step=int(round(a.step_seconds*fs))
    if n<4 or step<1 or len(u)<n:
        ap.error('Not enough continuous data for a complete requested window.')
    starts=list(range(0,len(u)-n+1,step))
    offset=time[0]-start
    channels=[a.rx] if a.rx else list(range(1,5))
    rows=[]
    fig,axes=plt.subplots(len(channels),2,figsize=(12,2.8*len(channels)),squeeze=False)
    print(f'Range bin {a.bin} | {ranges[a.bin]:.6f} m | fs {fs:.6f} Hz')
    print(f'Window {n/fs:.3f} s | step {step/fs:.3f} s | {len(starts)} windows per RX | threshold {a.threshold:g}')
    print('Primary test: all positive FFT bins excluding Nyquist; supplemental 0.1-2.5 Hz score is exploratory.')
    print('RX Start(s) End(s) Peak(Hz) Ratio    BandRatio Status')
    for ax,rx in zip(axes,channels):
        phase=np.interp(u,t,np.unwrap(np.angle(z[:,rx-1])))
        ax[0].plot(u+offset,detrend(phase),lw=.8)
        rr=[]
        for j in starts:
            w=phase[j:j+n]
            score,f,frac=periodicity(w,fs)
            bandscore,bf,_=periodicity(w,fs,(.1,2.5))
            passed=not np.isnan(score) and score>=a.threshold
            row=dict(rx=rx,bin=a.bin,range_m=float(ranges[a.bin]),start_s=float(u[j]+offset),end_s=float(u[j+n-1]+offset),center_s=float((u[j]+u[j+n-1])/2+offset),peak_hz=f,peak_power_fraction=frac,periodicity_ratio=score,band_ratio=bandscore,band_peak_hz=bf,status='PASS' if passed else 'REJECT')
            rows.append(row);rr.append(row)
            print(f'{rx:2d} {row["start_s"]:8.2f} {row["end_s"]:6.2f} {f:8.3f} {score:8.2f} {bandscore:9.2f} {row["status"]}')
            if not passed:
                ax[0].axvspan(row['start_s'],row['end_s'],color='tab:red',alpha=.13)
        ax[0].set(title=f'RX{rx}: detrended phase (red = rejected window)',xlabel='Original recording time (s)',ylabel='Phase (rad)')
        ax[1].plot([r['center_s'] for r in rr],[r['periodicity_ratio'] for r in rr],'o-',label='All positive bins')
        ax[1].plot([r['center_s'] for r in rr],[r['band_ratio'] for r in rr],'s--',label='0.1–2.5 Hz (diagnostic)')
        ax[1].axhline(a.threshold,color='gray',ls=':',label='Primary threshold')
        ax[1].set(title=f'RX{rx}: periodicity scores',xlabel='Window center (s)',ylabel='Peak / mean remaining power')
        ax[1].legend(fontsize=8)
    print('\n===== PERIODICITY SUMMARY =====')
    for rx in channels:
        rr=[r for r in rows if r['rx']==rx]
        count=sum(r['status']=='PASS' for r in rr)
        print(f'RX{rx}: {count}/{len(rr)} windows pass ({100*count/len(rr):.1f}%)')
    stem=f'{a.file.stem}_bin{a.bin}_motion_rejection'+(f'_rx{a.rx}' if a.rx else '')
    with open(stem+'.csv','w',newline='',encoding='utf-8') as out:
        writer=csv.DictWriter(out,fieldnames=list(rows[0])); writer.writeheader();writer.writerows(rows)
    fig.suptitle('Vital-Radio-inspired periodicity diagnostic (not a motion ground truth)')
    fig.tight_layout();fig.savefig(stem+'.png',dpi=160);plt.close(fig)
    print(f'Saved {stem}.csv and {stem}.png')
    print('PASS does not prove motion-free data or valid heart rate. No vital-sign estimates are changed.')

if __name__=='__main__':
    main()
