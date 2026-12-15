"""Vital-Radio Step 3 heart-rate diagnostic for TinyRad H5 recordings.
Adib et al., CHI 2015, Fig. 6 and Eq. 2. No ECG input.
Uses existing gap-aware preprocessing; does not apply motion flags as rejection.
"""
import argparse
import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.signal import detrend, find_peaks
from estimate_heart_h5 import load_h5, range_fft
from signal_preprocessing import keep_longest_segment


def estimate_window(phase, fs):
    """Unpadded Hann FFT; local maximum inside 40–200 BPM; positive-bin IFFT."""
    n = len(phase)
    t = np.arange(n) / fs
    x = detrend(np.asarray(phase, dtype=float))
    spectrum = np.fft.fft(x * np.hanning(n))
    f = np.fft.fftfreq(n, 1/fs)
    mag = np.abs(spectrum)
    band = np.flatnonzero((f >= 40/60) & (f <= 200/60))
    result = dict(coarse_bpm=np.nan, refined_bpm=np.nan, phase_r2=np.nan,
                  min_to_median_envelope=np.nan, status='NO_LOCAL_PEAK')
    if len(band) < 3 or not np.all(np.isfinite(x)):
        return result
    # Search interior of filtered band so a boundary maximum cannot win.
    peaks = band[find_peaks(mag[band])[0]]
    if not len(peaks):
        return result
    k = int(peaks[np.argmax(mag[peaks])])
    if mag[k] <= np.finfo(float).eps * max(1., np.max(mag)):
        return result
    result['coarse_bpm'] = float(60*f[k])
    # Keep only positive-frequency peak and its two adjacent bins.
    # Do not restore negative-frequency conjugates: complex phase is needed.
    selected = np.zeros(n, dtype=complex)
    selected[k-1:k+2] = spectrum[k-1:k+2]
    analytic = np.fft.ifft(selected)
    amp = np.abs(analytic)
    med = np.median(amp)
    if med <= 0:
        result['status'] = 'ZERO_ENVELOPE'
        return result
    result['min_to_median_envelope'] = float(amp.min()/med)
    if np.any(amp <= 1e-10*med):
        result['status'] = 'NEAR_ZERO_ENVELOPE'
        return result
    angle = np.unwrap(np.angle(analytic))
    slope, intercept = np.polyfit(t, angle, 1)
    fit = slope*t+intercept
    ss = np.sum((angle-angle.mean())**2)
    result['phase_r2'] = float(1-np.sum((angle-fit)**2)/ss) if ss>0 else np.nan
    bpm = float(60*slope/(2*np.pi))
    if not 40<=bpm<=200 or abs(bpm-result['coarse_bpm'])>60*fs/n:
        result['status'] = 'REFINEMENT_OUT_OF_RANGE'
        return result
    result['refined_bpm'] = bpm
    result['status'] = 'CANDIDATE'
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('file',type=Path)
    p.add_argument('--bin',type=int,default=13)
    p.add_argument('--rx',type=int,choices=[1,2,3,4])
    p.add_argument('--window-seconds',type=float,default=10)
    p.add_argument('--step-seconds',type=float,default=5)
    a=p.parse_args()
    if not np.all(np.isfinite([a.window_seconds,a.step_seconds])) or min(a.window_seconds,a.step_seconds)<=0:
        p.error('Window and step must be positive and finite.')
    raw,time,*cfg=load_h5(a.file)
    ranges,z=range_fft(raw,*cfg)
    if not 0<=a.bin<len(ranges): p.error('Invalid FFT bin.')
    original_start=time[0]
    z,time=keep_longest_segment(z[:,a.bin,:],time)
    t=time-time[0]; offset=time[0]-original_start
    dt=np.median(np.diff(t)); fs=1/dt
    if fs<=2*200/60: p.error('Sampling rate too low for 200 BPM search limit.')
    u=np.arange(0,t[-1],dt)
    n=int(round(a.window_seconds*fs)); step=int(round(a.step_seconds*fs))
    if n<8 or step<1 or len(u)<n: p.error('Insufficient data for requested windows.')
    starts=list(range(0,len(u)-n+1,step))
    channels=[a.rx] if a.rx else [1,2,3,4]
    rows=[]
    print(f'Bin {a.bin} | range {ranges[a.bin]:.6f} m | fs {fs:.6f} Hz')
    print(f'Window {n/fs:.3f} s | step {step/fs:.3f} s | {len(starts)} windows/RX | FFT spacing {60*fs/n:.3f} BPM')
    print('RX Start(s) End(s) Coarse(BPM) Refined(BPM) PhaseR2 Status')
    fig,axes=plt.subplots(len(channels),1,figsize=(10,2.8*len(channels)),squeeze=False)
    for rx,ax in zip(channels,axes[:,0]):
        phase=np.interp(u,t,np.unwrap(np.angle(z[:,rx-1])))
        rr=[]
        for j in starts:
            est=estimate_window(phase[j:j+n],fs)
            row=dict(rx=rx,bin=a.bin,range_m=float(ranges[a.bin]),start_s=float(u[j]+offset),end_s=float(u[j+n-1]+offset),center_s=float((u[j]+u[j+n-1])/2+offset),**est)
            rr.append(row);rows.append(row)
            print(f'{rx:2d} {row["start_s"]:8.2f} {row["end_s"]:6.2f} {est["coarse_bpm"]:11.2f} {est["refined_bpm"]:12.2f} {est["phase_r2"]:7.4f} {est["status"]}')
        ax.plot([r['center_s'] for r in rr],[r['coarse_bpm'] for r in rr],'o--',label='Coarse FFT')
        ax.plot([r['center_s'] for r in rr],[r['refined_bpm'] for r in rr],'s-',label='Three-bin phase regression')
        ax.set(title=f'RX{rx}',xlabel='Original recording time (s)',ylabel='Candidate BPM',ylim=(35,205));ax.grid(alpha=.25);ax.legend()
    print('\n===== PAPER-INSPIRED HEART RATE SUMMARY =====')
    for rx in channels:
        rr=[r for r in rows if r['rx']==rx]; v=np.array([r['refined_bpm'] for r in rr]); v=v[np.isfinite(v)]
        if len(v): print(f'RX{rx}: {len(v)}/{len(rr)} numerical candidates | mean {v.mean():.2f} | median {np.median(v):.2f} | SD {v.std():.2f} BPM')
        else: print(f'RX{rx}: no numerical candidate')
    stem=f'{a.file.stem}_bin{a.bin}_vitalradio_heart'+(f'_rx{a.rx}' if a.rx else '')
    with open(stem+'.csv','w',newline='',encoding='utf-8') as fh:
        writer=csv.DictWriter(fh,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    fig.suptitle('Vital-Radio-inspired heart-rate frequency refinement');fig.tight_layout();fig.savefig(stem+'.png',dpi=150);plt.close(fig)
    print(f'Saved {stem}.csv and {stem}.png')
    print('Candidates are not validated HR estimates. No motion windows are discarded; no ECG input or automatic receiver choice.')

if __name__=='__main__': main()
