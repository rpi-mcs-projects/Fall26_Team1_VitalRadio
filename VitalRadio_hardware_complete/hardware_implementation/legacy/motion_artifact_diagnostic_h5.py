"""Exploratory drift and abrupt-phase-change diagnostic for TinyRad recordings.
Requires estimate_heart_h5.py, signal_preprocessing.py and motion_rejection_h5.py.
No ECG input. Flags are not validated motion labels or heart-rate quality labels.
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
from motion_rejection_h5 import periodicity


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('file', type=Path)
    p.add_argument('--bin', type=int, default=13)
    p.add_argument('--rx', type=int, choices=[1,2,3,4])
    p.add_argument('--window-seconds', type=float, default=30)
    p.add_argument('--step-seconds', type=float, default=5)
    p.add_argument('--threshold', type=float, default=5, help='Periodicity ratio threshold')
    p.add_argument('--drift-fraction', type=float, default=.5, help='Flag if > this fraction of 0-2.5 Hz power lies below 0.1 Hz')
    p.add_argument('--jump-mad', type=float, default=6, help='Robust outlier threshold for phase velocity')
    p.add_argument('--jump-floor-rad', type=float, default=.3, help='Minimum velocity threshold, expressed as radians per median frame interval')
    a = p.parse_args()
    params=[a.window_seconds,a.step_seconds,a.threshold,a.drift_fraction,a.jump_mad,a.jump_floor_rad]
    if not np.all(np.isfinite(params)) or min(params)<=0 or a.drift_fraction>=1:
        p.error('Settings must be finite and positive; drift fraction must be less than one.')
    raw,time,*cfg = load_h5(a.file)
    ranges,z = range_fft(raw,*cfg)
    if not 0<=a.bin<len(ranges): p.error('Invalid range bin.')
    original_start=time[0]
    z,time=keep_longest_segment(z[:,a.bin,:],time)
    t=time-time[0]; offset=time[0]-original_start
    dt=np.median(np.diff(t)); fs=1/dt
    if fs<=5: p.error('Sampling frequency must exceed 5 Hz.')
    u=np.arange(0,t[-1],dt)
    n=int(round(a.window_seconds*fs)); step=int(round(a.step_seconds*fs))
    if n<4 or step<1 or len(u)<n: p.error('Insufficient continuous data for requested windows.')
    starts=list(range(0,len(u)-n+1,step))
    channels=[a.rx] if a.rx else list(range(1,5))
    rows=[]
    fig,axes=plt.subplots(len(channels),2,figsize=(12,3*len(channels)),squeeze=False)
    print(f'Bin {a.bin} | range {ranges[a.bin]:.6f} m | fs {fs:.6f} Hz | {len(starts)} windows/RX')
    print('Drift fraction = power below 0.1 Hz / positive-bin power up to 2.5 Hz.')
    print('Jump flags use original frame intervals; exploratory thresholds, no ECG.')
    print('RX Start(s) End(s) Peak(Hz) Ratio   Drift%  Jumps  Flag')
    for rx,ax in zip(channels,axes):
        phase=np.unwrap(np.angle(z[:,rx-1]))
        # Use original samples for velocity so interpolation does not hide jumps.
        velocity=np.diff(phase)/np.diff(t)
        vtime=(t[1:]+t[:-1])/2
        median=np.median(velocity)
        scale=1.4826*np.median(np.abs(velocity-median))
        cutoff=max(a.jump_mad*scale,a.jump_floor_rad/dt)
        jump=np.abs(velocity-median)>cutoff
        interp=np.interp(u,t,phase)
        ax[0].plot(t+offset,detrend(phase),lw=.8,label='Detrended phase')
        for event in vtime[jump]: ax[0].axvline(event+offset,color='tab:red',alpha=.35,lw=.7)
        rr=[]
        for j in starts:
            w=interp[j:j+n]; score,peak,_=periodicity(w,fs)
            f=np.fft.rfftfreq(n,dt); power=np.abs(np.fft.rfft(detrend(w)))**2
            total=power[(f>0)&(f<=2.5)].sum()
            drift=power[(f>0)&(f<.1)].sum()/total if total>0 else np.nan
            start,end=u[j],u[j+n-1]
            vmask=(vtime>=start)&(vtime<=end)
            nj=int(np.count_nonzero(jump&vmask))
            flags=[]
            if not (score>=a.threshold): flags.append('LOW_PERIODICITY')
            if not np.isfinite(drift): flags.append('INVALID_POWER')
            elif drift>a.drift_fraction: flags.append('DRIFT')
            if nj: flags.append('PHASE_JUMP')
            row=dict(rx=rx,bin=a.bin,range_m=float(ranges[a.bin]),start_s=float(start+offset),end_s=float(end+offset),center_s=float((start+end)/2+offset),peak_hz=peak,periodicity_ratio=score,drift_fraction=float(drift),phase_jump_count=nj,velocity_threshold_rad_s=float(cutoff),flag=';'.join(flags) or 'NO_FLAG')
            rr.append(row); rows.append(row)
            print(f'{rx:2d} {row["start_s"]:8.2f} {row["end_s"]:6.2f} {peak:8.3f} {score:7.2f} {100*drift:7.1f} {nj:6d}  {row["flag"]}')
        ax[0].set(title=f'RX{rx}: phase (red lines = velocity outliers)',xlabel='Original recording time (s)',ylabel='Phase (rad)')
        ax[1].plot([r['center_s'] for r in rr],[100*r['drift_fraction'] for r in rr],'o-')
        ax[1].axhline(100*a.drift_fraction,ls='--',color='gray')
        ax[1].set(title=f'RX{rx}: slow-drift energy',xlabel='Window center (s)',ylabel='Drift energy (%)',ylim=(0,105))
    print('\n===== EXPLORATORY SUMMARY =====')
    for rx in channels:
        rr=[r for r in rows if r['rx']==rx]
        print(f'RX{rx}: {sum("DRIFT" in r["flag"] for r in rr)}/{len(rr)} drift flags; {sum("PHASE_JUMP" in r["flag"] for r in rr)}/{len(rr)} jump flags; {sum(r["flag"]=="NO_FLAG" for r in rr)}/{len(rr)} without flags')
    stem=f'{a.file.stem}_bin{a.bin}_motion_artifacts'+(f'_rx{a.rx}' if a.rx else '')
    with open(stem+'.csv','w',newline='',encoding='utf-8') as fh:
        writer=csv.DictWriter(fh,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    fig.suptitle('Exploratory motion-artifact indicators (not validated motion labels)');fig.tight_layout();fig.savefig(stem+'.png',dpi=150);plt.close(fig)
    print(f'Saved {stem}.csv and {stem}.png')
    print('Flags do not prove motion, and NO_FLAG does not establish valid vital signs. No windows are deleted.')

if __name__=='__main__': main()
