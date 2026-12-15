"""Exploratory motion-aware cross-RX consensus. No ECG input.
Uses the existing paper-inspired estimator and native-sample phase-velocity flags.
A retained candidate is not validated HR; no estimate is returned if no group passes.
"""
import argparse
import csv
from itertools import combinations
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from estimate_heart_h5 import load_h5, range_fft
from signal_preprocessing import keep_longest_segment
from vitalradio_heart_refinement_h5 import estimate_window


def groups(values, tolerance, min_rx):
    """Return all agreeing groups, largest first; never rank by frequency."""
    out = []
    for size in range(len(values), min_rx-1, -1):
        for ids in combinations(sorted(values), size):
            v = np.array([values[i] for i in ids])
            if np.ptp(v) <= tolerance:
                out.append((ids, float(np.median(v)), float(np.ptp(v))))
    return out


def choose(values, tolerance, min_rx):
    candidates = groups(values, tolerance, min_rx)
    if not candidates:
        return None, 'NO_AGREEMENT'
    # With 3 of 4 required, equally supported groups overlap, but may differ.
    # Flag materially distinct tied groups rather than silently choosing one.
    tied = [g for g in candidates if len(g[0]) == len(candidates[0][0])]
    if np.ptp([g[1] for g in tied]) > tolerance:
        return None, 'AMBIGUOUS'
    return min(tied, key=lambda g: (g[2], g[0])), 'CANDIDATE'


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('file', type=Path)
    p.add_argument('--bin', type=int, default=13)
    p.add_argument('--window-seconds', type=float, default=10)
    p.add_argument('--step-seconds', type=float, default=5)
    p.add_argument('--agreement-bpm', type=float, default=6)
    p.add_argument('--min-rx', type=int, choices=[3,4], default=3)
    p.add_argument('--jump-mad', type=float, default=6)
    p.add_argument('--jump-floor-rad', type=float, default=.3)
    a = p.parse_args()
    params = [a.window_seconds,a.step_seconds,a.agreement_bpm,a.jump_mad,a.jump_floor_rad]
    if not np.all(np.isfinite(params)) or min(params) <= 0:
        p.error('Settings must be positive and finite.')
    raw, time, *cfg = load_h5(a.file)
    ranges, z = range_fft(raw, *cfg)
    if not 0 <= a.bin < len(ranges): p.error('Invalid bin.')
    original_start = time[0]
    z, time = keep_longest_segment(z[:,a.bin,:],time)
    t = time-time[0]; offset = time[0]-original_start
    dt = np.median(np.diff(t)); fs = 1/dt
    if fs <= 2*200/60: p.error('Sampling frequency too low.')
    u = np.arange(0,t[-1],dt)
    n = int(round(a.window_seconds*fs)); step = int(round(a.step_seconds*fs))
    if n < 8 or step < 1 or len(u) < n: p.error('Insufficient continuous data.')
    starts = range(0,len(u)-n+1,step)
    phase = np.unwrap(np.angle(z),axis=0)
    velocity = np.diff(phase,axis=0)/np.diff(t)[:,None]
    med = np.median(velocity,axis=0)
    mad = 1.4826*np.median(np.abs(velocity-med),axis=0)
    cutoff = np.maximum(a.jump_mad*mad,a.jump_floor_rad/dt)
    jump = np.abs(velocity-med)>cutoff
    vtime = (t[1:]+t[:-1])/2
    interp = np.column_stack([np.interp(u,t,phase[:,i]) for i in range(4)])
    rows = []
    print(f'Bin {a.bin} | {ranges[a.bin]:.6f} m | fs {fs:.6f} Hz | {len(starts)} windows')
    print(f'Agreement: >= {a.min_rx} RX, total spread <= {a.agreement_bpm:g} BPM; strict gate: zero phase jumps in agreeing RX.')
    print('Start(s) End(s)   RX1     RX2     RX3     RX4     Jumps RX1-4   Consensus   Strict candidate')
    for j in starts:
        start,end = u[j],u[j+n-1]
        # Native interval midpoint must lie in the current analysis window.
        nj = jump[(vtime>=start)&(vtime<=end)].sum(axis=0)
        est = [estimate_window(interp[j:j+n,i],fs) for i in range(4)]
        bpm = [e['refined_bpm'] for e in est]
        values = {i+1: v for i,v in enumerate(bpm) if est[i]['status']=='CANDIDATE' and np.isfinite(v)}
        g,status = choose(values,a.agreement_bpm,a.min_rx)
        clean = {i:v for i,v in values.items() if nj[i-1]==0}
        h,hstatus = choose(clean,a.agreement_bpm,a.min_rx)
        if g and not h and hstatus=='NO_AGREEMENT': hstatus='PHASE_JUMP_GATE'
        row = dict(start_s=float(start+offset),end_s=float(end+offset),center_s=float((start+end)/2+offset),bin=a.bin,range_m=float(ranges[a.bin]))
        for i in range(4):
            row.update({f'rx{i+1}_bpm':bpm[i],f'rx{i+1}_jumps':int(nj[i]),f'rx{i+1}_phase_r2':est[i]['phase_r2']})
        for name,group,st in [('consensus',g,status),('strict',h,hstatus)]:
            row.update({name+'_bpm':group[1] if group else np.nan,name+'_rx':';'.join(map(str,group[0])) if group else '',name+'_spread_bpm':group[2] if group else np.nan,name+'_status':st})
        rows.append(row)
        agreement_text = f'{g[1]:.2f} ({len(g[0])}/4)' if g else status
        strict_text = f'{h[1]:.2f} ({len(h[0])}/4)' if h else hstatus
        print(f'{row["start_s"]:8.2f} {row["end_s"]:6.2f} '
              + ' '.join(f'{v:7.2f}' for v in bpm)
              + '   ' + '/'.join(str(v) for v in nj)
              + '   ' + agreement_text + '   ' + strict_text)

    print('\n===== CONSENSUS SUMMARY =====')
    for name in ['consensus','strict']:
        v=np.array([r[name+'_bpm'] for r in rows]); v=v[np.isfinite(v)]
        print(f'{name}: {len(v)}/{len(rows)} windows'+(f'; candidate median {np.median(v):.2f} BPM' if len(v) else '; no candidate'))
    stem=f'{a.file.stem}_bin{a.bin}_motion_consensus'
    with open(stem+'.csv','w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    fig,ax=plt.subplots(2,1,figsize=(10,7),sharex=True)
    x=[r['center_s'] for r in rows]
    for i in range(1,5):
        ax[0].plot(x,[r[f'rx{i}_bpm'] for r in rows],'o-',alpha=.55,label=f'RX{i}')
        ax[1].plot(x,[r[f'rx{i}_jumps'] for r in rows],'o-',label=f'RX{i}')
    ax[0].plot(x,[r['consensus_bpm'] for r in rows],'kx',ms=10,label='Agreement only')
    ax[0].plot(x,[r['strict_bpm'] for r in rows],'gD',ms=7,label='Passes strict gate')
    ax[0].set(ylabel='Candidate BPM',title='Cross-receiver agreement (not validated HR)'); ax[0].legend(ncol=3)
    ax[1].set(xlabel='Original recording time (s)',ylabel='Phase-velocity outliers',title='Native-sample phase-jump flags');ax[1].legend(ncol=4)
    for axis in ax: axis.grid(alpha=.2)
    fig.tight_layout();fig.savefig(stem+'.png',dpi=150);plt.close(fig)
    print(f'Saved {stem}.csv and {stem}.png')
    print('Exploratory thresholds; agreement can reflect common interference. No ECG used. No validated HR claim.')

if __name__=='__main__': main()
