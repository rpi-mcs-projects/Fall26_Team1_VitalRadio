"""Respiration-first single-target FMCW diagnostic. No ECG or trial-specific settings.
Copy into hardware_implementation/ beside vital_sign_pipeline.py (generalized adapter required).
"""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from scipy.signal import detrend, find_peaks
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from generalized.radar_data_loader import load
from generalized.range_processing import select_target
from generalized.vital_sign_estimation import prepare

BAND = (0.1, 0.5)  # Hz; adult resting respiration search, not a physiological guarantee
MIN_CYCLES = 3


def spectrum(x, fs, nfft):
    x = detrend(x, axis=0)
    p = np.abs(np.fft.rfft(x * np.hanning(len(x))[:, None], n=nfft, axis=0))**2
    f = np.fft.rfftfreq(nfft, 1/fs)
    return f, p


def analyze_bin(rec, k, bg=None):
    d = prepare(rec.z[:, k, :], rec.time)
    fs, t, x = d['fs'], d['time'], d['phase']
    n, nrx = x.shape
    if n/fs < MIN_CYCLES/BAND[0] or fs <= 2*BAND[1]:
        return None
    # Limit abrupt velocity excursions before integration. This is a heuristic,
    # not exact motion cancellation; retain the unmodified phase for inspection.
    dx = np.diff(x, axis=0)
    med = np.median(dx, axis=0)
    mad = 1.4826*np.median(np.abs(dx-med), axis=0)
    limit = np.maximum(6*mad, .3)
    corrected = np.vstack([np.zeros((1,nrx)), np.cumsum(np.clip(dx, med-limit, med+limit), axis=0)])
    jump = d['jumps'].mean(axis=0)
    nfft = 4*2**int(np.ceil(np.log2(n)))
    f,p = spectrum(corrected,fs,nfft)
    ib = np.flatnonzero((f>=BAND[0])&(f<=BAND[1]))
    broad = (f>=1/(n/fs)) & (f<=min(2.5, fs/2))
    if len(ib)<3: return None
    total = p[broad].sum(axis=0)
    norm = np.divide(p,total[None,:],out=np.zeros_like(p),where=total[None,:]>0)
    # Peak prominence relative to all slow-motion energy, not just the pre-filtered band.
    # Suppress DC/drift leakage by requiring a local maximum in the search band.
    rx_rates = np.full(nrx,np.nan); strengths=np.zeros(nrx); stable=np.zeros(nrx)
    rx_split = np.full((2,nrx),np.nan)
    halfs = np.array_split(corrected,2,axis=0)
    tol=max(2.0,60/(n/fs))  # BPM; full-record resolution, floor of 2 BPM
    half_tol=max(tol,60/(len(halfs[0])/fs))
    for i in range(nrx):
        peaks=np.intersect1d(find_peaks(p[:,i])[0],ib)
        if not len(peaks) or total[i]<=0: continue
        j=peaks[np.argmax(p[peaks,i])]
        rx_rates[i]=f[j]*60
        strengths[i]=norm[ib[np.abs(f[ib]-f[j])<=fs/n],i].sum()
        for h,seg in enumerate(halfs):
            fh,ph=spectrum(seg[:,i:i+1],fs,nfft)
            peaks_h=np.intersect1d(find_peaks(ph[:,0])[0],ib)
            if len(peaks_h) and ph[peaks_h,0].max()>0:
                rx_split[h,i]=fh[peaks_h[np.argmax(ph[peaks_h,0])]]*60
        stable[i]=np.mean(np.isfinite(rx_split[:,i]) & (np.abs(rx_split[:,i]-rx_rates[i])<=half_tol))
    # Fuse receiver evidence; receiver weights do not depend on the chosen frequency.
    weights=strengths*(1-jump)*stable
    if weights.sum()<=0: return None
    fused=norm@weights/weights.sum()
    peaks=np.intersect1d(find_peaks(fused)[0],ib)
    if not len(peaks): return None
    j=peaks[np.argmax(fused[peaks])]; rate=float(f[j]*60)
    agree=np.isfinite(rx_rates)&(np.abs(rx_rates-rate)<=tol)&(stable==1)
    # Nonzero peak evidence is not sufficient; report all metrics alongside candidate.
    score=float(np.sum(weights[agree])/nrx)
    contrast=None
    if bg is not None:
        contrast=float(10*np.log10((rec.power[k].mean()+1e-30)/(bg.power[k].mean()+1e-30)))
    return dict(bin=int(k), range_m=float(rec.ranges[k]), breathing_candidate_bpm=rate,
                score=score, agreeing_stable_rx=int(agree.sum()), receiver_count=nrx,
                contrast_db=contrast, jump_fraction=float(jump.mean()),
                peak_energy_fraction=float(fused[ib[np.abs(f[ib]-f[j])<=fs/n]].sum()),
                resolution_bpm=float(60*fs/n), rx_agreement_bpm=float(tol), half_agreement_bpm=float(half_tol),
                rx_rates=rx_rates, rx_split=rx_split, strengths=strengths, stable=stable, jumps=jump,
                time=t, raw=x, corrected=corrected, f=f, normalized=norm, fused=fused)


def public_row(d):
    return {k:v for k,v in d.items() if k not in {'rx_rates','rx_split','strengths','stable','jumps','time','raw','corrected','f','normalized','fused'}}


def run(path, out, empty=None, range_min=None, range_max=None):
    out=Path(out); out.mkdir(parents=True,exist_ok=True)
    rec=load(path); bg=load(empty) if empty else None
    base,contrast=select_target(rec,bg,range_min,range_max)
    summary={'input':str(path),'format':rec.kind,'initial_reflection':base,'breathing_candidate_bpm':None,'status':'UNAVAILABLE'}
    results=[]
    if rec.z is None:
        summary['reason']='Static range export lacks phase time series.'
    else:
        r=rec.ranges; roi=(r>=base['search_min_m'])&(r<=base['search_max_m'])
        # Anchor respiration to the strongest reflection/contrast candidate. Search
        # its physical resolution cell, not distant multipath or zero-padded bins
        # treated as independent targets. This is a single-target assumption.
        resolution=float(rec.config.get('sampled_range_resolution_m', np.median(np.diff(r))))
        candidates=np.flatnonzero(roi & (np.abs(r-base['range_m'])<=resolution/2+1e-10))
        summary['search_radius_m']=resolution/2
        for k in candidates:
            if bg is not None and contrast[k]<=0: continue
            result=analyze_bin(rec,int(k),bg)
            if result is not None: results.append(result)
        results.sort(key=lambda a:a['score'],reverse=True)
        if not results:
            summary['reason']='No usable respiration spectrum at tested reflection candidates (minimum 30 seconds continuous data).'
        else:
            best=results[0]; summary.update(public_row(best)); summary['status']='EXPLORATORY_CANDIDATE' if best['agreeing_stable_rx']>=2 else 'WEAK_CANDIDATE'
            summary['reason']='Periodic-motion evidence near the automatically selected reflection; independent breathing reference required. Scores are not calibrated confidence.'
            if bg is not None:
                control=analyze_bin(bg,best['bin']); summary['background_same_bin']=public_row(control) if control else None
                if control and control['score']>=best['score']:
                    summary['status']='WEAK_CANDIDATE'; summary['reason']+=' Empty-room periodicity score is at least as large.'
            with (out/'respiration_receivers.csv').open('w',newline='') as fp:
                w=csv.writer(fp); w.writerow(['rx','full_bpm','first_half_bpm','second_half_bpm','peak_energy_fraction','stable_fraction','jump_fraction'])
                for i,v in enumerate(best['rx_rates']): w.writerow([i+1,v,best['rx_split'][0,i],best['rx_split'][1,i],best['strengths'][i],best['stable'][i],best['jumps'][i]])
            fig,ax=plt.subplots(3,1,figsize=(10,9)); ax[0].plot(r[roi],contrast[roi]); ax[0].axvline(best['range_m'],ls='--'); ax[0].set(xlabel='Range (m)',ylabel=base['method'],title='Reflection search; dashed = respiratory hypothesis')
            for i in range(best['receiver_count']): ax[1].plot(best['time'],detrend(best['corrected'][:,i]),label=f'RX{i+1}',alpha=.8)
            ax[1].set(xlabel='Time (s)',ylabel='Phase (rad)',title='Artifact-limited, detrended phase');ax[1].legend()
            mask=best['f']<=1
            for i in range(best['receiver_count']):ax[2].plot(best['f'][mask]*60,best['normalized'][mask,i],alpha=.45,label=f'RX{i+1}')
            ax[2].plot(best['f'][mask]*60,best['fused'][mask],'k',label='Fused spectrum');ax[2].axvline(best['breathing_candidate_bpm'],ls='--');ax[2].axvspan(6,30,alpha=.08);ax[2].set(xlabel='Cycles/min',ylabel='Normalized power',title='Respiration candidates (unvalidated)');ax[2].legend(ncol=3)
            for a in ax:a.grid(alpha=.2)
            fig.tight_layout();fig.savefig(out/'respiration_diagnostic.png',dpi=140);plt.close(fig)
    if results:
        rows=[public_row(d) for d in results]
        with (out/'respiration_range_candidates.csv').open('w',newline='') as fp:
            w=csv.DictWriter(fp,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    (out/'respiration_summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False))
    print('Input:',rec.kind,'| initial reflection:',f"{base['range_m']:.3f} m")
    if summary['breathing_candidate_bpm'] is not None:
        print(f"Respiration hypothesis: {summary['range_m']:.3f} m | {summary['breathing_candidate_bpm']:.2f} breaths/min | stable agreeing RX {summary['agreeing_stable_rx']}/{summary['receiver_count']} | score {summary['score']:.3f}")
    print(summary['status'],summary['reason']);print('Saved:',out)
    return summary

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('file');p.add_argument('--empty');p.add_argument('--out',required=True);p.add_argument('--range-min',type=float);p.add_argument('--range-max',type=float);a=p.parse_args()
    run(a.file,a.out,a.empty,a.range_min,a.range_max)
