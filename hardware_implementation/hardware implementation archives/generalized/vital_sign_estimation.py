"""Paper-inspired spectral refinement and exploratory motion/consensus gates."""
import numpy as np
from scipy.signal import detrend, find_peaks


def estimate_window(phase,fs,band):
    n=len(phase); x=detrend(np.asarray(phase,dtype=float)); spec=np.fft.fft(x*np.hanning(n)); f=np.fft.fftfreq(n,1/fs); mag=np.abs(spec)
    bins=np.flatnonzero((f>=band[0]/60)&(f<=band[1]/60)); peaks=find_peaks(mag)[0]
    peaks=np.intersect1d(peaks,bins); peaks=peaks[(peaks>1)&(peaks<n//2-1)]
    if len(bins)<3 or not len(peaks): return None
    k=int(peaks[np.argmax(mag[peaks])]);
    if mag[k]<=np.finfo(float).eps*max(1.,mag.max()): return None
    selected=np.zeros(n,complex); selected[k-1:k+2]=spec[k-1:k+2]; a=np.fft.ifft(selected)
    amp=np.abs(a); med=np.median(amp)
    if med<=0 or amp.min()<=1e-10*med: return None
    phase=np.unwrap(np.angle(a)); t=np.arange(n)/fs; slope,intercept=np.polyfit(t,phase,1)
    bpm=float(slope*60/(2*np.pi)); coarse=float(f[k]*60)
    if not band[0]<=bpm<=band[1] or abs(bpm-coarse)>60*fs/n: return None
    ss=np.sum((phase-phase.mean())**2); r2=float(1-np.sum((phase-(slope*t+intercept))**2)/ss) if ss>0 else None
    return dict(bpm=bpm,coarse_bpm=coarse,phase_r2=r2)


def consensus(values,tol,min_rx):
    # Sorted contiguous groups suffice to find maximum support within a fixed spread.
    v=sorted((rate,rx) for rx,rate in values.items()); groups=[]
    for j in range(len(v)):
        g=[q for q in v[j:] if q[0]-v[j][0]<=tol]
        if len(g)>=min_rx: groups.append(g)
    if not groups: return None
    size=max(map(len,groups)); g=[x for x in groups if len(x)==size]
    centers=[np.median([q[0] for q in x]) for x in g]
    if np.ptp(centers)>tol: return None
    best=min(g,key=lambda x:(x[-1][0]-x[0][0],tuple(q[1] for q in x)))
    return dict(bpm=float(np.median([q[0] for q in best])),rx=[q[1] for q in best],spread_bpm=float(best[-1][0]-best[0][0]))


def prepare(z,time,gap_factor=3):
    t=time-time[0]; dt=np.diff(t); cuts=np.flatnonzero(dt>gap_factor*np.median(dt))+1
    segments=np.split(np.arange(len(t)),cuts); ix=max(segments,key=len)
    if len(ix)<2: raise ValueError('No continuous segment.')
    t=t[ix]; z=z[ix]; dt=float(np.median(np.diff(t))); u=np.arange(t[0],t[-1],dt)
    phase=np.unwrap(np.angle(z),axis=0); vel=np.diff(phase,axis=0)/np.diff(t)[:,None]
    med=np.median(vel,axis=0); mad=1.4826*np.median(abs(vel-med),axis=0)
    jumps=abs(vel-med)>np.maximum(6*mad,.3/dt)
    interp=np.column_stack([np.interp(u,t,phase[:,i]) for i in range(z.shape[1])])
    return dict(time=u,phase=interp,fs=1/dt,jumps=jumps,jump_time=(t[:-1]+t[1:])/2,
                timing=dict(original_frames=len(time),valid_frames=len(ix),gap_count=len(cuts),valid_duration_s=float(t[-1]-t[0]),start_s=float(t[0]),fs_hz=1/dt))


def analyze(data,band,window_s,step_s,tolerance):
    fs=data['fs']; u=data['time']; phase=data['phase']; nrx=phase.shape[1]
    min_rx=max(2,int(np.ceil(.75*nrx)))
    result=dict(band_bpm=list(band),window_seconds=window_s,step_seconds=step_s,agreement_bpm=tolerance,min_rx=min_rx,windows=0,accepted_windows=0,acceptance_fraction=None,estimate_bpm=None,consensus_only_bpm=None,status='UNAVAILABLE')
    if fs<=2*band[1]/60:
        result['reason']='Sampling rate below required Nyquist limit.'; return result,[]
    n=int(round(window_s*fs)); step=max(1,int(round(step_s*fs)))
    if n<8 or len(u)<n:
        result['reason']='Insufficient continuous samples for full analysis window.'; return result,[]
    rows=[]
    for j in range(0,len(u)-n+1,step):
        start,end=u[j],u[j+n-1]; mask=(data['jump_time']>=start)&(data['jump_time']<=end); nj=data['jumps'][mask].sum(axis=0)
        est=[estimate_window(phase[j:j+n,i],fs,band) for i in range(nrx)]
        vals={i+1:e['bpm'] for i,e in enumerate(est) if e is not None}; g=consensus(vals,tolerance,min_rx); h=consensus({i:v for i,v in vals.items() if nj[i-1]==0},tolerance,min_rx)
        row=dict(start_s=float(start),end_s=float(end),consensus_bpm=g['bpm'] if g else None,strict_bpm=h['bpm'] if h else None,strict_rx=';'.join(map(str,h['rx'])) if h else '',status='CANDIDATE' if h else ('PHASE_JUMP_GATE' if g else 'NO_AGREEMENT'))
        for i,e in enumerate(est): row.update({f'rx{i+1}_bpm':e['bpm'] if e else None,f'rx{i+1}_jumps':int(nj[i])})
        rows.append(row)
    accepted=[r['strict_bpm'] for r in rows if r['strict_bpm'] is not None]; loose=[r['consensus_bpm'] for r in rows if r['consensus_bpm'] is not None]
    result.update(windows=len(rows),accepted_windows=len(accepted),acceptance_fraction=len(accepted)/len(rows),estimate_bpm=float(np.median(accepted)) if accepted else None,consensus_only_bpm=float(np.median(loose)) if loose else None,status='UNVALIDATED_CANDIDATE' if accepted else 'UNAVAILABLE')
    if not accepted: result['reason']='No window met the exploratory cross-receiver agreement and zero-phase-jump gates.' if nrx>=2 else 'Single RX cannot satisfy multi-RX consensus; per-RX candidates are diagnostic only.'
    return result,rows


def ranked_candidate(data, band, window_s, step_s, tolerance):
    """Exploratory full-record candidate, independent of the strict consensus gate.

    Rank RX by peak concentration, agreement with its own window estimates,
    and phase-jump fraction. Score is a heuristic, not probability or confidence.
    No ECG, trial labels, or distance is used.
    """
    from scipy.signal import butter, sosfiltfilt
    fs=data['fs']; phase=data['phase']; n=len(phase)
    w=int(round(window_s*fs)); step=max(1,int(round(step_s*fs)))
    low,high=np.asarray(band)/60
    if fs<=2*high or n<w or w<8: return None,[]
    sos=butter(3,[low,high],btype='bandpass',fs=fs,output='sos')
    def peak(x):
        x=detrend(x); N=len(x)
        if np.max(np.abs(x))<=1e-12: return None
        # Zero padding interpolates the spectrum; it does not improve resolution.
        m=4*2**int(np.ceil(np.log2(N)))
        p=np.abs(np.fft.rfft(x*np.hanning(N),n=m))**2
        f=np.fft.rfftfreq(m,1/fs); ix=np.flatnonzero((f>=low)&(f<=high))
        if len(ix)<3: return None
        total=p[ix].sum()
        if not np.isfinite(total) or total<=0: return None
        k=ix[np.argmax(p[ix])]
        frac=float(p[ix[np.abs(f[ix]-f[k])<=fs/N]].sum()/total)
        return float(f[k]*60),frac
    rows=[]
    for i in range(phase.shape[1]):
        x=sosfiltfilt(sos,detrend(phase[:,i]))
        full=peak(x)
        if full is None: continue
        rate, concentration=full
        wins=[peak(x[j:j+w]) for j in range(0,n-w+1,step)]
        vals=[v[0] for v in wins if v is not None]
        matched=sum(abs(v-rate)<=tolerance for v in vals)
        stability=matched/len(wins)
        jump_fraction=float(data['jumps'][:,i].mean())
        score=concentration*stability*(1-jump_fraction)
        rows.append(dict(rx=i+1,bpm=rate,peak_concentration=concentration,matched_windows=matched,total_windows=len(wins),jump_fraction=jump_fraction,score=score,window_bpm=';'.join(f'{v:.2f}' for v in vals)))
    rows.sort(key=lambda r:r['score'],reverse=True)
    return (rows[0] if rows and rows[0]['score']>0 else None),rows
