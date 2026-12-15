"""Select a single reflection candidate without distance or receiver labels."""
import numpy as np


def select_target(rec, background=None, range_min=None, range_max=None):
    r=rec.ranges; p=rec.power.mean(axis=1)
    # Omit the very near DC region by default (not a participant distance).
    lo=0.5 if range_min is None else range_min
    hi=float(r[-1]) if range_max is None else range_max
    if not np.isfinite(lo) or not np.isfinite(hi) or hi<=lo or lo<0: raise ValueError('Invalid range search limits.')
    roi=np.flatnonzero((r>=lo)&(r<=hi)); notes=[]
    if not len(roi): raise ValueError('No range bins in search interval.')
    floor=max(float(np.max(p))*1e-12,np.finfo(float).tiny)
    if background is not None:
        if rec.kind!=background.kind or rec.power.shape!=background.power.shape or not np.allclose(r,background.ranges) or rec.config!=background.config:
            raise ValueError('Background incompatible: require same adapter, range grid, RX layout and configuration. Raw ADC power cannot be compared with graph dBV.')
        q=background.power.mean(axis=1)
        score=10*np.log10((p+floor)/(q+floor)); method='background_power_ratio_db'
    elif rec.z is not None:
        # Dynamic power reduces stationary clutter; moving objects can still dominate.
        dynamic=np.mean(np.abs(rec.z-rec.z.mean(axis=0,keepdims=True))**2,axis=(0,2))
        score=10*np.log10(dynamic+floor); method='dynamic_power_db'
        notes.append('No empty-room reference; strongest dynamic reflection is not necessarily a person.')
    else:
        score=10*np.log10(p+floor); method='export_mean_power_dbv'
        notes.append('Static reflection peak only; cannot identify a person from this export alone.')
    i=int(roi[np.argmax(score[roi])]); status='REFLECTION_CANDIDATE'
    if background is not None and score[i]<=0:
        status='NO_POSITIVE_BACKGROUND_CONTRAST'; notes.append('No positive power contrast over background in search region.')
    if i in (roi[0],roi[-1]): notes.append('Selected peak is on search boundary; inspect range plot.')
    return dict(bin=i,range_m=float(r[i]),score=float(score[i]),method=method,status=status,search_min_m=lo,search_max_m=hi,notes=notes),score
