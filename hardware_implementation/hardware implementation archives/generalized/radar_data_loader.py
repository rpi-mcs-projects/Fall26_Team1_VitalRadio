"""Input adapters. Internal complex range data: (frame, range, receiver)."""
from dataclasses import dataclass
from pathlib import Path
import h5py
import numpy as np

C = 299792458.0

@dataclass
class Recording:
    kind: str
    ranges: np.ndarray
    power: np.ndarray
    time: np.ndarray = None
    z: np.ndarray = None
    config: dict = None


def check_ranges(r):
    if r.ndim != 1 or len(r) < 3 or not np.all(np.isfinite(r)) or np.any(np.diff(r)<=0) or r[0]<0:
        raise ValueError('Range axis must be finite, nonnegative and strictly increasing in meters.')


def check_time(t):
    if t.ndim != 1 or len(t)<2 or not np.all(np.isfinite(t)) or np.any(np.diff(t)<=0):
        raise ValueError('Timestamps must be finite, increasing seconds.')


def complex_recording(kind, r, t, z, cfg):
    r=np.asarray(r,dtype=float); t=np.asarray(t,dtype=float)
    check_ranges(r); check_time(t)
    if not np.iscomplexobj(z) or z.ndim!=3 or z.shape[:2]!=(len(t),len(r)) or z.shape[2]<1 or not np.all(np.isfinite(z)):
        raise ValueError('Expected finite complex range samples [frame, range, RX].')
    return Recording(kind,r,np.mean(np.abs(z)**2,axis=0),t,z,cfg)


def load(path):
    path=Path(path)
    if path.suffix.lower()=='.npz':
        with np.load(path,allow_pickle=False) as f:
            required={'time_s','range_m','range_iq'}
            if not required.issubset(f.files): raise ValueError('NPZ adapter needs time_s, range_m, range_iq.')
            return complex_recording('complex_range_npz',f['range_m'],f['time_s'],f['range_iq'],{})
    with h5py.File(path,'r') as f:
        if {'If','Tim','BrdCfg'}.issubset(f.keys()):
            cfg={k:float(f['BrdCfg/'+k][()]) for k in ('N','fs','FreqStrt','FreqStop','TimUp')}
            n=int(cfg['N']); fs=cfg['fs']; bw=cfg['FreqStop']-cfg['FreqStrt']; ramp=cfg['TimUp']
            if n<4 or n!=cfg['N'] or not np.all(np.isfinite(list(cfg.values()))) or min(fs,bw,ramp,cfg['FreqStrt'])<=0: raise ValueError('Invalid TinyRad metadata.')
            raw=f['If'][:]; t=f['Tim'][:].reshape(-1)
            if raw.ndim!=2 or raw.shape[0]!=len(t) or raw.shape[1]%n or np.iscomplexobj(raw): raise ValueError('Unsupported TinyRad raw layout (expected real channel-major flattened frames).')
            nrx=raw.shape[1]//n
            if nrx<1: raise ValueError('No receivers.')
            # TinyRadTool adapter only: first ADC slot is a frame counter.
            x=raw.reshape(len(t),nrx,n).transpose(0,2,1)[:,1:,:].astype(float)
            x-=x.mean(axis=1,keepdims=True)
            w=np.hanning(x.shape[1]); nfft=8*2**int(np.ceil(np.log2(x.shape[1])))
            z=np.fft.rfft(x*w[None,:,None],n=nfft,axis=1)
            r=C*np.fft.rfftfreq(nfft,1/fs)/(2*bw/ramp)
            cfg.update(nrx=nrx,nfft=nfft,adc_slots=n,usable_adc=n-1,tx_config=str(f.attrs.get('stCfg','unknown')),
                       nominal_range_resolution_m=C/(2*bw),sampled_range_resolution_m=C/(2*(bw/ramp)*(n-1)/fs),range_bin_spacing_m=float(r[1]-r[0]))
            return complex_recording('tinyrad_raw',r,t,z,cfg)
        if {'time_s','range_m','range_iq'}.issubset(f.keys()):
            return complex_recording('complex_range_h5',f['range_m'][:],f['time_s'][:],f['range_iq'][:],{})
        if 'Export' in f:
            e=np.asarray(f['Export'][:],dtype=float)
            if e.ndim!=2 or e.shape[0]<2 or e.shape[0]%2 or not np.all(np.isfinite(e)): raise ValueError('Unsupported TinyRad Export layout.')
            r=e[0]; check_ranges(r)
            if not np.allclose(e[0::2],r[None,:],rtol=1e-7,atol=1e-8): raise ValueError('Export traces do not share the same range axis.')
            # Known TinyRad graph adapter: rows alternate range (m), magnitude (dBV).
            power=10**(e[1::2].T/10)
            if not np.all(np.isfinite(power)): raise ValueError('Invalid exported magnitude values.')
            return Recording('tinyrad_export',r,power,config={'nrx':power.shape[1],'units':'dBV assumed for TinyRad range graph'})
        raise ValueError('Unsupported H5 schema: '+', '.join(f.keys())+'. Add a device adapter; H5 alone does not identify a radar format.')
