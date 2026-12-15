"""Synthetic adapter/estimator smoke test; no patient data needed."""
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import h5py
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'hardware_implementation'))
from vital_sign_pipeline import run

with TemporaryDirectory() as tmp:
    p=Path(tmp); t=np.arange(0,90,.04); r=np.arange(.25,5.01,.25)
    z=np.ones((len(t),len(r),3),complex)*.02
    for i in range(3):
        z[:,9,i]=(1+i*.1)*np.exp(1j*(.4*np.sin(2*np.pi*.25*t+i*.03)+.1*np.sin(2*np.pi*1.25*t+i*.03)))
    np.savez(p/'raw.npz',time_s=t,range_m=r,range_iq=z)
    s=run(p/'raw.npz',p/'raw_result')
    assert s['target']['range_m']==2.5 and s['receiver_count']==3
    assert abs(s['breathing']['estimate_bpm']-15)<2
    assert abs(s['heart']['estimate_bpm']-75)<2
    with h5py.File(p/'export.h5','w') as f:
        f['Export']=np.vstack([r,-80+20*np.exp(-(r-2.5)**2),r,-80+20*np.exp(-(r-2.5)**2)])
    s=run(p/'export.h5',p/'export_result')
    assert s['target']['range_m']==2.5 and s['heart']['estimate_bpm'] is None and s['breathing']['estimate_bpm'] is None
    print('Smoke tests passed.')
