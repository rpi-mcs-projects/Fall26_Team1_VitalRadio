"""Generalized offline FMCW single-target pipeline; no ECG inputs."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from generalized.radar_data_loader import load
from generalized.range_processing import select_target
from generalized.vital_sign_estimation import prepare, analyze, ranked_candidate


def save_csv(path, rows):
    if not rows: return
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def run(file, out, empty=None, range_min=None, range_max=None):
    file=Path(file); out=Path(out); out.mkdir(parents=True,exist_ok=True)
    rec=load(file); bg=load(empty) if empty else None
    target,score=select_target(rec,bg,range_min,range_max)
    summary=dict(input=str(file),format=rec.kind,receiver_count=rec.power.shape[1],config=rec.config,background=str(empty) if empty else None,target=target,timing=None)
    results={}; rows={}
    if rec.z is None or target['status']!='REFLECTION_CANDIDATE':
        reason='No complex slow-time radar samples or timestamps in static magnitude export.' if rec.z is None else 'No positive background contrast.'
        for name in ('breathing','heart'):
            results[name]=dict(status='UNAVAILABLE',reason=reason,estimate_bpm=None,windows=0,accepted_windows=0,acceptance_fraction=None)
    else:
        data=prepare(rec.z[:,target['bin'],:],rec.time); summary['timing']=data['timing']
        for name,band,window,step,tol in [('breathing',(6,30),30,5,3),('heart',(40,200),10,5,6)]:
            results[name],rows[name]=analyze(data,band,window,step,tol)
            save_csv(out/(name+'_windows.csv'),rows[name])
            candidate, ranking=ranked_candidate(data,band,window,step,tol)
            results[name]['exploratory_candidate']=candidate
            results[name]['exploratory_status']='LOW_CONFIDENCE_UNVALIDATED' if candidate else 'UNAVAILABLE'
            save_csv(out/(name+'_receiver_ranking.csv'),ranking)
    summary.update(results); summary['limitations']=['Single reflection candidate; not verified human or chest location.','Exploratory thresholds; periodic interference can pass.','No ECG used; estimates are unvalidated candidates.']
    (out/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False),encoding='utf-8')
    fig,ax=plt.subplots(figsize=(9,4.5)); r=rec.ranges; mask=(r>=target['search_min_m'])&(r<=target['search_max_m']); ax.plot(r[mask],score[mask]); ax.axvline(target['range_m'],ls='--',label=f"Candidate {target['range_m']:.3f} m"); ax.set(xlabel='Range (m)',ylabel=target['method'].replace('_',' '),title='Range selection diagnostic'); ax.legend(); ax.grid(alpha=.25); fig.tight_layout(); fig.savefig(out/'range_selection.png',dpi=140);plt.close(fig)
    for name,rr in rows.items():
        if not rr: continue
        fig,ax=plt.subplots(figsize=(9,4.5)); x=[(r['start_s']+r['end_s'])/2 for r in rr]
        for i in range(rec.power.shape[1]): ax.plot(x,[r[f'rx{i+1}_bpm'] if r[f'rx{i+1}_bpm'] is not None else np.nan for r in rr],'.-',alpha=.55,label=f'RX{i+1}')
        ax.plot(x,[r['strict_bpm'] if r['strict_bpm'] is not None else np.nan for r in rr],'kD',label='Retained candidate'); ax.set(xlabel='Recording-relative time (s)',ylabel='Breaths/min' if name=='breathing' else 'Beats/min',title=name.capitalize()+' candidates (unvalidated)');ax.grid(alpha=.25);ax.legend(ncol=3);fig.tight_layout();fig.savefig(out/(name+'_windows.png'),dpi=140);plt.close(fig)
    print(f"Input: {rec.kind} | RX: {rec.power.shape[1]} | range candidate: {target['range_m']:.3f} m ({target['method']})")
    for name,v in results.items():
        rate=v['estimate_bpm']; print(f"{name}: {rate:.2f} per min" if rate is not None else f"{name}: UNAVAILABLE",f"| retained {v['accepted_windows']}/{v['windows']}",v.get('reason','unvalidated candidate'))
        candidate=v.get('exploratory_candidate')
        if candidate:
            print(f"  Exploratory {name}: {candidate['bpm']:.2f} per min | RX{candidate['rx']} | matched {candidate['matched_windows']}/{candidate['total_windows']} windows | score {candidate['score']:.3f} (not validated)")
    print('Saved:',out.resolve());return summary


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('file',type=Path);p.add_argument('--empty',type=Path);p.add_argument('--out',type=Path);p.add_argument('--range-min',type=float);p.add_argument('--range-max',type=float);a=p.parse_args()
    try: run(a.file,a.out or Path('results/generalized')/a.file.stem,a.empty,a.range_min,a.range_max)
    except (ValueError,OSError,KeyError) as e:p.exit(2,f'Input/processing error: {e}\n')

if __name__=='__main__': main()
