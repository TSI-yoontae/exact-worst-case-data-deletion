import os
import json, time, traceback
from pathlib import Path
import numpy as np
import pandas as pd

from data_provider.data_utils import source_residual_datasets, standardize_xy, CACHE_DIR
from model.osif_core import ScalarMModel, fit_model, osif, exhaustive, dinkelbach_ols, jaccard

ROOT=Path(os.environ.get('OSIF_ROOT', Path(__file__).resolve().parents[2] / 'outputs'))
RES=ROOT/'results'; LOG=ROOT/'logs'; CACHE=ROOT/'cache'
for p in [RES,LOG,CACHE]: p.mkdir(parents=True,exist_ok=True)
RNG=np.random.default_rng(20260730)

all_ds=source_residual_datasets()

cache_meta={}
for key,d in all_ds.items():
    xs,ys,sx,sy=standardize_xy(d.x,d.y)
    np.savez_compressed(CACHE/f'resid_{key}.npz',x=xs,y=ys,row_ids=d.row_ids)
    cache_meta[key]={'name':d.name,'n':len(xs),'sx':sx,'sy':sy,'target':d.target,'outcome':d.outcome}
(CACHE/'residual_meta.json').write_text(json.dumps(cache_meta,indent=2))

full_rows=[]
for key,d in all_ds.items():
    x,y,_,_=standardize_xy(d.x,d.y)
    n=len(x)
    model=ScalarMModel(x,y,np.zeros(n),'ols',reg=0.0)
    theta0=fit_model(model)
    ks=sorted(set(k for k in [1,3,5,10,int(round(.01*n)),int(round(.05*n)),int(round(.20*n))] if 0<k<n))
    for k in ks:
        for direction in ('max','min'):
            row={'dataset':key,'dataset_name':d.name,'n':n,'k':k,'alpha':k/n,'direction':direction,'theta0':theta0}
            try:
                t=time.perf_counter(); o=osif(model,k,direction); row['osif_seconds']=time.perf_counter()-t
                t=time.perf_counter(); q=dinkelbach_ols(x,y,k,direction); row['dinkelbach_seconds']=time.perf_counter()-t
                row.update({
                    'theta_osif':o.theta,'theta_dinkelbach':q['theta'],
                    'theta_abs_error':abs(o.theta-q['theta']),
                    'set_jaccard':jaccard(o.deleted,q['deleted']),
                    'set_exact':int(np.array_equal(o.deleted,q['deleted'])),
                    'dinkelbach_iterations':q['iterations'],
                    'osif_residual':o.residual,'curvature':o.curvature,'margin':o.margin,
                })
            except Exception as e:
                row['error']=repr(e); row['traceback']=traceback.format_exc()
            full_rows.append(row)
            print('FULL',key,n,k,direction,row.get('theta_abs_error'),row.get('set_jaccard'),flush=True)

pd.DataFrame(full_rows).to_csv(RES/'ols_full_equivalence.csv',index=False)


enum_rows=[]
for key,d in all_ds.items():
    xall,yall,_,_=standardize_xy(d.x,d.y)
    nall=len(xall)
    nsub=min(16,nall)
    reps=8 if nall>=16 else 1
    for rep in range(reps):
        idx=RNG.choice(nall,nsub,replace=False)
        x=xall[idx];y=yall[idx]

        if np.dot(x,x)<1e-10: continue
        model=ScalarMModel(x,y,np.zeros(nsub),'ols')
        theta0=fit_model(model)
        k=min(4,nsub-2)
        t=time.perf_counter(); ex=exhaustive(model,k,center=theta0); enum_sec=time.perf_counter()-t
        for direction in ('max','min'):
            t=time.perf_counter(); o=osif(model,k,direction,center=theta0); os_sec=time.perf_counter()-t
            q=dinkelbach_ols(x,y,k,direction)
            exact_theta=ex[f'{direction}_theta']; exact_set=ex[f'{direction}_set']
            enum_rows.append({
                'dataset':key,'dataset_name':d.name,'rep':rep,'n':nsub,'k':k,'direction':direction,
                'theta0':theta0,'theta_exact':exact_theta,'theta_osif':o.theta,'theta_dinkelbach':q['theta'],
                'osif_error':abs(o.theta-exact_theta),'dinkelbach_error':abs(q['theta']-exact_theta),
                'osif_set_jaccard':jaccard(o.deleted,exact_set),
                'dinkelbach_set_jaccard':jaccard(q['deleted'],exact_set),
                'osif_set_exact':int(np.array_equal(o.deleted,np.sort(exact_set))),
                'dinkelbach_set_exact':int(np.array_equal(q['deleted'],np.sort(exact_set))),
                'enum_seconds':enum_sec,'osif_seconds':os_sec,'dinkelbach_iterations':q['iterations'],
            })
        print('ENUM',key,rep,flush=True)

edf=pd.DataFrame(enum_rows)
edf.to_csv(RES/'ols_exhaustive_equivalence.csv',index=False)
summary={
    'full_cases':len(full_rows),
    'full_max_abs_error':float(pd.to_numeric(pd.DataFrame(full_rows).get('theta_abs_error'),errors='coerce').max()),
    'full_min_jaccard':float(pd.to_numeric(pd.DataFrame(full_rows).get('set_jaccard'),errors='coerce').min()),
    'enum_cases':len(edf),
    'enum_max_osif_error':float(edf.osif_error.max()),
    'enum_max_dinkelbach_error':float(edf.dinkelbach_error.max()),
    'enum_min_osif_jaccard':float(edf.osif_set_jaccard.min()),
    'enum_min_dinkelbach_jaccard':float(edf.dinkelbach_set_jaccard.min()),
}
(RES/'01_exact_summary.json').write_text(json.dumps(summary,indent=2))
print(json.dumps(summary,indent=2))
