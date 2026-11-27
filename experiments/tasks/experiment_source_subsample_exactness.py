import os
import json, time
from pathlib import Path
import numpy as np
import pandas as pd
from experiments.tasks.experiment_real_data import prepare_adult, prepare_tsetse, prepare_continuous, prepare_microcredit
from model.osif_core import ScalarMModel, fit_model, exhaustive, osif, jaccard

OUT=Path(os.environ.get('OSIF_ROOT', str(Path(__file__).resolve().parents[2] / 'outputs'))) / 'results' / 'source_subsample_exactness'
OUT.mkdir(parents=True,exist_ok=True)
seed0=20260740
rng=np.random.default_rng(seed0)
contexts=[]
mods,_,_=prepare_adult(); contexts.append(('Adult / sex contrast','Logistic',mods['Logistic']))
mods,_,_=prepare_tsetse(); contexts.append(('Tsetse / TSI','Logistic',mods['Logistic']))
for ds,mods,_,_ in prepare_continuous():
    if ds.startswith('Wine'):
        for m in ['Huber','Pseudo-Huber','Median']: contexts.append((ds,m,mods[m]))
    elif ds.startswith('California'):
        contexts.append((ds,'Huber',mods['Huber']))
    elif ds.startswith('Communities'):
        contexts.append((ds,'Pseudo-Huber',mods['Pseudo-Huber']))
for ds,mods,_,_ in prepare_microcredit():
    if ds.endswith('ETH'): contexts.append((ds,'Huber',mods['Huber']))
    if ds.endswith('MEX'): contexts.append((ds,'Pseudo-Huber',mods['Pseudo-Huber']))
    if ds.endswith('PHI'): contexts.append((ds,'Median',mods['Median']))

rows=[]; failures=[]; t0=time.perf_counter(); m=18; k=3; reps=10
for ci,(ds,mname,full) in enumerate(contexts):
    for rep in range(reps):
        ok=False
        for attempt in range(50):
            idx=np.sort(rng.choice(full.n,size=m,replace=False))
            reg=full.reg/full.n*m
            sub=ScalarMModel(full.x[idx],full.y[idx],full.offset[idx],full.kind,reg=reg,delta=full.delta,tau=full.tau,smooth=full.smooth)
            try:
                theta0=fit_model(sub)
                ex=exhaustive(sub,k,center=theta0)
                ok=True; break
            except Exception as e:
                err=repr(e)
        if not ok:
            failures.append({'dataset':ds,'model':mname,'rep':rep,'error':err}); continue
        for direction in ('max','min'):
            r=osif(sub,k,direction,center=theta0)
            target=ex[f'{direction}_theta']; target_set=ex[f'{direction}_set']
            theta_refit=fit_model(sub,r.deleted,center=theta0)
            rows.append({'dataset':ds,'model':mname,'kind':full.kind,'rep':rep,'direction':direction,'n':m,'k':k,
                         'theta_star':target,'theta_osif':theta_refit,'abs_error':abs(theta_refit-target),
                         'value_exact':abs(theta_refit-target)<=2e-8*(1+abs(target)),
                         'set_equal_first_optimum':set(r.deleted)==set(target_set),'jaccard_first_optimum':jaccard(r.deleted,target_set),
                         'stationarity_residual':r.residual})
    print('finished',ds,mname,flush=True)
df=pd.DataFrame(rows); df.to_csv(OUT/'source_subsample_exactness_raw.csv',index=False)
summary=(df.groupby(['dataset','model','kind','direction']).agg(cases=('rep','size'),value_exact_rate=('value_exact','mean'),first_set_match_rate=('set_equal_first_optimum','mean'),mean_jaccard=('jaccard_first_optimum','mean'),max_abs_error=('abs_error','max')).reset_index())
summary.to_csv(OUT/'source_subsample_exactness_summary.csv',index=False)
meta={'contexts':len(contexts),'reps_per_context':reps,'directional_cases':len(df),'failures':len(failures),'n':m,'k':k,'seed':seed0,'elapsed_seconds':time.perf_counter()-t0}
(OUT/'source_subsample_exactness_meta.json').write_text(json.dumps(meta,indent=2))
if failures: pd.DataFrame(failures).to_csv(OUT/'source_subsample_exactness_failures.csv',index=False)
print(json.dumps(meta,indent=2)); print(summary.to_string(index=False))
