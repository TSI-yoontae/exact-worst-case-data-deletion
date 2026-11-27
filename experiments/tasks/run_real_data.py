from pathlib import Path
from time import perf_counter
import hashlib
import json
import traceback

import numpy as np
import pandas as pd

from utils.experiment_utils import (
    ROOT, adult_crossfit_offset, k_grid, make_real_estimators,
    prepare_real_residualized_tasks,
)
from model.osif import (
    ScalarMEstimator, fit_scalar, jaccard, local_fractional_baseline,
    osif_extreme, static_score_baseline_fast,
)

RESULTS=ROOT/'results';LOGS=ROOT/'logs'
RESULTS.mkdir(exist_ok=True);LOGS.mkdir(exist_ok=True)
KW=dict(tol_theta=1e-9,tol_score=1e-10,max_iter=180,max_abs=1e7)


def set_hash(x):
    return hashlib.sha1(np.asarray(x,dtype=np.int64).tobytes()).hexdigest()[:16]


def run_residualized_tasks(seed=20260730):
    tasks=prepare_real_residualized_tasks(seed)
    rows=[];sets={};meta=[]
    total=len(tasks)*4
    done=0
    for task_name,task in tasks.items():
        models=make_real_estimators(task)
        n=len(task['x'])
        max_frac=.10 if n>10000 else .20
        points=24 if n>10000 else 34
        ks=k_grid(n,max_fraction=max_frac,points=points,dense_small=8)
        x=np.asarray(task['x']);y=np.asarray(task['y'])
        for est_name,model in models.items():
            full=fit_scalar(model,**KW)
            full_residual=y-model.x*full.theta
            for direction in ('max','min'):
                prev_theta=full.theta;prev_set=None
                for k in ks:
                    r=osif_extreme(model,int(k),direction,theta0=prev_theta,**KW)
                    prev_theta=r.theta
                    key=f'{task_name}__{est_name}__{direction}__k{int(k)}'
                    sets[key]=task['raw_index'][r.deleted].astype(np.int64)
                    dset=r.deleted
                    absx_all=float(np.mean(np.abs(x)))
                    absr_all=float(np.mean(np.abs(full_residual)))
                    row={
                        'task':task_name,'dataset':task['dataset'],'target':task['target'],
                        'outcome':task['outcome'],'estimator':est_name,'direction':direction,
                        'n':n,'k':int(k),'alpha':k/n,'full_theta':full.theta,'extreme_theta':r.theta,
                        'signed_shift':r.theta-full.theta,'directional_shift':(r.theta-full.theta if direction=='max' else full.theta-r.theta),
                        'absolute_shift':abs(r.theta-full.theta),'curvature':r.curvature,
                        'susceptibility':1/r.curvature if r.curvature>0 else np.inf,
                        'margin':r.margin,'iterations':r.iterations,'runtime_s':r.runtime_s,
                        'deleted_abs_x_mean':float(np.mean(np.abs(x[dset]))),
                        'deleted_abs_x_ratio':float(np.mean(np.abs(x[dset]))/absx_all),
                        'deleted_abs_full_residual_mean':float(np.mean(np.abs(full_residual[dset]))),
                        'deleted_abs_residual_ratio':float(np.mean(np.abs(full_residual[dset]))/absr_all),
                        'set_hash':set_hash(dset),'set_tie_flag':bool(r.margin<1e-10),
                        'prev_jaccard':np.nan if prev_set is None else jaccard(prev_set,dset),
                        'nested_from_prev':np.nan if prev_set is None else set(prev_set).issubset(set(dset)),
                        'status':r.status,
                    }
                    rows.append(row);prev_set=dset.copy()
            meta.append({'task':task_name,'dataset':task['dataset'],'n':n,'estimator':est_name,
                         'full_theta':full.theta,'k_count':len(ks),'max_fraction':max_frac,
                         'x_sd_raw':task['x_sd'],'y_sd_raw':task['y_sd'],
                         'residualization':task['residualization']})
            done+=1;print(f'[real] {done}/{total} {task_name} {est_name}',flush=True)
    df=pd.DataFrame(rows)

    lookup={(r.task,r.direction,r.k):sets[f'{r.task}__ols__{r.direction}__k{int(r.k)}']
            for r in df[df.estimator=='ols'].itertuples()}
    overlaps=[]
    for r in df.itertuples():
        this=sets[f'{r.task}__{r.estimator}__{r.direction}__k{int(r.k)}']
        overlaps.append(jaccard(this,lookup[(r.task,r.direction,r.k)]))
    df['jaccard_to_ols']=overlaps
    np.savez_compressed(RESULTS/'real_data_sets.npz',**sets)
    pd.DataFrame(meta).to_csv(RESULTS/'real_data_model_meta.csv',index=False)
    return df


def run_adult(seed=20260730,folds=5):
    x_raw,y,offset,df=adult_crossfit_offset(seed=seed,folds=folds)

    x=(x_raw-x_raw.mean())/x_raw.std(ddof=0)
    n=len(x);model=ScalarMEstimator(x=x,y=y,offset=offset,kind='logistic',ridge=1e-4*n,name='Adult sex contrast')
    full=fit_scalar(model,**KW)
    ks=k_grid(n,max_fraction=.10,points=36,dense_small=8)
    rows=[];sets={}
    for direction in ('max','min'):
        prev=full.theta;prev_set=None
        for k in ks:
            r=osif_extreme(model,int(k),direction,theta0=prev,**KW);prev=r.theta
            static=static_score_baseline_fast(model,int(k),direction,exact_singletons=False,**KW)
            local=local_fractional_baseline(model,int(k),direction,**KW)
            ids=r.deleted;raw_ids=ids
            key=f'adult__{direction}__k{int(k)}';sets[key]=raw_ids.astype(np.int64)
            sub=df.iloc[raw_ids]
            rows.append({
                'task':'adult_sex_logistic','dataset':'Adult Income','n':n,'k':int(k),'alpha':k/n,
                'direction':direction,'full_theta':full.theta,'extreme_theta':r.theta,
                'directional_shift':(r.theta-full.theta if direction=='max' else full.theta-r.theta),
                'curvature':r.curvature,'susceptibility':1/r.curvature,'margin':r.margin,
                'runtime_s':r.runtime_s,'iterations':r.iterations,'set_hash':set_hash(ids),
                'prev_jaccard':np.nan if prev_set is None else jaccard(prev_set,ids),
                'nested_from_prev':np.nan if prev_set is None else set(prev_set).issubset(set(ids)),
                'static_theta':static.theta,'local_theta':local.theta,
                'static_abs_regret':max(0,(r.theta-static.theta) if direction=='max' else (static.theta-r.theta)),
                'local_abs_regret':max(0,(r.theta-local.theta) if direction=='max' else (local.theta-r.theta)),
                'static_jaccard':jaccard(ids,static.deleted),'local_jaccard':jaccard(ids,local.deleted),
                'deleted_male_rate':float((sub['sex']=='Male').mean()),
                'deleted_high_income_rate':float((sub['income']=='>50K').mean()),
                'deleted_age_mean':float(sub['age'].mean()),
                'deleted_hours_mean':float(sub['hours_per_week'].mean()),
                'deleted_white_rate':float((sub['race']=='White').mean()),
                'status':r.status,
            })
            prev_set=ids.copy()
    np.savez_compressed(RESULTS/'adult_sets.npz',**sets)
    meta={'n':n,'folds':folds,'ridge_per_obs':1e-4,'full_theta':full.theta,
          'full_odds_ratio_per_1sd_contrast':float(np.exp(full.theta)),
          'income_rate':float(y.mean()),'male_rate':float(x_raw.mean()),
          'offset_mean':float(offset.mean()),'offset_sd':float(offset.std())}
    (RESULTS/'adult_model_meta.json').write_text(json.dumps(meta,indent=2))
    return pd.DataFrame(rows)


def summarize_real(df):
    rows=[]
    for (task,est),g in df.groupby(['task','estimator']):
        full=float(g.full_theta.iloc[0]);n=int(g.n.iloc[0])
        maxg=g[g.direction=='max'].sort_values('k');ming=g[g.direction=='min'].sort_values('k')

        out={'task':task,'dataset':g.dataset.iloc[0],'estimator':est,'n':n,'full_theta':full,
             'nonnested_events':int((g.nested_from_prev==False).sum()),
             'mean_prev_jaccard':float(g.prev_jaccard.mean()),
             'tie_fraction':float(g.set_tie_flag.mean()),
             'mean_jaccard_to_ols':float(g.jaccard_to_ols.mean())}
        for a in [.01,.05,.10]:
            target=max(1,round(a*n))
            up=maxg.iloc[(maxg.k-target).abs().argsort()[:1]].iloc[0]
            dn=ming.iloc[(ming.k-target).abs().argsort()[:1]].iloc[0]
            out[f'k_at_{int(a*100)}pct']=int(up.k)
            out[f'upper_shift_{int(a*100)}pct']=float(up.directional_shift)
            out[f'lower_shift_{int(a*100)}pct']=float(dn.directional_shift)
            out[f'worst_abs_shift_{int(a*100)}pct']=float(max(up.directional_shift,dn.directional_shift))

        cross=g.groupby('k').agg(lo=('extreme_theta','min'),hi=('extreme_theta','max')).reset_index()
        cr=cross[(cross.lo<=0)&(cross.hi>=0)]
        out['first_zero_cross_k']=int(cr.k.min()) if len(cr) else np.nan
        out['first_zero_cross_fraction']=float(cr.k.min()/n) if len(cr) else np.nan
        rows.append(out)
    return pd.DataFrame(rows)


def main():
    manifest={}
    t=perf_counter();print('Running residualized source-data paths...',flush=True)
    d=run_residualized_tasks();d.to_csv(RESULTS/'real_data_paths.csv',index=False)
    s=summarize_real(d);s.to_csv(RESULTS/'real_data_summary.csv',index=False)
    manifest['residualized']={'rows':len(d),'seconds':perf_counter()-t}
    print(manifest['residualized'],flush=True)
    t=perf_counter();print('Running Adult cross-fitted logistic path...',flush=True)
    a=run_adult();a.to_csv(RESULTS/'adult_logistic_path.csv',index=False)
    manifest['adult']={'rows':len(a),'seconds':perf_counter()-t}
    print(manifest['adult'],flush=True)
    (RESULTS/'real_data_manifest.json').write_text(json.dumps(manifest,indent=2))

if __name__=='__main__':
 try:main()
 except Exception:
  (LOGS/'real_data_error.log').write_text(traceback.format_exc());raise
