import os
import gzip,json,time,math,traceback
from pathlib import Path
from itertools import combinations
import numpy as np
import pandas as pd

from model.osif_core import (
 ScalarMModel,fit_model,osif,static_if_set,directional_regret,jaccard,
 adaptive_score_greedy_path
)
from data_provider.data_utils import (
 read_adult,read_wine,read_housing,read_communities,read_tsetse,read_microcredit
)

ROOT=Path(os.environ.get('OSIF_ROOT', Path(__file__).resolve().parents[2] / 'outputs'));RES=ROOT/'results';CACHE=ROOT/'cache';LOG=ROOT/'logs'
for p in [RES,CACHE,LOG]:p.mkdir(exist_ok=True)
A=np.load(CACHE/'fixed_problem_arrays.npz')
META=json.loads((CACHE/'fixed_problem_meta.json').read_text())
RNG=np.random.default_rng(20260730)
ALPHAS=[0,.0025,.005,.01,.02,.03,.05,.075,.10,.125,.15,.20,.25,.30]


raw_map={
 'adult':read_adult(False).dropna(),
 'wine':read_wine(),
 'housing':read_housing(),
 'communities':read_communities(),
 'tsetse':read_tsetse(),
}

problems=[]

for dataset,key in [('adult','adult_logistic'),('tsetse','tsetse_logistic')]:
 x=A[f'{key}__x'].astype(float);y=A[f'{key}__y'].astype(float);o=A[f'{key}__offset'].astype(float)
 m0=ScalarMModel(x,y,o,'logistic',reg=0.)
 t0=fit_model(m0);H0=float(np.sum(m0.curvature(t0)))
 reg=max(1e-10,1e-4*H0)
 problems.append((dataset,'logistic',ScalarMModel(x,y,o,'logistic',reg=reg),A[f'{key}__row_ids'],{'reg_rule':'1e-4 full curvature'}))


key='wine_poisson';x=A[f'{key}__x'].astype(float);y=A[f'{key}__y'].astype(float);o=A[f'{key}__offset'].astype(float)
pm0=ScalarMModel(x,y,o,'poisson',reg=0.);pt0=fit_model(pm0);pH=float(np.sum(pm0.curvature(pt0)))
problems.append(('wine_poisson','poisson',ScalarMModel(x,y,o,'poisson',reg=max(1e-10,1e-6*pH)),A[f'{key}__row_ids'],{'reg_rule':'1e-6 full curvature'}))


for dataset,key in [('wine','wine_continuous'),('housing','housing_continuous'),('communities','communities_continuous')]:
 x=A[f'{key}__x'].astype(float);y=A[f'{key}__y'].astype(float);o=A[f'{key}__offset'].astype(float)
 init=ScalarMModel(x,y,o,'ols',reg=0.);th=fit_model(init);resid=y-(o+x*th)
 scale=max(1e-3,1.4826*float(np.median(np.abs(resid-np.median(resid)))))
 reg=max(1e-10,1e-4*float(np.sum(x*x)))
 for kind in ['ols','huber','pseudo_huber','smooth_quantile','quantile']:
  problems.append((dataset,kind,ScalarMModel(x,y,o,kind,reg=reg,delta=1.345*scale,smooth=.15*scale),A[f'{key}__row_ids'],
                   {'robust_scale':scale,'reg_rule':'1e-4 sum x^2'}))


mc=read_microcredit()
for country,df in mc.items():
 d=df.dropna(subset=['y','D']).copy();xr=d['D'].to_numpy(float)-d['D'].mean();yr=d['y'].to_numpy(float)-d['y'].mean()
 sx=float(np.std(xr));sy=float(np.std(yr));x=xr/sx;y=yr/sy;o=np.zeros(len(d));
 init=ScalarMModel(x,y,o,'ols');th=fit_model(init);resid=y-x*th
 scale=max(1e-3,1.4826*float(np.median(np.abs(resid-np.median(resid)))))
 reg=max(1e-10,1e-4*float(np.sum(x*x)))
 for kind in ['ols','huber','pseudo_huber','smooth_quantile','quantile']:
  problems.append((f'micro_{country}',kind,ScalarMModel(x,y,o,kind,reg=reg,delta=1.345*scale,smooth=.15*scale),d.index.to_numpy(),
                   {'country':country,'sx':sx,'sy':sy,'robust_scale':scale,'reg_rule':'1e-4 sum x^2'}))

rows=[]; sets_store={}; nonnested=[]
for dataset,kind,m,row_ids,extra in problems:
 theta0=fit_model(m)
 K0=m.reg+float(np.sum(m.curvature(theta0)))
 ks=sorted(set(min(m.n-1,int(round(a*m.n))) for a in ALPHAS))
 for direction in ['max','min']:
  prev_set=set();prev_k=0;center=theta0
  for k in ks:
   alpha=k/m.n
   t=time.perf_counter();oo=osif(m,k,direction,center=center,tol=1e-9,deterministic_set=True);os_sec=time.perf_counter()-t
   center=oo.theta
   if k:
    Sif=static_if_set(m,theta0,k,direction);t=time.perf_counter();tif=fit_model(m,Sif,center=theta0,tol=1e-9);if_sec=time.perf_counter()-t
    jac=jaccard(oo.deleted,Sif);regret=directional_regret(oo.theta,tif,theta0,direction)
   else:
    Sif=np.empty(0,dtype=int);tif=theta0;if_sec=0.;jac=1.;regret=0.
   score_sd=float(np.std(m.score(oo.theta)))+1e-15
   cur=set(map(int,oo.deleted))
   if k>prev_k:
    lost=len(prev_set-cur);added=len(cur-prev_set)
    nonnested.append({'dataset':dataset,'kind':kind,'direction':direction,'prev_k':prev_k,'k':k,
                      'lost_from_previous':lost,'added_from_previous':added,'is_nested':int(lost==0),
                      'transition_jaccard':jaccard(prev_set,cur)})
   prev_set=cur;prev_k=k
   key=f'{dataset}|{kind}|{direction}|{k}'
   sets_store[key]=list(sorted(cur))
   rows.append({
    'dataset':dataset,'kind':kind,'direction':direction,'n':m.n,'k':k,'alpha':alpha,
    'theta0':theta0,'theta':oo.theta,'signed_shift':oo.theta-theta0,'absolute_shift':abs(oo.theta-theta0),
    'curvature':oo.curvature,'K0':K0,'curvature_ratio':oo.curvature/K0,
    'susceptibility_n_over_K':m.n/oo.curvature,'susceptibility_ratio':K0/oo.curvature,
    'margin':oo.margin,'margin_normalized':oo.margin/score_sd if np.isfinite(oo.margin) else np.inf,
    'boundary_score':oo.boundary_score,'osif_residual':oo.residual,
    'static_theta':tif,'static_regret':regret,'static_jaccard':jac,
    'osif_seconds':os_sec,'static_refit_seconds':if_sec,'reg':m.reg,
    **extra,
   })
  print('PATH',dataset,kind,direction,'n',m.n,'theta0',round(theta0,4),flush=True)

path_df=pd.DataFrame(rows);path_df.to_csv(RES/'real_data_paths.csv',index=False)
non_df=pd.DataFrame(nonnested);non_df.to_csv(RES/'real_data_nonnestedness.csv',index=False)
with gzip.open(RES/'real_data_sets.json.gz','wt',encoding='utf-8') as f:json.dump(sets_store,f)


over=[]
for (dataset,direction,k),g in path_df.groupby(['dataset','direction','k']):
 kinds=sorted(g.kind.unique())
 if len(kinds)<2 or k==0:continue
 for a,b in combinations(kinds,2):
  Sa=sets_store[f'{dataset}|{a}|{direction}|{k}'];Sb=sets_store[f'{dataset}|{b}|{direction}|{k}']
  over.append({'dataset':dataset,'direction':direction,'k':k,'alpha':k/int(g.n.iloc[0]),'kind_a':a,'kind_b':b,'jaccard':jaccard(Sa,Sb)})
pd.DataFrame(over).to_csv(RES/'real_data_estimator_overlap.csv',index=False)


desc=[]
def frame_for(dataset):
 if dataset.startswith('micro_'):
  c=dataset.split('_',1)[1];return mc[c].dropna(subset=['y','D']),['y','D']
 if dataset=='adult':return raw_map['adult'],['income_binary','sex_male','age','hours_per_week']
 if dataset in ('wine','wine_poisson'):return raw_map['wine'],['quality','alcohol','total sulfur dioxide']
 if dataset=='housing':return raw_map['housing'],['median_house_value','median_income','population']
 if dataset=='communities':return raw_map['communities'],['ViolentCrimesPerPop','PctIlleg','racepctblack']
 if dataset=='tsetse':return raw_map['tsetse'],['plow','TSI','malaria_index']
 raise KeyError(dataset)
for dataset,kind,m,row_ids,extra in problems:
 target_k=min(path_df[(path_df.dataset==dataset)&(path_df.kind==kind)].k.unique(),key=lambda z:abs(z/m.n-.1))
 frame,cols=frame_for(dataset)
 for direction in ['max','min']:
  S=sets_store[f'{dataset}|{kind}|{direction}|{target_k}']
  orig=row_ids[np.asarray(S,dtype=int)]
  sel=frame.loc[orig]
  rest=frame.drop(index=orig,errors='ignore')
  for c in cols:
   if c not in frame:continue
   vsel=pd.to_numeric(sel[c],errors='coerce');vrest=pd.to_numeric(rest[c],errors='coerce')
   desc.append({'dataset':dataset,'kind':kind,'direction':direction,'k':target_k,'alpha':target_k/m.n,'variable':c,
                'deleted_mean':vsel.mean(),'retained_mean':vrest.mean(),'mean_difference':vsel.mean()-vrest.mean(),
                'deleted_median':vsel.median(),'retained_median':vrest.median(),'deleted_n':vsel.notna().sum()})
pd.DataFrame(desc).to_csv(RES/'real_deleted_descriptors.csv',index=False)


greedy=[]
for dataset,kind in [('tsetse','logistic'),('micro_MON','ols'),('micro_MON','huber'),('micro_MON','smooth_quantile')]:
 match=[p for p in problems if p[0]==dataset and p[1]==kind][0];_,_,m,_,_=match;theta0=fit_model(m)
 maxk=min(int(round(.2*m.n)),300)
 for direction in ['max','min']:
  gs,gv=adaptive_score_greedy_path(m,maxk,direction,tol=1e-9)
  for k in sorted(set([1,5,10,int(.02*m.n),int(.05*m.n),int(.1*m.n),maxk])):
   if not 1<=k<=maxk:continue
   oo=osif(m,k,direction,center=theta0,tol=1e-9)
   greedy.append({'dataset':dataset,'kind':kind,'direction':direction,'n':m.n,'k':k,'alpha':k/m.n,
                  'theta0':theta0,'theta_star':oo.theta,'theta_greedy':gv[k-1],
                  'regret':directional_regret(oo.theta,gv[k-1],theta0,direction),
                  'jaccard':jaccard(oo.deleted,gs[k-1])})
pd.DataFrame(greedy).to_csv(RES/'real_data_greedy.csv',index=False)


breaks=[]
for dataset,key in [('adult','adult_logistic'),('tsetse','tsetse_logistic')]:
 x=A[f'{key}__x'].astype(float);y=A[f'{key}__y'].astype(float);o=A[f'{key}__offset'].astype(float);n=len(x)
 m0=ScalarMModel(x,y,o,'logistic',reg=0.);t0=fit_model(m0)
 for direction,mask in [('max',((x>0)&(y==0))|((x<0)&(y==1))),('min',((x>0)&(y==1))|((x<0)&(y==0)))]:
  kc=int(mask.sum()); finite_before=True;finite_at=True;theta_before=np.nan
  try:theta_before=osif(m0,kc-1,direction,center=t0,tol=1e-9).theta
  except RuntimeError:finite_before=False
  try:osif(m0,kc,direction,center=t0,tol=1e-9)
  except RuntimeError:finite_at=False
  breaks.append({'dataset':dataset,'direction':direction,'n':n,'critical_k':kc,'critical_alpha':kc/n,
                 'finite_at_kc_minus_1':int(finite_before),'finite_at_kc':int(finite_at),
                 'theta_at_kc_minus_1':theta_before})
pd.DataFrame(breaks).to_csv(RES/'real_logistic_breakdown.csv',index=False)


summary=(path_df.groupby(['dataset','kind','direction'],as_index=False)
         .agg(n=('n','first'),theta0=('theta0','first'),max_abs_shift=('absolute_shift','max'),
              max_susceptibility_ratio=('susceptibility_ratio','max'),min_curvature_ratio=('curvature_ratio','min'),
              min_margin_normalized=('margin_normalized',lambda x:float(np.nanmin(np.where(np.isfinite(x),x,np.nan)))),
              mean_static_regret=('static_regret','mean'),max_static_regret=('static_regret','max'),
              mean_static_jaccard=('static_jaccard','mean')))
summary.to_csv(RES/'real_data_summary.csv',index=False)
checks={
 'problems':len(problems),'path_rows':len(path_df),'datasets':sorted(path_df.dataset.unique().tolist()),
 'models':sorted(path_df.kind.unique().tolist()),
 'nonnested_transition_rate':float((non_df.is_nested==0).mean()),
 'nonnested_problem_direction_rate':float(non_df.groupby(['dataset','kind','direction']).is_nested.min().eq(0).mean()),
 'real_logistic_breakdown_checks_pass':bool(((pd.DataFrame(breaks).finite_at_kc_minus_1==1)&(pd.DataFrame(breaks).finite_at_kc==0)).all()),
}
(RES/'04_real_data_summary.json').write_text(json.dumps(checks,indent=2))
print(json.dumps(checks,indent=2))
