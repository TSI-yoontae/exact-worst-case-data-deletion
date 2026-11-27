import os
import json,math
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import expit

from model.osif_core import ScalarMModel,fit_model,osif
from model.osif import ScalarMEstimator,fit_scalar,osif_extreme
from data_provider.data_utils import read_microcredit

ROOT=Path(os.environ.get('OSIF_ROOT', Path(__file__).resolve().parents[2] / 'outputs'));RES=ROOT/'results';CACHE=ROOT/'cache'
A=np.load(CACHE/'fixed_problem_arrays.npz')


models=[]

for dataset,key,kind in [('tsetse','tsetse_logistic','logistic'),('wine_poisson','wine_poisson','poisson')]:
 x=A[f'{key}__x'].astype(float);y=A[f'{key}__y'].astype(float);o=A[f'{key}__offset'].astype(float)
 base=ScalarMModel(x,y,o,kind,reg=0.);t=fit_model(base);H=float(np.sum(base.curvature(t)))
 reg=(1e-4 if kind=='logistic' else 1e-6)*H
 models.append((dataset,kind,ScalarMModel(x,y,o,kind,reg=max(reg,1e-10))))

key='wine_continuous';x=A[f'{key}__x'].astype(float);y=A[f'{key}__y'].astype(float);o=A[f'{key}__offset'].astype(float)
t=fit_model(ScalarMModel(x,y,o,'ols'));r=y-(o+x*t);scale=max(1e-3,1.4826*np.median(np.abs(r-np.median(r))));reg=1e-4*np.sum(x*x)
models.append(('wine','pseudo_huber',ScalarMModel(x,y,o,'pseudo_huber',reg=reg,delta=1.345*scale)))

key='housing_continuous';x=A[f'{key}__x'].astype(float);y=A[f'{key}__y'].astype(float);o=A[f'{key}__offset'].astype(float);reg=1e-4*np.sum(x*x)
models.append(('housing','ols',ScalarMModel(x,y,o,'ols',reg=reg)))

D=read_microcredit()['MON'].dropna(subset=['y','D']);x=(D.D-D.D.mean()).to_numpy(float);y=(D.y-D.y.mean()).to_numpy(float);x/=np.std(x);y/=np.std(y);o=np.zeros(len(x))
t=fit_model(ScalarMModel(x,y,o,'ols'));r=y-x*t;scale=max(1e-3,1.4826*np.median(np.abs(r-np.median(r))));reg=1e-4*np.sum(x*x)
models.append(('micro_MON','smooth_quantile',ScalarMModel(x,y,o,'smooth_quantile',reg=reg,smooth=.15*scale)))

flow=[]
for dataset,kind,m in models:
 Kmax=min(200,int(.2*m.n))
 for direction in ['max','min']:
  theta0=fit_model(m);results=[];center=theta0
  for k in range(Kmax+1):
   oo=osif(m,k,direction,center=center,tol=1e-10,deterministic_set=True);center=oo.theta;results.append(oo)
  for k in range(Kmax):
   a,b=results[k],results[k+1]
   scores=m.score(a.theta);keep=np.ones(m.n,dtype=bool);keep[a.deleted]=False
   q=float(np.max(scores[keep]) if direction=='max' else np.min(scores[keep]))
   pred=q/a.curvature;actual=b.theta-a.theta
   nested=set(map(int,a.deleted)).issubset(set(map(int,b.deleted)))
   flow.append({'dataset':dataset,'kind':kind,'direction':direction,'n':m.n,'k':k,'alpha':k/m.n,
                'theta':a.theta,'next_theta':b.theta,'actual_increment':actual,'flow_prediction':pred,
                'abs_error':abs(actual-pred),'relative_error':abs(actual-pred)/max(abs(actual),1e-10),
                'curvature':a.curvature,'boundary_retained_score':q,'margin':a.margin,
                'nested_transition':int(nested)})
  print('FLOW',dataset,kind,direction,Kmax,flush=True)
flow_df=pd.DataFrame(flow);flow_df.to_csv(RES/'source_flow_validation.csv',index=False)
flow_summary=(flow_df.groupby(['dataset','kind','direction'],as_index=False)
              .agg(points=('relative_error','size'),median_relative_error=('relative_error','median'),
                   p90_relative_error=('relative_error',lambda x:float(np.quantile(x,.9))),
                   correlation=('actual_increment',lambda x:np.nan),nested_rate=('nested_transition','mean')))

for i,row in flow_summary.iterrows():
 g=flow_df[(flow_df.dataset==row.dataset)&(flow_df.kind==row.kind)&(flow_df.direction==row.direction)]
 flow_summary.loc[i,'correlation']=np.corrcoef(g.actual_increment,g.flow_prediction)[0,1]
flow_summary.to_csv(RES/'source_flow_summary.csv',index=False)


mf=pd.read_csv(RES/'mean_field_convergence.csv')
mf_rows=[]
for alpha,g in mf.groupby('alpha'):
 z=g.groupby('n').agg(rmse=('error',lambda x:float(np.sqrt(np.mean(np.square(x))))),
                         mae=('abs_error','mean'),scaled_mae=('scaled_abs_error','mean')).reset_index()
 slope,intercept=np.polyfit(np.log(z.n),np.log(z.rmse),1)
 for _,r in z.iterrows():mf_rows.append({'alpha':alpha,'n':int(r.n),'rmse':r.rmse,'mae':r.mae,'scaled_mae':r.scaled_mae,'loglog_slope':slope})
pd.DataFrame(mf_rows).to_csv(RES/'mean_field_summary.csv',index=False)


cross=[];seed=20260742
for n in [250,1000,4000]:
 for rep in [0,1,2]:
  rng=np.random.default_rng(seed+100000*n+rep)
  x=rng.normal(size=n);z=rng.normal(size=n);off=.4*z+.15*np.sin(z);y=rng.binomial(1,expit(off+1.2*x)).astype(float)
  a=ScalarMModel(x,y,off,'logistic',reg=.02*n);b=ScalarMEstimator(x,y,off,'logistic',ridge=.02*n)
  ta=fit_model(a);tb=fit_scalar(b,tol_theta=5e-11,tol_score=1e-12,max_iter=220,max_abs=1e7).theta
  for alpha in [.02,.1,.2]:
   k=max(1,int(round(alpha*n)));oa=osif(a,k,'max',center=ta)
   ob=osif_extreme(b,k,'max',theta0=tb,tol_theta=5e-11,tol_score=1e-12,max_iter=220,max_abs=1e7)
   cross.append({'n':n,'rep':rep,'alpha':alpha,'theta_core':oa.theta,'theta_independent':ob.theta,
                 'abs_error':abs(oa.theta-ob.theta),'set_symmetric_difference':len(set(oa.deleted)^set(ob.deleted))})
cross_df=pd.DataFrame(cross);cross_df.to_csv(RES/'implementation_crosscheck.csv',index=False)

checks={'source_flow_points':len(flow_df),'source_flow_median_relative_error':float(flow_df.relative_error.median()),
        'source_flow_p90_relative_error':float(flow_df.relative_error.quantile(.9)),
        'source_flow_correlation':float(np.corrcoef(flow_df.actual_increment,flow_df.flow_prediction)[0,1]),
        'mean_field_slopes':{str(a):float(g.loglog_slope.iloc[0]) for a,g in pd.DataFrame(mf_rows).groupby('alpha')},
        'implementation_crosscheck_max_error':float(cross_df.abs_error.max()),
        'implementation_crosscheck_set_mismatches':int((cross_df.set_symmetric_difference>0).sum())}
(RES/'06_flow_summary.json').write_text(json.dumps(checks,indent=2));print(json.dumps(checks,indent=2))
