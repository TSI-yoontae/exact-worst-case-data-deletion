import os
import json,time,math,traceback
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import spearmanr

from model.osif_core import (
 ScalarMModel,fit_model,osif,static_if_set,newton_singleton_set,
 adaptive_score_greedy_path,directional_regret,jaccard
)

ROOT=Path(os.environ.get('OSIF_ROOT', Path(__file__).resolve().parents[2] / 'outputs'));RES=ROOT/'results';LOG=ROOT/'logs'
RES.mkdir(exist_ok=True);LOG.mkdir(exist_ok=True)
RNG=np.random.default_rng(20260730)


stress=[]
n=300
alphas=[.05,.15,.30]
for sep in [.5,1.5,3.0]:
 for ridge_rel in [1e-4,1e-2,1e-1]:
  for tail in ['normal','t3']:
   for jitter in [1e-7,.03]:
    for rep in range(8):
     base=RNG.normal(size=n) if tail=='normal' else RNG.standard_t(3,size=n)/math.sqrt(3)
     x=np.round(base,1)+jitter*RNG.normal(size=n)
     x=x/(np.std(x)+1e-12)
     y=RNG.binomial(1,expit(sep*x)).astype(float)
     Htrue=float(np.sum(x*x*expit(sep*x)*(1-expit(sep*x))))
     reg=max(1e-8,ridge_rel*Htrue)
     m=ScalarMModel(x,y,np.zeros(n),'logistic',reg=reg)
     theta0=fit_model(m)
     maxk=int(max(alphas)*n)

     gsets,gvals=adaptive_score_greedy_path(m,maxk,'max',tol=1e-9)
     for alpha in alphas:
      k=int(round(alpha*n))
      oo=osif(m,k,'max',center=theta0,tol=1e-9,deterministic_set=True)
      Sif=static_if_set(m,theta0,k,'max'); tif=fit_model(m,Sif,center=theta0,tol=1e-9)
      Sn=newton_singleton_set(m,theta0,k,'max'); tn=fit_model(m,Sn,center=theta0,tol=1e-9)
      Sg=gsets[k-1]; tg=float(gvals[k-1])

      perturb_scale=1e-4
      mp=ScalarMModel(x,y,perturb_scale*RNG.normal(size=n),'logistic',reg=reg)
      op=osif(mp,k,'max',center=theta0,tol=1e-9,deterministic_set=True)
      shift=max(oo.theta-theta0,0.0)
      denom=max(shift,0.02)
      score_sd=float(np.std(m.score(oo.theta)))+1e-15
      stress.append({
       'sep':sep,'ridge_rel':ridge_rel,'tail':tail,'jitter':jitter,'rep':rep,
       'n':n,'alpha':alpha,'k':k,'theta0':theta0,'theta_star':oo.theta,'shift':shift,
       'curvature':oo.curvature,'curvature_per_n':oo.curvature/n,'susceptibility_n_over_K':n/oo.curvature,
       'margin':oo.margin,'margin_normalized':oo.margin/score_sd,
       'if_theta':tif,'newton_theta':tn,'greedy_theta':tg,
       'if_abs_gap':oo.theta-tif,'newton_abs_gap':oo.theta-tn,'greedy_abs_gap':oo.theta-tg,
       'if_regret_stable':max(0.,oo.theta-tif)/denom,
       'newton_regret_stable':max(0.,oo.theta-tn)/denom,
       'greedy_regret_stable':max(0.,oo.theta-tg)/denom,
       'if_jaccard':jaccard(oo.deleted,Sif),'newton_jaccard':jaccard(oo.deleted,Sn),
       'greedy_jaccard':jaccard(oo.deleted,Sg),
       'perturbed_theta':op.theta,'perturbed_set_jaccard':jaccard(oo.deleted,op.deleted),
       'set_instability':1-jaccard(oo.deleted,op.deleted),
      })
     print('A',sep,ridge_rel,tail,jitter,rep,flush=True)
stress_df=pd.DataFrame(stress);stress_df.to_csv(RES/'stress_logistic_factorial.csv',index=False)


corr=[]
valid=stress_df.replace([np.inf,-np.inf],np.nan).dropna()
for method in ['if','newton','greedy']:
 for outcome in [f'{method}_abs_gap',f'{method}_regret_stable']:
  r,p=spearmanr(np.log10(valid.susceptibility_n_over_K),valid[outcome])
  corr.append({'predictor':'log10(n/K)','outcome':outcome,'spearman_r':r,'p_value':p,'n':len(valid)})
r,p=spearmanr(-np.log10(np.maximum(valid.margin_normalized,1e-16)),valid.set_instability)
corr.append({'predictor':'-log10(normalized margin)','outcome':'set_instability','spearman_r':r,'p_value':p,'n':len(valid)})
pd.DataFrame(corr).to_csv(RES/'stress_correlations.csv',index=False)


tail_rows=[]
n=300
for tail in ['normal','t3','t1.5']:
 for contam in [0.,.05,.15]:
  for rep in range(15):
   x=RNG.normal(size=n)
   if tail=='normal': eps=RNG.normal(size=n)
   elif tail=='t3': eps=RNG.standard_t(3,size=n)/math.sqrt(3)
   else: eps=RNG.standard_t(1.5,size=n)/2.0
   y=.7*x+eps
   if contam>0:
    ids=RNG.choice(n,int(round(contam*n)),replace=False)
    y[ids]+=RNG.choice([-1.,1.],size=len(ids))*RNG.uniform(8,20,size=len(ids))
   y=(y-np.median(y))/(np.std(y)+1e-12)
   kinds=['ols','huber','pseudo_huber','smooth_quantile']
   for kind in kinds:
    reg=.01
    mm=ScalarMModel(x,y,np.zeros(n),kind,reg=reg,delta=1.345,smooth=.12)
    theta0=fit_model(mm)
    for alpha in [.05,.15,.30]:
     k=int(round(alpha*n))
     up=osif(mm,k,'max',center=theta0,tol=1e-9)
     dn=osif(mm,k,'min',center=theta0,tol=1e-9)
     tail_rows.append({
      'tail':tail,'contamination':contam,'rep':rep,'kind':kind,'alpha':alpha,'k':k,
      'theta0':theta0,'theta_max':up.theta,'theta_min':dn.theta,
      'deletion_width':up.theta-dn.theta,'max_shift':up.theta-theta0,'min_shift':theta0-dn.theta,
      'min_curvature':min(up.curvature,dn.curvature),
      'min_margin':min(up.margin,dn.margin),
     })
   print('B',tail,contam,rep,flush=True)
tail_df=pd.DataFrame(tail_rows);tail_df.to_csv(RES/'stress_heavy_tail.csv',index=False)
tail_summary=(tail_df.groupby(['tail','contamination','alpha','kind'],as_index=False)
              .agg(mean_width=('deletion_width','mean'),median_width=('deletion_width','median'),
                   p90_width=('deletion_width',lambda x:float(np.quantile(x,.9))),
                   mean_min_curvature=('min_curvature','mean')))
tail_summary.to_csv(RES/'stress_heavy_tail_summary.csv',index=False)


crit=[]; ridge_paths=[]
n=800
for sep in [.5,1.,2.,4.]:
 for rep in range(10):
  x=RNG.normal(size=n)
  y=RNG.binomial(1,expit(sep*x)).astype(float)
  plus_block=((x>0)&(y==0))|((x<0)&(y==1))
  minus_block=((x>0)&(y==1))|((x<0)&(y==0))
  for direction,kpred in [('max',int(plus_block.sum())),('min',int(minus_block.sum()))]:
   m0=ScalarMModel(x,y,np.zeros(n),'logistic',reg=0.)
   theta0=fit_model(m0)
   tested=sorted(set([0,max(0,kpred-5),max(0,kpred-2),max(0,kpred-1),kpred,min(n-1,kpred+1)]))
   outcomes={}
   for k in tested:
    try:
     oo=osif(m0,k,direction,center=theta0,tol=1e-9)
     outcomes[k]={'finite':True,'theta':oo.theta,'K':oo.curvature}
    except RuntimeError:
     outcomes[k]={'finite':False,'theta':np.nan,'K':np.nan}
   predicted_behavior=(all(outcomes[k]['finite'] for k in tested if k<kpred)
                       and all(not outcomes[k]['finite'] for k in tested if k>=kpred))
   crit.append({'sep':sep,'rep':rep,'direction':direction,'n':n,'predicted_kc':kpred,
                'predicted_alpha_c':kpred/n,'threshold_test_pass':int(predicted_behavior),
                'tested_json':json.dumps(outcomes)})


   p=expit(theta0*x);H0=float(np.sum(x*x*p*(1-p)))
   reg=max(1e-8,1e-4*H0)
   mr=ScalarMModel(x,y,np.zeros(n),'logistic',reg=reg)
   tr=fit_model(mr)
   grid=sorted(set([0,int(.25*kpred),int(.5*kpred),int(.75*kpred),max(0,kpred-10),max(0,kpred-5),max(0,kpred-2),max(0,kpred-1),kpred,min(n-1,kpred+1)]))
   for k in [z for z in grid if 0<=z<n]:
    oo=osif(mr,k,direction,center=tr,tol=1e-9)
    ridge_paths.append({'sep':sep,'rep':rep,'direction':direction,'n':n,'predicted_kc':kpred,
                        'distance_to_kc':kpred-k,'k':k,'alpha':k/n,'theta':oo.theta,
                        'curvature':oo.curvature,'susceptibility':1/oo.curvature,'reg':reg})
  print('C',sep,rep,plus_block.sum(),minus_block.sum(),flush=True)
crit_df=pd.DataFrame(crit);crit_df.to_csv(RES/'critical_threshold_tests.csv',index=False)
ridge_df=pd.DataFrame(ridge_paths);ridge_df.to_csv(RES/'critical_ridge_paths.csv',index=False)

checks={
 'factorial_cases':len(stress_df),
 'factorial_correlations':corr,
 'heavy_tail_cases':len(tail_df),
 'critical_threshold_cases':len(crit_df),
 'critical_threshold_pass_rate':float(crit_df.threshold_test_pass.mean()),
 'critical_threshold_failures':int((1-crit_df.threshold_test_pass).sum()),
}
(RES/'03_stress_summary.json').write_text(json.dumps(checks,indent=2))
print(json.dumps(checks,indent=2))
