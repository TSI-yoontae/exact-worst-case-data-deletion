import os
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import expit
from model.osif_core import ScalarMModel,fit_model,osif
ROOT=Path(os.environ.get('OSIF_ROOT', Path(__file__).resolve().parents[2] / 'outputs'));RES=ROOT/'results'
RNG=np.random.default_rng(20260730+303)
crit=[];ridge_paths=[];n=800
for sep in [.5,1.,2.,4.]:
 for rep in range(10):
  x=RNG.normal(size=n);y=RNG.binomial(1,expit(sep*x)).astype(float)
  plus=((x>0)&(y==0))|((x<0)&(y==1)); minus=((x>0)&(y==1))|((x<0)&(y==0))
  for direction,kpred in [('max',int(plus.sum())),('min',int(minus.sum()))]:
   m0=ScalarMModel(x,y,np.zeros(n),'logistic',reg=0.);theta0=fit_model(m0)
   tested=sorted(set([0,max(0,kpred-5),max(0,kpred-2),max(0,kpred-1),kpred,min(n-1,kpred+1)]))
   outcomes={}
   for k in tested:
    try:
     oo=osif(m0,k,direction,center=theta0,tol=1e-9)
     outcomes[k]={'finite':True,'theta':float(oo.theta),'K':float(oo.curvature)}
    except RuntimeError:
     outcomes[k]={'finite':False,'theta':None,'K':None}
   passed=all(outcomes[k]['finite'] for k in tested if k<kpred) and all(not outcomes[k]['finite'] for k in tested if k>=kpred)
   crit.append({'sep':sep,'rep':rep,'direction':direction,'n':n,'predicted_kc':kpred,'predicted_alpha_c':kpred/n,
                'threshold_test_pass':int(passed),'tested_json':json.dumps(outcomes)})
   p=expit(theta0*x);H0=float(np.sum(x*x*p*(1-p)));reg=max(1e-8,1e-4*H0)
   mr=ScalarMModel(x,y,np.zeros(n),'logistic',reg=reg);tr=fit_model(mr)
   grid=sorted(set([0,int(.25*kpred),int(.5*kpred),int(.75*kpred),max(0,kpred-10),max(0,kpred-5),max(0,kpred-2),max(0,kpred-1),kpred,min(n-1,kpred+1)]))
   for k in grid:
    if not 0<=k<n:continue
    oo=osif(mr,k,direction,center=tr,tol=1e-9)
    ridge_paths.append({'sep':sep,'rep':rep,'direction':direction,'n':n,'predicted_kc':kpred,
                        'distance_to_kc':kpred-k,'k':k,'alpha':k/n,'theta':oo.theta,
                        'curvature':oo.curvature,'susceptibility':1/oo.curvature,'reg':reg})
  print(sep,rep,int(plus.sum()),int(minus.sum()),flush=True)
crit_df=pd.DataFrame(crit);crit_df.to_csv(RES/'critical_threshold_tests.csv',index=False)
pd.DataFrame(ridge_paths).to_csv(RES/'critical_ridge_paths.csv',index=False)
summary_path=RES/'03_stress_summary.json'; s=json.loads(summary_path.read_text()) if summary_path.exists() else {}
s.update({'critical_threshold_cases':len(crit_df),'critical_threshold_pass_rate':float(crit_df.threshold_test_pass.mean()),
          'critical_threshold_failures':int((1-crit_df.threshold_test_pass).sum()),
          'endpoint_detection':'analytic logistic score limits, not sigmoid saturation'})
summary_path.write_text(json.dumps(s,indent=2));print(json.dumps(s,indent=2))
