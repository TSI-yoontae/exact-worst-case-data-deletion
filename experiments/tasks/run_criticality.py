from pathlib import Path
from time import perf_counter
import json
import traceback

import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import spearmanr

from utils.experiment_utils import ROOT
from model.osif import (
    ScalarMEstimator, _envelope_eval, fit_scalar, jaccard,
    local_fractional_baseline, osif_extreme, static_score_baseline_fast,
)

RESULTS=ROOT/'results';LOGS=ROOT/'logs'
RESULTS.mkdir(exist_ok=True);LOGS.mkdir(exist_ok=True)
KW=dict(tol_theta=5e-11,tol_score=1e-12,max_iter=220,max_abs=1e7)


def separability_dataset(seed=20260740):
    rng=np.random.default_rng(seed)
    n_clean_each=180;n_contra_each=20
    xp=rng.uniform(.4,2.2,n_clean_each); xn=-rng.uniform(.4,2.2,n_clean_each)
    xcp=rng.uniform(.4,2.2,n_contra_each); xcn=-rng.uniform(.4,2.2,n_contra_each)
    x=np.concatenate([xp,xn,xcp,xcn])
    y=np.concatenate([np.ones(n_clean_each),np.zeros(n_clean_each),np.zeros(n_contra_each),np.ones(n_contra_each)])
    contradiction=np.zeros(len(x),dtype=bool);contradiction[-2*n_contra_each:]=True
    perm=rng.permutation(len(x))
    return x[perm],y[perm],contradiction[perm]


def run_separability_paths():
    x,y,contradiction=separability_dataset();n=len(x);off=np.zeros(n)
    rows=[]
    ridge_levels=[0.0,1e-6,1e-5,1e-4,1e-3,1e-2]
    for lam in ridge_levels:
        model=ScalarMEstimator(x=x,y=y,offset=off,kind='logistic',ridge=lam*n,name=f'lambda={lam}')
        full=fit_scalar(model,**KW)
        for k in range(0,61):
            if k==0:
                theta=full.theta;finite=full.finite;curv=model.ridge+model.curvature(theta).sum() if finite else 0
                deleted=np.array([],dtype=int);margin=np.nan;boundary=np.nan;status=full.status;runtime=0
            else:
                res=osif_extreme(model,k,'max',theta0=full.theta,**KW)
                theta=res.theta;finite=res.finite;curv=res.curvature;deleted=res.deleted
                margin=res.margin;boundary=res.boundary_score;status=res.status;runtime=res.runtime_s
            if finite:
                scores=model.score(theta)
                ss=np.sort(scores)
                largest_retained=float(ss[-k-1]) if k>0 and k<n else float(ss[-1])
                precision=float(contradiction[deleted].mean()) if len(deleted) else np.nan
                recall=float(contradiction[deleted].sum()/contradiction.sum()) if len(deleted) else 0.0
            else:
                largest_retained=np.nan;precision=float(contradiction[deleted].mean()) if len(deleted) else np.nan;recall=float(contradiction[deleted].sum()/contradiction.sum()) if len(deleted) else np.nan
            rows.append({
                'ridge_per_obs':lam,'n':n,'k':k,'alpha':k/n,'theta':theta,'finite':finite,
                'curvature':curv,'susceptibility':(1/curv if finite and curv>0 else np.inf),
                'margin':margin,'boundary_deleted_score':boundary,'largest_retained_score':largest_retained,
                'contradiction_precision':precision,'contradiction_recall':recall,
                'status':status,'runtime_s':runtime,
            })
    df=pd.DataFrame(rows)

    out=[]
    for lam,g in df.groupby('ridge_per_obs',sort=False):
        g=g.sort_values('k').copy()
        theta=g.theta.to_numpy(float);alpha=g.alpha.to_numpy(float)
        deriv=np.full(len(g),np.nan)
        finite=np.isfinite(theta)
        for i in range(1,len(g)-1):
            if finite[i-1:i+2].all():
                deriv[i]=(theta[i+1]-theta[i-1])/(alpha[i+1]-alpha[i-1])
        pred=g.n.to_numpy()*g.largest_retained_score.to_numpy()/g.curvature.to_numpy()
        g['finite_difference_dtheta_dalpha']=deriv
        g['flow_prediction']=pred
        g['flow_relative_error']=np.abs(deriv-pred)/(np.maximum(np.abs(deriv),1e-8))
        out.append(g)
    return pd.concat(out,ignore_index=True)


def make_paired_logistic(rng,n,beta,ridge_per_obs,jitter):
    m=(n+1)//2
    xb=rng.normal(size=m);zb=rng.normal(size=m)
    p=expit(.35*zb+beta*xb)
    yb=rng.binomial(1,p).astype(float)
    x=np.repeat(xb,2)[:n]+rng.normal(scale=jitter,size=n)
    off=np.repeat(.35*zb,2)[:n]+rng.normal(scale=jitter,size=n)
    y=np.repeat(yb,2)[:n]
    return ScalarMEstimator(x=x,y=y,offset=off,kind='logistic',ridge=ridge_per_obs*n)


def envelope_value(model,theta,k,direction):
    f,h,_,_=_envelope_eval(model,float(theta),k,direction)
    return f,h


def run_curvature_margin(seed=20260741,reps=6):
    rng=np.random.default_rng(seed);rows=[];case=0
    n=100;k=10
    for beta in [.5,1.5,3.0,6.0]:
      for ridge in [1e-1,1e-2,1e-3,1e-4]:
       for jitter in [1.0,.1,.01,.001]:
        for rep in range(reps):
         model=make_paired_logistic(rng,n,beta,ridge,jitter)
         full=fit_scalar(model,**KW)
         perturb_sd=1e-3
         off2=model.offset+rng.normal(scale=perturb_sd,size=n)
         model2=ScalarMEstimator(x=model.x,y=model.y,offset=off2,kind='logistic',ridge=model.ridge)
         full2=fit_scalar(model2,**KW)
         for direction in ('max','min'):
          oracle=osif_extreme(model,k,direction,theta0=full.theta,**KW)
          pert=osif_extreme(model2,k,direction,theta0=full2.theta,**KW)
          static=static_score_baseline_fast(model,k,direction,exact_singletons=False,**KW)
          local=local_fractional_baseline(model,k,direction,**KW)

          if direction=='max':
              static_abs=max(0.0,oracle.theta-static.theta);local_abs=max(0.0,oracle.theta-local.theta)
          else:
              static_abs=max(0.0,static.theta-oracle.theta);local_abs=max(0.0,local.theta-oracle.theta)
          lo=min(oracle.theta,pert.theta)-.02;hi=max(oracle.theta,pert.theta)+.02
          grid=np.linspace(lo,hi,81)
          f1=np.array([envelope_value(model,t,k,direction)[0] for t in grid])
          f2=np.array([envelope_value(model2,t,k,direction)[0] for t in grid])
          hs=np.array([envelope_value(model,t,k,direction)[1] for t in grid])
          eps=float(np.max(np.abs(f1-f2)));kappa=float(np.min(hs))
          root_bound=eps/kappa if kappa>0 else np.inf
          score_delta=float(np.max(np.abs(model2.score(oracle.theta)-model.score(oracle.theta))))
          L=float(np.max(model.x*model.x)/4.0)
          sufficient_rhs=2*(score_delta+L*root_bound)
          sufficient=bool(oracle.margin>sufficient_rhs)
          same=np.array_equal(np.sort(oracle.deleted),np.sort(pert.deleted))
          rows.append({
            'case':case,'rep':rep,'direction':direction,'n':n,'k':k,'beta':beta,
            'ridge_per_obs':ridge,'jitter':jitter,'theta':oracle.theta,
            'curvature':oracle.curvature,'susceptibility':1/oracle.curvature,
            'margin':oracle.margin,'inverse_margin':1/max(oracle.margin,1e-16),
            'perturbed_theta':pert.theta,'root_shift':abs(pert.theta-oracle.theta),
            'set_jaccard':jaccard(oracle.deleted,pert.deleted),'set_same':same,
            'epsilon_envelope':eps,'kappa_grid':kappa,'root_bound':root_bound,
            'root_bound_holds':abs(pert.theta-oracle.theta)<=root_bound*(1+1e-6)+1e-10,
            'score_delta':score_delta,'L':L,'set_condition_rhs':sufficient_rhs,
            'set_condition_holds':sufficient,'set_condition_valid':(same if sufficient else np.nan),
            'static_abs_regret':static_abs,'local_abs_regret':local_abs,
            'static_jaccard':jaccard(oracle.deleted,static.deleted),
            'local_jaccard':jaccard(oracle.deleted,local.deleted),
          })
         case+=1
    return pd.DataFrame(rows)


def population_model_sample(rng,n,beta=1.2,lam=.02):
    x=rng.normal(size=n);z=rng.normal(size=n);off=.4*z+.15*np.sin(z)
    y=rng.binomial(1,expit(off+beta*x)).astype(float)
    return ScalarMEstimator(x=x,y=y,offset=off,kind='logistic',ridge=lam*n)


def run_mean_field(seed=20260742):
    rng_ref=np.random.default_rng(seed)
    nref=300_000
    ref_model=population_model_sample(rng_ref,nref)
    alphas=[.02,.05,.10,.20]
    refs={}
    full_ref=fit_scalar(ref_model,**KW)
    for a in alphas:
        k=int(round(a*nref));r=osif_extreme(ref_model,k,'max',theta0=full_ref.theta,**KW)
        refs[a]=r.theta
    rows=[]
    design=[(250,36),(1000,24),(4000,14),(16000,8)]
    for n,reps in design:
      for rep in range(reps):
        rng=np.random.default_rng(seed+100000*n+rep)
        model=population_model_sample(rng,n)
        full=fit_scalar(model,**KW)
        for a in alphas:
          k=max(1,int(round(a*n)))
          r=osif_extreme(model,k,'max',theta0=full.theta,**KW)
          rows.append({'n':n,'rep':rep,'alpha':a,'theta':r.theta,'reference_theta':refs[a],
                       'error':r.theta-refs[a],'abs_error':abs(r.theta-refs[a]),
                       'scaled_abs_error':abs(r.theta-refs[a])*np.sqrt(n),
                       'curvature':r.curvature,'margin':r.margin})
        if (rep+1)%10==0:print(f'[mean-field] n={n} rep={rep+1}/{reps}',flush=True)
    refdf=pd.DataFrame([{'alpha':a,'reference_theta':v,'n_reference':nref} for a,v in refs.items()])
    return pd.DataFrame(rows),refdf


def main():
    manifest={}
    t=perf_counter();print('Separability critical path...',flush=True)
    d=run_separability_paths();d.to_csv(RESULTS/'critical_separability_path.csv',index=False)
    manifest['separability']={'rows':len(d),'seconds':perf_counter()-t}
    print(manifest['separability'],flush=True)
    t=perf_counter();print('Curvature-margin perturbation grid...',flush=True)
    d=run_curvature_margin();d.to_csv(RESULTS/'curvature_margin_grid.csv',index=False)
    manifest['curvature_margin']={'rows':len(d),'seconds':perf_counter()-t}
    print(manifest['curvature_margin'],flush=True)
    t=perf_counter();print('Mean-field convergence...',flush=True)
    d,r=run_mean_field();d.to_csv(RESULTS/'mean_field_convergence.csv',index=False);r.to_csv(RESULTS/'mean_field_reference.csv',index=False)
    manifest['mean_field']={'rows':len(d),'seconds':perf_counter()-t}
    print(manifest['mean_field'],flush=True)
    (RESULTS/'criticality_manifest.json').write_text(json.dumps(manifest,indent=2))

if __name__=='__main__':
 try:main()
 except Exception:
  (LOGS/'criticality_error.log').write_text(traceback.format_exc());raise
