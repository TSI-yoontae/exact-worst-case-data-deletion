from dataclasses import make_dataclass
from pathlib import Path
import json

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.special import logit
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression, Ridge, PoissonRegressor
from sklearn.model_selection import KFold, StratifiedKFold

from data_provider.data_utils import (
    CACHE_DIR, read_adult, read_wine, read_housing, read_communities, read_tsetse
)

FixedScalarProblem = make_dataclass(
    "FixedScalarProblem",
    [
        "name",
        "x",
        "y",
        "offset",
        "row_ids",
        "raw",
        "outcome",
        "target",
        "nuisance",
    ],
    module=__name__,
)


def _transformer(numeric, categorical):
    return ColumnTransformer([
        ('num', Pipeline([
            ('imp', SimpleImputer(strategy='median')),
            ('scale', StandardScaler())
        ]), list(numeric)),
        ('cat', Pipeline([
            ('imp', SimpleImputer(strategy='most_frequent')),
            ('oh', OneHotEncoder(handle_unknown='ignore', drop='first'))
        ]), list(categorical)),
    ], remainder='drop', sparse_threshold=0.3)


def _finite_rows(df, outcome, target):
    d=df.copy()
    y=pd.to_numeric(d[outcome],errors='coerce')
    x=pd.to_numeric(d[target],errors='coerce')
    return d.loc[y.notna() & x.notna()].copy()


def crossfit_fixed_problem(
    name,
    df,
    outcome,
    target,
    numeric,
    categorical=(),
    outcome_family='gaussian',
    target_family='gaussian',
    folds=5,
    seed=20260730,
):
    d=_finite_rows(df,outcome,target)
    y=pd.to_numeric(d[outcome],errors='coerce').to_numpy(float)
    x=pd.to_numeric(d[target],errors='coerce').to_numpy(float)
    n=len(d)
    pred_y=np.full(n,np.nan)
    pred_x=np.full(n,np.nan)
    splitter=(StratifiedKFold(folds,shuffle=True,random_state=seed).split(d,y)
              if outcome_family=='binary' else
              KFold(folds,shuffle=True,random_state=seed).split(d))
    for fold,(tr,te) in enumerate(splitter):
        prep=_transformer(numeric,categorical)
        Xt=prep.fit_transform(d.iloc[tr])
        Xv=prep.transform(d.iloc[te])
        if outcome_family=='binary':
            my=LogisticRegression(C=1.0,solver='liblinear',max_iter=1000,random_state=seed+fold)
            my.fit(Xt,y[tr]); pred_y[te]=my.predict_proba(Xv)[:,1]
        elif outcome_family=='poisson':
            if sparse.issparse(Xt): Xt=Xt.toarray(); Xv=Xv.toarray()
            my=PoissonRegressor(alpha=1e-4,max_iter=1000,tol=1e-9)
            my.fit(Xt,y[tr]); pred_y[te]=my.predict(Xv)
        else:
            my=Ridge(alpha=1.0,solver='lsqr',tol=1e-10)
            my.fit(Xt,y[tr]); pred_y[te]=my.predict(Xv)

        if target_family=='binary':
            mx=LogisticRegression(C=1.0,solver='liblinear',max_iter=1000,random_state=seed+100+fold)
            mx.fit(Xt,x[tr]); pred_x[te]=mx.predict_proba(Xv)[:,1]
        else:
            mx=Ridge(alpha=1.0,solver='lsqr',tol=1e-10)
            mx.fit(Xt,x[tr]); pred_x[te]=mx.predict(Xv)

    if not np.all(np.isfinite(pred_y)) or not np.all(np.isfinite(pred_x)):
        raise RuntimeError(f'nonfinite cross-fitted predictions for {name}')
    xres=x-pred_x
    sx=np.std(xres)
    if sx<=1e-12: raise RuntimeError(f'degenerate residual target for {name}')
    xres=xres/sx
    if outcome_family=='binary':
        offset=logit(np.clip(pred_y,1e-5,1-1e-5))
        yout=y
    elif outcome_family=='poisson':
        offset=np.log(np.clip(pred_y,1e-8,None))
        yout=y
    else:
        offset=np.zeros(n)
        yout=y-pred_y
        sy=np.std(yout)
        if sy<=1e-12: raise RuntimeError(f'degenerate residual outcome for {name}')
        yout=yout/sy
    return FixedScalarProblem(name,xres,yout,offset,d.index.to_numpy(),d,outcome,target,
                              f'{folds}-fold fixed nuisance ({outcome_family}/{target_family})')


def build_all_fixed_problems(force=False):
    cache=CACHE_DIR/'fixed_problem_arrays.npz'
    meta_path=CACHE_DIR/'fixed_problem_meta.json'


    probs = {}

    adult=read_adult(False).dropna().copy()
    probs['adult_logistic']=crossfit_fixed_problem(
        'Adult income / sex',adult,'income_binary','sex_male',
        ['age','education_num','hours_per_week','capital_gain','capital_loss'],
        ['workclass','education','marital_status','occupation','relationship','race','native_country'],
        'binary','binary'
    )

    wine=read_wine()
    probs['wine_poisson']=crossfit_fixed_problem(
        'Wine sulfur count / alcohol',wine,'total sulfur dioxide','alcohol',
        [c for c in wine.columns if c not in ['total sulfur dioxide','alcohol']],(),
        'poisson','gaussian'
    )
    probs['wine_continuous']=crossfit_fixed_problem(
        'Wine quality / alcohol',wine,'quality','alcohol',
        [c for c in wine.columns if c not in ['quality','alcohol']],(),
        'gaussian','gaussian'
    )

    housing=read_housing()
    probs['housing_continuous']=crossfit_fixed_problem(
        'Housing value / income',housing,'median_house_value','median_income',
        ['longitude','latitude','housing_median_age','total_rooms','total_bedrooms','population','households'],
        ['ocean_proximity'],'gaussian','gaussian'
    )

    comm=read_communities()
    exclude={'ViolentCrimesPerPop','PctIlleg','communityname','state','county','community','fold'}
    num=[c for c in comm.columns if c not in exclude]
    probs['communities_continuous']=crossfit_fixed_problem(
        'Communities crime / PctIlleg',comm,'ViolentCrimesPerPop','PctIlleg',num,(),
        'gaussian','gaussian'
    )

    tsetse=read_tsetse()
    probs['tsetse_logistic']=crossfit_fixed_problem(
        'Tsetse plow / TSI',tsetse,'plow','TSI',
        ['prop_tropics','meantemp','meanrh','itx','malaria_index','coast','river','lon','abslat','meanalt','SI'],(),
        'binary','gaussian'
    )

    arrays={}
    meta={}
    for key,p in probs.items():
        arrays[f'{key}__x']=p.x; arrays[f'{key}__y']=p.y; arrays[f'{key}__offset']=p.offset; arrays[f'{key}__row_ids']=p.row_ids
        meta[key]={'name':p.name,'n':len(p.x),'outcome':p.outcome,'target':p.target,'nuisance':p.nuisance}
    np.savez_compressed(cache,**arrays)
    meta_path.write_text(json.dumps(meta,indent=2))
    return probs


if __name__=='__main__':
    probs=build_all_fixed_problems(True)
    for k,p in probs.items():
        print(k,len(p.x),np.mean(p.x),np.std(p.x),np.mean(p.y),np.std(p.y),np.min(p.offset),np.max(p.offset))
