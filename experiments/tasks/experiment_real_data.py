import argparse
import json
import math
import time
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from model.osif_core import (
    ScalarMModel, directional_regret, fit_model, jaccard, newton_singleton_set,
    osif, static_if_set,
)
from data_provider.source_data import (
    DATA_ROOT, load_adult, load_communities, load_microcredit, load_tsetse,
)

SEED = 20260730


def _onehot():
    try:
        return OneHotEncoder(handle_unknown='ignore', sparse_output=True)
    except TypeError:
        return OneHotEncoder(handle_unknown='ignore', sparse=True)


def crossfit_logistic_offset(df, y, numeric, categorical, seed = SEED):
    out = np.empty(len(df), dtype=float)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    for fold, (tr, te) in enumerate(skf.split(df, y)):
        transformers = []
        if numeric:
            transformers.append(('num', Pipeline([('imp', SimpleImputer(strategy='median')), ('scale', StandardScaler())]), numeric))
        if categorical:
            transformers.append(('cat', Pipeline([('imp', SimpleImputer(strategy='most_frequent')), ('oh', _onehot())]), categorical))
        pre = ColumnTransformer(transformers)
        model = Pipeline([
            ('pre', pre),
            ('clf', LogisticRegression(C=1.0, penalty='l2', solver='liblinear', max_iter=1000, random_state=seed + fold)),
        ])
        model.fit(df.iloc[tr], y[tr])
        out[te] = model.decision_function(df.iloc[te])
    return np.clip(out, -25, 25)


def crossfit_ridge_offset(X, y, seed = SEED, alpha = 10.0):
    Xarr = np.asarray(X, dtype=float)
    out = np.empty(len(y), dtype=float)
    kf = KFold(n_splits=5, shuffle=True, random_state=seed)
    for tr, te in kf.split(Xarr):
        pipe = Pipeline([('imp', SimpleImputer(strategy='median')), ('scale', StandardScaler()), ('ridge', Ridge(alpha=alpha))])
        pipe.fit(Xarr[tr], y[tr])
        out[te] = pipe.predict(Xarr[te])
    return out


def robust_scale(resid):
    med = np.median(resid)
    mad = 1.4826 * np.median(np.abs(resid - med))
    return float(max(mad, 0.1 * np.std(resid), 1e-4))


def make_continuous_models(x, y, offset):
    resid = y - offset
    scale = robust_scale(resid)
    n = len(y)
    return {
        'OLS': ScalarMModel(x, y, offset, 'ols', reg=0.0),
        'Huber': ScalarMModel(x, y, offset, 'huber', reg=n * 1e-5, delta=1.345 * scale),
        'Pseudo-Huber': ScalarMModel(x, y, offset, 'pseudo_huber', reg=n * 1e-5, delta=1.345 * scale),
        'Median': ScalarMModel(x, y, offset, 'quantile', reg=n * 1e-5, tau=0.5),
    }


def path_for_model(dataset, model_name, model, alphas):
    theta0 = fit_model(model)
    n = model.n
    ks = sorted(set([0] + [max(1, min(n - 2, int(round(a * n)))) for a in alphas if a > 0]))
    rows = []
    sets = {}
    for direction in ('max', 'min'):
        for k in ks:
            if k == 0:
                theta = theta0; deleted = np.empty(0, dtype=int); curvature = model.reg + float(np.sum(model.curvature(theta0)))
                margin = np.inf; residual = model.reg * theta0 + float(np.sum(model.score(theta0))); flow_q = np.nan
                static_theta = theta0; newton_theta = theta0; static_j = 1.0; newton_j = 1.0; static_regret = 0.0; newton_regret = 0.0
            else:
                exact = osif(model, k, direction, center=theta0)
                theta = exact.theta; deleted = exact.deleted; curvature = exact.curvature; margin = exact.margin; residual = exact.residual
                scores = model.score(theta); ordered = np.sort(scores)
                flow_q = float(ordered[n - k - 1] if direction == 'max' else ordered[k])
                sset = static_if_set(model, theta0, k, direction)
                nset = newton_singleton_set(model, theta0, k, direction)
                static_theta = fit_model(model, sset, center=theta0)
                newton_theta = fit_model(model, nset, center=theta0)
                static_j = jaccard(sset, deleted); newton_j = jaccard(nset, deleted)
                static_regret = directional_regret(theta, static_theta, theta0, direction)
                newton_regret = directional_regret(theta, newton_theta, theta0, direction)
                sets.setdefault(k, {})[direction] = deleted
            keep = np.ones(n, dtype=bool)
            keep[deleted] = False
            right_derivative = model.reg * theta + float(np.sum(model.score(theta)[keep]))
            left_derivative = model.reg * theta + float(np.sum(model.score_left(theta)[keep]))
            stationarity_violation = max(left_derivative, 0.0) + max(-right_derivative, 0.0)
            stationarity_scale = model.reg * abs(theta) + float(np.sum(np.abs(model.score(theta)[keep]))) + 1e-12
            rows.append({
                'dataset': dataset, 'model': model_name, 'kind': model.kind, 'direction': direction,
                'n': n, 'k': k, 'alpha': k / n, 'theta0': theta0, 'theta': theta,
                'shift': theta - theta0, 'curvature': curvature,
                'curvature_per_retained': curvature / (n - k),
                'susceptibility': (n - k) / max(curvature, 1e-15),
                'margin': margin, 'relative_margin': margin / (float(np.std(model.score(theta))) + 1e-12) if np.isfinite(margin) else np.inf,
                'flow_q': flow_q, 'flow_prediction': n * flow_q / curvature if k > 0 and curvature > 0 else np.nan,
                'root_residual': residual, 'left_derivative': left_derivative, 'right_derivative': right_derivative,
                'stationarity_violation': stationarity_violation, 'normalized_stationarity_violation': stationarity_violation / stationarity_scale,
                'static_theta': static_theta, 'static_regret': static_regret, 'static_jaccard': static_j,
                'newton_theta': newton_theta, 'newton_regret': newton_regret, 'newton_jaccard': newton_j,
            })
    df = pd.DataFrame(rows)

    df['observed_flow'] = np.nan
    for direction, g in df.groupby('direction'):
        idx = g.sort_values('alpha').index
        aa = df.loc[idx, 'alpha'].to_numpy(float); tt = df.loc[idx, 'theta'].to_numpy(float)
        if len(aa) >= 2:
            df.loc[idx, 'observed_flow'] = np.gradient(tt, aa)
    return df, sets


def prepare_adult():
    d = load_adult()
    y = d['income_binary'].to_numpy(float)
    offset = crossfit_logistic_offset(
        d, y,
        numeric=['age', 'education_num', 'hours_per_week', 'capital_gain', 'capital_loss'],
        categorical=['race', 'occupation'],
    )
    male = (d['sex'] == 'Male').astype(float).to_numpy()
    x = male - 0.5
    model = ScalarMModel(x, y, offset, 'logistic', reg=len(d) * 1e-4)
    return {'Logistic': model}, d, offset


def prepare_tsetse():
    d = load_tsetse()
    cols = ['plow', 'TSI', 'prop_tropics', 'meantemp', 'meanrh', 'itx', 'malaria_index', 'coast', 'river', 'lon', 'abslat', 'meanalt', 'SI']
    d = d[cols + ['name', 'isocode']].dropna(subset=cols).reset_index(drop=True)
    y = d['plow'].to_numpy(float)
    nuis = [c for c in cols if c not in {'plow', 'TSI'}]
    offset = crossfit_logistic_offset(d, y, numeric=nuis, categorical=[])
    xraw = d['TSI'].to_numpy(float); x = (xraw - xraw.mean()) / xraw.std()
    model = ScalarMModel(x, y, offset, 'logistic', reg=len(d) * 1e-4)
    return {'Logistic': model}, d, offset


def prepare_continuous():
    out = []

    d = pd.read_csv(DATA_ROOT / 'winequality-red.csv'); d.columns = [c.replace(' ', '_') for c in d.columns]
    yraw = d['quality'].to_numpy(float); y = (yraw - yraw.mean()) / yraw.std()
    xraw = d['alcohol'].to_numpy(float); x = (xraw - xraw.mean()) / xraw.std()
    nuis = d[[c for c in d.columns if c not in {'quality', 'alcohol'}]]
    offset = crossfit_ridge_offset(nuis, y, alpha=10.0)
    out.append(('Wine / alcohol', make_continuous_models(x, y, offset), d, offset))

    d = pd.read_csv(DATA_ROOT / 'housing.csv')
    cols = ['median_house_value', 'median_income', 'housing_median_age', 'total_bedrooms', 'population', 'households']
    d = d[cols].dropna().reset_index(drop=True)
    yraw = d['median_house_value'].to_numpy(float); y = (yraw - yraw.mean()) / yraw.std()
    xraw = d['median_income'].to_numpy(float); x = (xraw - xraw.mean()) / xraw.std()
    nuis = d[['housing_median_age', 'total_bedrooms', 'population', 'households']]
    offset = crossfit_ridge_offset(nuis, y, alpha=20.0)
    out.append(('California Housing / median_income', make_continuous_models(x, y, offset), d, offset))

    d = load_communities()
    cols = ['ViolentCrimesPerPop', 'PctPopUnderPov', 'population', 'racepctblack', 'racePctWhite', 'medIncome', 'PctUnemployed', 'PctFam2Par', 'PctIlleg', 'PopDens']
    d = d[cols].apply(pd.to_numeric, errors='coerce').dropna().reset_index(drop=True)
    yraw = d['ViolentCrimesPerPop'].to_numpy(float); y = (yraw - yraw.mean()) / yraw.std()
    xraw = d['PctPopUnderPov'].to_numpy(float); x = (xraw - xraw.mean()) / xraw.std()
    nuis = d[[c for c in cols if c not in {'ViolentCrimesPerPop', 'PctPopUnderPov'}]]
    offset = crossfit_ridge_offset(nuis, y, alpha=10.0)
    out.append(('Communities / PctPopUnderPov', make_continuous_models(x, y, offset), d, offset))
    return out


def prepare_microcredit():
    out = []
    for site, d in load_microcredit().items():
        y = d['y'].to_numpy(float); D = d['D'].to_numpy(float)
        p = D.mean(); x = D - p

        offset = np.full(len(d), np.mean(y), dtype=float)
        models = make_continuous_models(x, y, offset)

        n = len(d); scale = robust_scale(y - offset)
        models['Huber'] = ScalarMModel(x, y, offset, 'huber', reg=n * 1e-8, delta=1.345 * scale)
        models['Pseudo-Huber'] = ScalarMModel(x, y, offset, 'pseudo_huber', reg=n * 1e-8, delta=1.345 * scale)
        models['Median'] = ScalarMModel(x, y, offset, 'quantile', reg=n * 1e-8, tau=0.5)
        out.append((f'Microcredit {site}', models, d, offset))
    return out


def binary_composition(dataset, d, offset, sets, selected_alphas):
    rows = []
    n = len(d)
    for k, dirs in sets.items():
        alpha = k / n
        if not any(abs(alpha - a) <= 1.0/n + 1e-9 for a in selected_alphas): continue
        for direction, idx in dirs.items():
            sub = d.iloc[idx]
            if dataset.startswith('Adult'):
                group_cols = ['income_binary', 'sex', 'race', 'occupation']
            else:
                group_cols = ['plow', 'isocode']
            for col in group_cols:
                full_counts = d[col].astype(str).value_counts(normalize=True)
                del_counts = sub[col].astype(str).value_counts(normalize=True)
                for level, share in del_counts.items():
                    rows.append({'dataset':dataset,'alpha':alpha,'k':k,'direction':direction,'group':col,'level':level,
                                 'deleted_share':share,'full_share':full_counts.get(level,0.0),
                                 'enrichment':share/max(full_counts.get(level,0.0),1e-12)})
            ycol = 'income_binary' if dataset.startswith('Adult') else 'plow'
            rows.append({'dataset':dataset,'alpha':alpha,'k':k,'direction':direction,'group':'summary','level':'mean_outcome',
                         'deleted_share':float(sub[ycol].mean()),'full_share':float(d[ycol].mean()),
                         'enrichment':float(sub[ycol].mean()/max(d[ycol].mean(),1e-12))})
            rows.append({'dataset':dataset,'alpha':alpha,'k':k,'direction':direction,'group':'summary','level':'mean_offset_probability',
                         'deleted_share':float(np.mean(1/(1+np.exp(-offset[idx])))),'full_share':float(np.mean(1/(1+np.exp(-offset)))),
                         'enrichment':float(np.mean(1/(1+np.exp(-offset[idx])))/max(np.mean(1/(1+np.exp(-offset))),1e-12))})
    return pd.DataFrame(rows)


def continuous_composition(dataset, d, sets, model_sets, selected_alphas):
    rows=[]; n=len(d)

    if dataset.startswith('Wine'): outcome='quality'; target='alcohol'
    elif dataset.startswith('California'): outcome='median_house_value'; target='median_income'
    elif dataset.startswith('Communities'): outcome='ViolentCrimesPerPop'; target='PctPopUnderPov'
    else: outcome='y'; target='D'
    for model_name, smap in model_sets.items():
        for k, dirs in smap.items():
            alpha=k/n
            if not any(abs(alpha-a)<=1.0/n+1e-9 for a in selected_alphas): continue
            for direction,idx in dirs.items():
                sub=d.iloc[idx]
                for col in [outcome,target]:
                    vals=pd.to_numeric(d[col],errors='coerce'); svals=pd.to_numeric(sub[col],errors='coerce')
                    rows.append({'dataset':dataset,'model':model_name,'alpha':alpha,'k':k,'direction':direction,'variable':col,
                                 'deleted_mean':float(svals.mean()),'full_mean':float(vals.mean()),'deleted_median':float(svals.median()),
                                 'full_median':float(vals.median()),'deleted_q90':float(svals.quantile(.9)),'full_q90':float(vals.quantile(.9))})
    return pd.DataFrame(rows)


def pairwise_overlaps(dataset, model_sets):
    rows=[]
    models=sorted(model_sets)
    for a,b in combinations(models,2):
        common=sorted(set(model_sets[a]) & set(model_sets[b]))
        for k in common:
            for direction in ('max','min'):
                if direction in model_sets[a][k] and direction in model_sets[b][k]:
                    rows.append({'dataset':dataset,'model_a':a,'model_b':b,'k':k,'direction':direction,
                                 'jaccard':jaccard(model_sets[a][k][direction],model_sets[b][k][direction])})
    return pd.DataFrame(rows)


def flow_summary(paths):
    rows=[]
    gcols=['dataset','model','direction']
    for key,g in paths.dropna(subset=['flow_prediction','observed_flow']).groupby(gcols):
        if len(g)<3: continue
        pear=pearsonr(g.flow_prediction,g.observed_flow)
        spear=spearmanr(g.flow_prediction,g.observed_flow)
        rmse=float(np.sqrt(np.mean((g.flow_prediction-g.observed_flow)**2)))
        scale=float(np.sqrt(np.mean(g.observed_flow**2)))+1e-12
        rows.append(dict(zip(gcols,key),n_points=len(g),pearson_r=float(pear.statistic),pearson_p=float(pear.pvalue),
                         spearman_r=float(spear.statistic),spearman_p=float(spear.pvalue),rmse=rmse,normalized_rmse=rmse/scale))
    return pd.DataFrame(rows)


def critical_fraction_logistic(model):
    x=model.x; y=model.y
    max_bad=((x>0)&(y==0))|((x<0)&(y==1))
    min_bad=((x>0)&(y==1))|((x<0)&(y==0))
    return max_bad.mean(),min_bad.mean(),int(max_bad.sum()),int(min_bad.sum())


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--out',type=Path,required=True); args=ap.parse_args(); args.out.mkdir(parents=True,exist_ok=True)
    t0=time.perf_counter(); all_paths=[]; comp=[]; overlaps=[]; dataset_rows=[]; critical_rows=[]


    for dataset, prep, alphas in [
        ('Adult / sex contrast', prepare_adult, [0,.001,.0025,.005,.01,.02,.05,.10,.15,.20]),
        ('Tsetse / TSI', prepare_tsetse, [0,.01,.02,.05,.10,.15,.20,.25,.30]),
    ]:
        models,d,offset=prep(); model_sets={}
        for model_name,model in models.items():
            p,s=path_for_model(dataset,model_name,model,alphas); all_paths.append(p); model_sets[model_name]=s
            amax,amin,kmax,kmin=critical_fraction_logistic(model)
            critical_rows.append({'dataset':dataset,'direction':'max','critical_k':kmax,'critical_alpha':amax})
            critical_rows.append({'dataset':dataset,'direction':'min','critical_k':kmin,'critical_alpha':amin})
            dataset_rows.append({'dataset':dataset,'model':model_name,'n':model.n,'theta0':fit_model(model),'y_mean':float(model.y.mean()),'x_sd':float(model.x.std()),'offset_sd':float(offset.std())})
        comp.append(binary_composition(dataset,d,offset,model_sets['Logistic'],[.01,.05,.10]))
        print('finished',dataset,flush=True)


    for dataset,models,d,offset in prepare_continuous():
        model_sets={}
        for model_name,model in models.items():
            p,s=path_for_model(dataset,model_name,model,[0,.005,.01,.02,.05,.10,.15,.20]); all_paths.append(p); model_sets[model_name]=s
            dataset_rows.append({'dataset':dataset,'model':model_name,'n':model.n,'theta0':fit_model(model),'y_mean':float(model.y.mean()),'x_sd':float(model.x.std()),'offset_sd':float(offset.std())})
        overlaps.append(pairwise_overlaps(dataset,model_sets))
        comp.append(continuous_composition(dataset,d,{},model_sets,[.01,.05,.10]))
        print('finished',dataset,flush=True)


    for dataset,models,d,offset in prepare_microcredit():
        model_sets={}
        for model_name,model in models.items():
            p,s=path_for_model(dataset,model_name,model,[0,.005,.01,.02,.05,.10,.20]); all_paths.append(p); model_sets[model_name]=s
            dataset_rows.append({'dataset':dataset,'model':model_name,'n':model.n,'theta0':fit_model(model),'y_mean':float(model.y.mean()),'x_sd':float(model.x.std()),'offset_sd':float(offset.std())})
        overlaps.append(pairwise_overlaps(dataset,model_sets))
        comp.append(continuous_composition(dataset,d,{},model_sets,[.01,.05,.10]))
        print('finished',dataset,flush=True)

    paths=pd.concat(all_paths,ignore_index=True); paths.to_csv(args.out/'real_data_paths.csv',index=False)
    pd.DataFrame(dataset_rows).to_csv(args.out/'real_data_datasets.csv',index=False)
    pd.DataFrame(critical_rows).to_csv(args.out/'logistic_critical_fractions.csv',index=False)
    compositions=pd.concat([x for x in comp if len(x)],ignore_index=True); compositions.to_csv(args.out/'real_data_composition.csv',index=False)
    overlap_df=pd.concat([x for x in overlaps if len(x)],ignore_index=True); overlap_df.to_csv(args.out/'cross_estimator_overlap.csv',index=False)
    flow=flow_summary(paths); flow.to_csv(args.out/'influence_flow_validation.csv',index=False)


    piv=paths.pivot_table(index=['dataset','model','n','k','alpha','theta0'],columns='direction',values='theta',aggfunc='first').reset_index()
    piv['sensitivity_width']=piv['max']-piv['min']; piv['max_abs_shift']=np.maximum(abs(piv['max']-piv.theta0),abs(piv['min']-piv.theta0))
    piv.to_csv(args.out/'real_data_sensitivity.csv',index=False)
    baseline=(paths[paths.k>0].groupby(['dataset','model'])
              .agg(points=('k','size'),mean_static_regret=('static_regret','mean'),max_static_regret=('static_regret','max'),
                   mean_newton_regret=('newton_regret','mean'),max_newton_regret=('newton_regret','max'),
                   mean_static_jaccard=('static_jaccard','mean'),mean_newton_jaccard=('newton_jaccard','mean'),
                   min_relative_margin=('relative_margin','min'),max_susceptibility=('susceptibility','max'))
              .reset_index())
    baseline.to_csv(args.out/'real_data_baseline_summary.csv',index=False)

    meta={'datasets':int(paths.dataset.nunique()),'models':int(paths[['dataset','model']].drop_duplicates().shape[0]),'path_rows':int(len(paths)),
          'composition_rows':int(len(compositions)),'overlap_rows':int(len(overlap_df)),'flow_groups':int(len(flow)),
          'max_abs_root_residual_smooth':float(paths.loc[paths.kind!='quantile','root_residual'].abs().max()),
          'max_normalized_stationarity_violation':float(paths.normalized_stationarity_violation.max()),'elapsed_seconds':time.perf_counter()-t0}
    (args.out/'real_data_meta.json').write_text(json.dumps(meta,indent=2)); print(json.dumps(meta,indent=2))

if __name__=='__main__': main()
