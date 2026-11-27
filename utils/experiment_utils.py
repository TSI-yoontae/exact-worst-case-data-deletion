from pathlib import Path
import json
import os

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from model.osif import ScalarMEstimator, fit_scalar
from data_provider.rds_reader import read_named_dataframe_list

SOURCE = Path(os.environ.get('FINDING_MIS_DATA', str(Path(__file__).resolve().parents[1] / 'dataset' / 'findingMIS-main' / 'data')))
ROOT = Path(os.environ.get('OSIF_ROOT', str(Path(__file__).resolve().parents[1] / 'outputs')))
CACHE = ROOT / 'cache'
CACHE.mkdir(parents=True, exist_ok=True)


def robust_scale(x):
    x = np.asarray(x, dtype=float)
    med = np.median(x)
    mad = np.median(np.abs(x - med)) / 0.6744897501960817
    if not np.isfinite(mad) or mad <= 1e-12:
        mad = np.std(x)
    return float(max(mad, 1e-8))


def standardize_pair(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    xs = float(np.std(x, ddof=0))
    ys = float(np.std(y, ddof=0))
    if xs <= 1e-12 or ys <= 1e-12:
        raise ValueError(f'near-constant residuals: x sd={xs}, y sd={ys}')
    return x / xs, y / ys, {'x_sd': xs, 'y_sd': ys}


def residualize_linear(
    x,
    y,
    Z = None,
):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    n = len(x)
    if Z is None:
        Z = np.ones((n, 1), dtype=float)
    else:
        Z = np.asarray(Z, dtype=float)
        if Z.ndim == 1:
            Z = Z[:, None]
        Z = np.column_stack([np.ones(n), Z])
    bx, *_ = np.linalg.lstsq(Z, x, rcond=None)
    by, *_ = np.linalg.lstsq(Z, y, rcond=None)
    return x - Z @ bx, y - Z @ by


def crossfit_ridge_residuals(
    x,
    y,
    Z,
    folds = 5,
    alpha = 1.0,
    seed = 20260730,
):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    Z = Z.copy()
    numeric = [c for c in Z.columns if pd.api.types.is_numeric_dtype(Z[c])]
    categorical = [c for c in Z.columns if c not in numeric]
    transformers = []
    if numeric:
        transformers.append(('num', Pipeline([
            ('impute', SimpleImputer(strategy='median')),
            ('scale', StandardScaler()),
        ]), numeric))
    if categorical:
        transformers.append(('cat', Pipeline([
            ('impute', SimpleImputer(strategy='most_frequent')),
            ('onehot', OneHotEncoder(handle_unknown='ignore', min_frequency=5)),
        ]), categorical))
    pre = ColumnTransformer(transformers, remainder='drop')
    pipe = Pipeline([('pre', pre), ('ridge', Ridge(alpha=alpha))])
    kf = KFold(n_splits=folds, shuffle=True, random_state=seed)
    x_hat = np.empty(len(x), dtype=float)
    y_hat = np.empty(len(y), dtype=float)
    for train, test in kf.split(Z):
        px = clone(pipe).fit(Z.iloc[train], x[train])
        py = clone(pipe).fit(Z.iloc[train], y[train])
        x_hat[test] = px.predict(Z.iloc[test])
        y_hat[test] = py.predict(Z.iloc[test])
    return x - x_hat, y - y_hat


def adult_crossfit_offset(seed = 20260730, folds = 5):
    cache = CACHE / f'adult_offset_seed{seed}_folds{folds}_liblinear.npz'
    meta_path = CACHE / f'adult_offset_seed{seed}_folds{folds}_liblinear.json'
    cols = [
        'age','workclass','fnlwgt','education','education_num','marital_status',
        'occupation','relationship','race','sex','capital_gain','capital_loss',
        'hours_per_week','native_country','income'
    ]
    df = pd.read_csv(
        SOURCE / 'Adult/adult.data', header=None, names=cols,
        na_values='?', skipinitialspace=True
    )
    for c in df.select_dtypes(include='object').columns:
        df[c] = df[c].astype('string').str.strip()
    y = (df['income'] == '>50K').astype(float).to_numpy()
    x = (df['sex'] == 'Male').astype(float).to_numpy()
    nuisance_cols = [c for c in cols if c not in {'income','sex'}]
    Z = df[nuisance_cols].copy()

    for c in Z.columns:
        if not pd.api.types.is_numeric_dtype(Z[c]):
            Z[c] = Z[c].astype(object).where(Z[c].notna(), np.nan)
    if cache.exists():
        arr = np.load(cache)
        return arr['x'], arr['y'], arr['offset'], df

    numeric = [c for c in nuisance_cols if pd.api.types.is_numeric_dtype(Z[c])]
    categorical = [c for c in nuisance_cols if c not in numeric]
    pre = ColumnTransformer([
        ('num', Pipeline([
            ('impute', SimpleImputer(strategy='median')),
            ('scale', StandardScaler()),
        ]), numeric),
        ('cat', Pipeline([
            ('impute', SimpleImputer(strategy='most_frequent')),
            ('onehot', OneHotEncoder(handle_unknown='ignore', min_frequency=10)),
        ]), categorical),
    ])
    clf = Pipeline([
        ('pre', pre),
        ('logit', LogisticRegression(C=1.0, solver='liblinear', max_iter=2000, tol=1e-8)),
    ])
    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    p = np.empty(len(df), dtype=float)
    for train, test in skf.split(Z, y):
        fitted = clone(clf).fit(Z.iloc[train], y[train])
        p[test] = fitted.predict_proba(Z.iloc[test])[:, 1]
    p = np.clip(p, 1e-6, 1 - 1e-6)
    offset = logit(p)
    np.savez_compressed(cache, x=x, y=y, offset=offset)
    meta_path.write_text(json.dumps({
        'n': len(df), 'positive_rate': float(y.mean()), 'male_rate': float(x.mean()),
        'offset_min': float(offset.min()), 'offset_max': float(offset.max()),
        'offset_mean': float(offset.mean()), 'folds': folds, 'seed': seed,
    }, indent=2))
    return x, y, offset, df


def load_communities():
    names_text = (SOURCE / 'Communities/communities.names').read_text(errors='replace')
    names = []
    for line in names_text.splitlines():
        line = line.strip()
        if line.lower().startswith('@attribute'):
            parts = line.split()
            names.append(parts[1])
    df = pd.read_csv(SOURCE / 'Communities/communities.data', header=None, names=names, na_values='?')
    return df


def prepare_real_residualized_tasks(seed = 20260730):
    cache = CACHE / f'real_residualized_seed{seed}.npz'
    meta_path = CACHE / f'real_residualized_seed{seed}.json'
    if cache.exists() and meta_path.exists():
        arrays = np.load(cache)
        meta = json.loads(meta_path.read_text())
        out = {}
        for name, info in meta.items():
            out[name] = {
                'x': arrays[f'{name}__x'], 'y': arrays[f'{name}__y'],
                'raw_index': arrays[f'{name}__idx'].astype(int), **info
            }
        return out

    tasks = {}

    wine = pd.read_csv(SOURCE / 'winequality-red.csv')
    target_x = 'alcohol'; target_y = 'quality'
    Zcols = [c for c in wine.columns if c not in {target_x, target_y}]
    xr, yr = crossfit_ridge_residuals(wine[target_x].to_numpy(), wine[target_y].to_numpy(), wine[Zcols], seed=seed)
    xs, ys, scale = standardize_pair(xr, yr)
    tasks['wine_alcohol'] = {'x': xs, 'y': ys, 'raw_index': wine.index.to_numpy(),
        'dataset': 'Wine Quality', 'target': 'alcohol', 'outcome': 'quality', 'nuisance': Zcols,
        'residualization': '5-fold cross-fitted ridge', **scale}


    housing = pd.read_csv(SOURCE / 'housing.csv')
    cols = ['median_house_value','median_income','housing_median_age','total_bedrooms','population','households']
    h = housing[cols].dropna().copy()
    target_x='median_income'; target_y='median_house_value'
    Zcols=['housing_median_age','total_bedrooms','population','households']
    xr, yr = crossfit_ridge_residuals(h[target_x].to_numpy(), h[target_y].to_numpy(), h[Zcols], seed=seed+1)
    xs, ys, scale = standardize_pair(xr, yr)
    tasks['housing_income'] = {'x': xs, 'y': ys, 'raw_index': h.index.to_numpy(),
        'dataset': 'California Housing', 'target': target_x, 'outcome': target_y,
        'nuisance': Zcols, 'residualization': '5-fold cross-fitted ridge', **scale}


    comm = load_communities()
    target_x='PctIlleg'; target_y='ViolentCrimesPerPop'
    identifiers={'state','county','community','communityname','fold'}
    numeric_cols=[c for c in comm.columns if c not in identifiers and c not in {target_x,target_y}]
    valid = comm[target_x].notna() & comm[target_y].notna()
    cdf=comm.loc[valid].reset_index(drop=False)
    xr, yr = crossfit_ridge_residuals(cdf[target_x].to_numpy(), cdf[target_y].to_numpy(), cdf[numeric_cols], seed=seed+2, alpha=10.0)
    xs, ys, scale = standardize_pair(xr, yr)
    tasks['communities_pctilleg'] = {'x': xs, 'y': ys, 'raw_index': cdf['index'].to_numpy(),
        'dataset': 'Communities and Crime', 'target': target_x, 'outcome': target_y,
        'nuisance': numeric_cols, 'residualization': '5-fold cross-fitted ridge (alpha=10)', **scale}


    tsetse = pd.read_stata(SOURCE / 'tsetse_data.dta', convert_categoricals=False)
    target_x='TSI'; target_y='plow'
    Zcols=['prop_tropics','meantemp','meanrh','itx','malaria_index','coast','river','lon','abslat','meanalt','SI']
    t = tsetse[[target_y,target_x]+Zcols].dropna().copy()
    xr, yr = crossfit_ridge_residuals(t[target_x].to_numpy(), t[target_y].to_numpy(), t[Zcols], seed=seed+3)
    xs, ys, scale = standardize_pair(xr, yr)
    tasks['tsetse_tsi'] = {'x': xs, 'y': ys, 'raw_index': t.index.to_numpy(),
        'dataset': 'Tsetse Fly', 'target': target_x, 'outcome': target_y,
        'nuisance': Zcols, 'residualization': '5-fold cross-fitted ridge', **scale}


    micro = read_named_dataframe_list(SOURCE / 'microcredit.rds')
    for site, df in micro.items():
        d = df.dropna(subset=['y','D']).copy()
        xr, yr = residualize_linear(d['D'].to_numpy(), d['y'].to_numpy(), None)
        xs, ys, scale = standardize_pair(xr, yr)
        tasks[f'microcredit_{site.lower()}'] = {'x': xs, 'y': ys, 'raw_index': d.index.to_numpy(),
            'dataset': f'Microcredit {site}', 'target': 'D', 'outcome': 'y',
            'nuisance': ['intercept'], 'residualization': 'FWL against intercept', **scale}

    arrays = {}
    meta = {}
    for name, task in tasks.items():
        arrays[f'{name}__x'] = task['x']
        arrays[f'{name}__y'] = task['y']
        arrays[f'{name}__idx'] = task['raw_index']
        meta[name] = {k: v for k, v in task.items() if k not in {'x','y','raw_index'}}
    np.savez_compressed(cache, **arrays)
    meta_path.write_text(json.dumps(meta, indent=2))
    return tasks


def make_real_estimators(task):
    x = np.asarray(task['x'], dtype=float)
    y = np.asarray(task['y'], dtype=float)
    n = len(x)
    zero = np.zeros(n)
    ols = ScalarMEstimator(x=x, y=y, offset=zero, kind='ols', name='OLS')
    theta_ols = fit_scalar(ols).theta
    residual = y - x * theta_ols
    delta = 1.345 * robust_scale(residual)
    return {
        'ols': ols,
        'huber': ScalarMEstimator(x=x, y=y, offset=zero, kind='huber', delta=delta,
                                  ridge=1e-7*n, name='Huber'),
        'pseudo_huber': ScalarMEstimator(x=x, y=y, offset=zero, kind='pseudo_huber', delta=delta,
                                         ridge=1e-7*n, name='Pseudo-Huber'),
        'median': ScalarMEstimator(x=x, y=y, offset=zero, kind='quantile', tau=0.5,
                                   ridge=1e-5*n, name='Ridge median'),
    }


def make_synthetic_model(kind, rng, n = 50, regime = 'regular'):

    z = rng.normal(size=n)
    if regime == 'small_margin':
        base = rng.normal(size=(n + 1)//2)
        x = np.repeat(base, 2)[:n] + rng.normal(scale=0.01, size=n)
        z = np.repeat(rng.normal(size=(n + 1)//2), 2)[:n] + rng.normal(scale=0.01, size=n)
    elif regime == 'high_leverage':
        x = rng.normal(size=n)
        idx = rng.choice(n, max(2, n//10), replace=False)
        x[idx] *= 6
    else:
        x = rng.normal(size=n)
    offset = 0.45*z + 0.2*np.sin(z)

    if kind == 'logistic':
        beta = {'regular': 1.0, 'heavy_tail': 1.5, 'low_curvature': 4.5,
                'small_margin': 1.5, 'high_leverage': 1.2}.get(regime, 1.0)
        p = expit(offset + beta*x)
        y = rng.binomial(1, p).astype(float)
        if regime == 'low_curvature':

            deterministic = (offset + beta*x > 0).astype(float)
            keep_noise = rng.random(n) < 0.08
            y = np.where(keep_noise, y, deterministic)
        ridge_per_obs = 1e-4 if regime == 'low_curvature' else 5e-3
        return ScalarMEstimator(x=x,y=y,offset=offset,kind='logistic',ridge=ridge_per_obs*n)

    if kind == 'poisson':
        beta = 0.45 if regime != 'low_curvature' else 0.9
        mu = np.exp(np.clip(offset + beta*x, -3, 3))
        y = rng.poisson(mu).astype(float)
        if regime == 'heavy_tail':
            idx = rng.choice(n, max(1,n//15), replace=False)
            y[idx] += rng.poisson(15, size=len(idx))
        return ScalarMEstimator(x=x,y=y,offset=offset,kind='poisson',ridge=2e-3*n)

    beta = 0.8
    if regime == 'heavy_tail':
        err = rng.standard_t(df=1.8, size=n)
        idx = rng.choice(n, max(2,n//12), replace=False)
        err[idx] += rng.normal(scale=10,size=len(idx))
    elif regime == 'high_leverage':
        err = rng.standard_t(df=3,size=n)
        idx = np.argsort(np.abs(x))[-max(2,n//10):]
        err[idx] += 4*np.sign(x[idx])
    else:
        err = rng.standard_t(df=4,size=n)
    y = offset + beta*x + err
    if kind == 'ols':
        return ScalarMEstimator(x=x,y=y,offset=offset,kind='ols',ridge=0)
    delta = 1.345 * robust_scale(err)
    if kind == 'huber':
        return ScalarMEstimator(x=x,y=y,offset=offset,kind='huber',delta=delta,ridge=1e-4*n)
    if kind == 'pseudo_huber':
        return ScalarMEstimator(x=x,y=y,offset=offset,kind='pseudo_huber',delta=delta,ridge=1e-4*n)
    if kind == 'quantile':
        return ScalarMEstimator(x=x,y=y,offset=offset,kind='quantile',tau=.5,ridge=1e-3*n)
    raise ValueError(kind)


def k_grid(n, max_fraction = 0.2, points = 36, dense_small = 10):
    kmax = max(1, min(n-2, int(np.floor(max_fraction*n))))
    small = np.arange(1, min(dense_small, kmax)+1)
    if kmax <= dense_small:
        return small.astype(int)
    geo = np.unique(np.round(np.geomspace(dense_small+1, kmax, points-dense_small)).astype(int))
    return np.unique(np.concatenate([small, geo])).astype(int)


def environment_info():
    import platform, scipy, sklearn, matplotlib, psutil
    return {
        'python': platform.python_version(), 'platform': platform.platform(),
        'numpy': np.__version__, 'pandas': pd.__version__, 'scipy': scipy.__version__,
        'sklearn': sklearn.__version__, 'matplotlib': matplotlib.__version__,
        'cpu_count': os.cpu_count(), 'memory_gib': psutil.virtual_memory().total/2**30,
    }
