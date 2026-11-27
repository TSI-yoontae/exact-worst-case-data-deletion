from dataclasses import make_dataclass
from pathlib import Path
import os
import re

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.linalg import lsqr
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from data_provider.rds_reader import read_named_dataframe_list

DATA_DIR = Path(os.environ.get('FINDING_MIS_DATA', Path(__file__).resolve().parents[1] / 'dataset' / 'findingMIS-main' / 'data'))
CACHE_DIR = Path(os.environ.get('OSIF_ROOT', Path(__file__).resolve().parents[1] / 'outputs')) / 'cache'
CACHE_DIR.mkdir(parents=True, exist_ok=True)

ADULT_COLUMNS = [
    'age','workclass','fnlwgt','education','education_num','marital_status',
    'occupation','relationship','race','sex','capital_gain','capital_loss',
    'hours_per_week','native_country','income'
]

ResidualData = make_dataclass(
    "ResidualData",
    [
        "name",
        "x",
        "y",
        "row_ids",
        "raw",
        "target",
        "outcome",
    ],
    module=__name__,
)


def read_adult(include_test = False):
    paths = [DATA_DIR / 'Adult/adult.data']
    if include_test:
        paths.append(DATA_DIR / 'Adult/adult.test')
    pieces = []
    for j,p in enumerate(paths):
        df = pd.read_csv(
            p, header=None, names=ADULT_COLUMNS, na_values='?',
            skipinitialspace=True, comment='|'
        )
        for c in df.select_dtypes(include='object').columns:
            df[c] = df[c].astype('string').str.strip().str.rstrip('.')
        df['split'] = 'train' if j == 0 else 'test'
        pieces.append(df)
    out = pd.concat(pieces, ignore_index=True)
    out['income_binary'] = (out['income'] == '>50K').astype(float)
    out['sex_male'] = (out['sex'] == 'Male').astype(float)
    return out


def read_communities():
    names_path = DATA_DIR / 'Communities/communities.names'
    attrs = []
    pat = re.compile(r'^@attribute\s+([^\s]+)\s+', flags=re.I)
    for line in names_path.read_text(errors='replace').splitlines():
        m = pat.match(line.strip())
        if m:
            attrs.append(m.group(1))
    data = pd.read_csv(
        DATA_DIR / 'Communities/communities.data', header=None,
        names=attrs, na_values='?'
    )
    return data


def read_wine():
    p = DATA_DIR / 'winequality-red.csv'
    df = pd.read_csv(p)
    if df.shape[1] == 1:
        df = pd.read_csv(p, sep=';')
    return df


def read_housing():
    return pd.read_csv(DATA_DIR / 'housing.csv')


def read_sparrows():
    return pd.read_csv(DATA_DIR / 'SparrowsElphick.txt', sep='\t')


def read_trust():
    return pd.read_stata(DATA_DIR / 'trust_data.dta', convert_categoricals=False)


def read_tsetse():
    return pd.read_stata(DATA_DIR / 'tsetse_data.dta', convert_categoricals=False)


def read_martinez():
    return pd.read_csv(DATA_DIR / 'martinez.csv')


def read_rugged():
    return pd.read_csv(DATA_DIR / 'rugged_data.csv', encoding='latin1')


def read_microcredit():
    return read_named_dataframe_list(DATA_DIR / 'microcredit.rds')


def _make_design(df, numeric, categorical):
    numeric = [c for c in numeric if c in df.columns]
    categorical = [c for c in categorical if c in df.columns]
    trans = ColumnTransformer([
        ('num', Pipeline([
            ('imp', SimpleImputer(strategy='median')),
            ('scale', StandardScaler())
        ]), numeric),
        ('cat', Pipeline([
            ('imp', SimpleImputer(strategy='most_frequent')),
            ('onehot', OneHotEncoder(handle_unknown='ignore', drop='first'))
        ]), categorical),
    ], remainder='drop', sparse_threshold=0.1)
    X = trans.fit_transform(df)
    if not sparse.issparse(X):
        X = sparse.csr_matrix(np.asarray(X, dtype=float))
    else:
        X = X.tocsr().astype(float)
    return X, trans


def residualize_sparse(z, v, tol = 1e-10):
    v = np.asarray(v, dtype=float)
    n = v.size
    A = sparse.hstack([sparse.csr_matrix(np.ones((n,1))), z], format='csr')
    sol = lsqr(A, v, atol=tol, btol=tol, iter_lim=max(2000, 20*A.shape[1]))
    return v - A @ sol[0]


def residualize_frame(
    name,
    df,
    outcome,
    target,
    numeric_controls,
    categorical_controls = (),
    dropna_target_outcome = True,
):
    d = df.copy()
    if dropna_target_outcome:
        d = d.dropna(subset=[outcome, target]).copy()

    y0 = pd.to_numeric(d[outcome], errors='coerce').to_numpy(float)
    x0 = pd.to_numeric(d[target], errors='coerce').to_numpy(float)
    good = np.isfinite(y0) & np.isfinite(x0)
    d = d.loc[good].copy()
    y0 = y0[good]
    x0 = x0[good]
    Z, _ = _make_design(d, numeric_controls, categorical_controls)
    xr = residualize_sparse(Z, x0)
    yr = residualize_sparse(Z, y0)

    ids = d.index.to_numpy()
    return ResidualData(name, np.asarray(xr), np.asarray(yr), ids, d, target, outcome)


def source_residual_datasets():
    out = {}

    wine = read_wine()
    w_controls = [c for c in wine.columns if c not in ['quality','alcohol']]
    out['wine'] = residualize_frame('Wine', wine, 'quality', 'alcohol', w_controls)

    housing = read_housing()
    out['housing'] = residualize_frame(
        'California Housing', housing, 'median_house_value', 'median_income',
        ['longitude','latitude','housing_median_age','total_rooms','total_bedrooms','population','households'],
        ['ocean_proximity']
    )

    adult = read_adult(False).dropna().copy()
    out['adult'] = residualize_frame(
        'Adult Income', adult, 'income_binary', 'sex_male',
        ['age','education_num','hours_per_week','capital_gain','capital_loss'],
        ['race','occupation']
    )

    comm = read_communities()
    exclude = {'ViolentCrimesPerPop','PctIlleg','communityname','state','county','community','fold'}
    num = [c for c in comm.columns if c not in exclude]
    out['communities'] = residualize_frame(
        'Communities and Crime', comm, 'ViolentCrimesPerPop', 'PctIlleg', num
    )

    sparrows = read_sparrows()
    out['sparrows'] = residualize_frame(
        'Saltmarsh Sparrows', sparrows, 'tarsus', 'head',
        ['wingcrd','flatwing','culmen','nalospi','wt'], ['Sex','Age']
    )

    trust = read_trust()
    trust_cols = ['age','age2','male','urban_dum','district_ethnic_frac','frac_ethnicity_in_district']
    trust_cat = ['education','occupation','religion','living_conditions','isocode']
    out['trust'] = residualize_frame(
        'Trust', trust, 'trust_relatives', 'ln_export_area', trust_cols, trust_cat
    )

    tsetse = read_tsetse()
    out['tsetse'] = residualize_frame(
        'Tsetse', tsetse, 'plow', 'TSI',
        ['prop_tropics','meantemp','meanrh','itx','malaria_index','coast','river','lon','abslat','meanalt','SI']
    )

    mart = read_martinez()
    control_cols = [c for c in mart.columns if c not in {'countrycode','countryname','lngdp14','lndn13_fiw'}]
    out['martinez'] = residualize_frame(
        'Martinez Panel', mart, 'lngdp14', 'lndn13_fiw', control_cols
    )

    rugged = read_rugged()
    rugged_controls = [
        'lat','lon','soil','desert','tropical','dist_coast','near_coast','gemstones',
        'cont_africa','cont_asia','cont_europe','cont_oceania','cont_north_america','cont_south_america',
        'q_rule_law'
    ]
    out['rugged'] = residualize_frame(
        'Ruggedness', rugged, 'rgdppc_2000_m', 'rugged', rugged_controls
    )


    for country, df in read_microcredit().items():
        d = df.dropna(subset=['y','D']).copy()
        x = d['D'].to_numpy(float)
        y = d['y'].to_numpy(float)
        out[f'micro_{country}'] = ResidualData(
            f'Microcredit {country}', x-x.mean(), y-y.mean(), d.index.to_numpy(), d, 'D', 'y'
        )
    return out


def standardize_xy(x, y):
    x = np.asarray(x,float); y=np.asarray(y,float)
    sx = float(np.std(x))
    sy = float(np.std(y))
    if sx <= 0 or sy <= 0:
        raise ValueError('degenerate residual scale')
    return x/sx, y/sy, sx, sy
