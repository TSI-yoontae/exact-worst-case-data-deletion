from pathlib import Path
import os

import numpy as np
import pandas as pd

DATA_ROOT = Path(os.environ.get('FINDING_MIS_DATA', Path(__file__).resolve().parents[1] / 'dataset' / 'findingMIS-main' / 'data'))


def _as_numeric_frame(df):
    out = df.copy()
    for c in out.columns:
        out[c] = pd.to_numeric(out[c], errors='coerce')
    return out


def residualize(y, x, Z):
    y = np.asarray(y, float).reshape(-1)
    x = np.asarray(x, float).reshape(-1)
    Z = np.asarray(Z, float)
    if Z.ndim == 1:
        Z = Z[:, None]

    if not np.any(np.nanstd(Z, axis=0) < 1e-14):
        Z = np.column_stack([np.ones(len(y)), Z])
    coef, *_ = np.linalg.lstsq(Z, np.column_stack([y, x]), rcond=None)
    fitted = Z @ coef
    return y - fitted[:, 0], x - fitted[:, 1]


def one_hot(df, categorical, numeric):
    parts = []
    numeric = list(numeric)
    categorical = list(categorical)
    if numeric:
        parts.append(df[numeric].astype(float).reset_index(drop=True))
    if categorical:
        cat = pd.get_dummies(df[categorical].astype(str), drop_first=True, dtype=float)
        parts.append(cat.reset_index(drop=True))
    if not parts:
        return np.ones((len(df), 1))
    return pd.concat(parts, axis=1).to_numpy(float)


def load_wine_ols():
    d = pd.read_csv(DATA_ROOT / 'winequality-red.csv')
    d.columns = [c.replace(' ', '_') for c in d.columns]
    y = d['quality'].to_numpy(float)
    x = d['alcohol'].to_numpy(float)
    nuis = [c for c in d.columns if c not in {'quality', 'alcohol'}]
    Z = d[nuis].to_numpy(float)
    yr, xr = residualize(y, x, Z)
    return {'name': 'Wine / alcohol', 'y': yr, 'x': xr, 'n': len(d), 'raw': d}


def load_housing_ols():
    d = pd.read_csv(DATA_ROOT / 'housing.csv')
    cols = ['median_house_value', 'median_income', 'housing_median_age', 'total_bedrooms', 'population', 'households']
    d = d[cols].dropna().reset_index(drop=True)
    y = d['median_house_value'].to_numpy(float)
    x = d['median_income'].to_numpy(float)
    Z = d[['housing_median_age', 'total_bedrooms', 'population', 'households']].to_numpy(float)
    yr, xr = residualize(y, x, Z)
    return {'name': 'California Housing / median_income', 'y': yr, 'x': xr, 'n': len(d), 'raw': d}


def load_adult():
    cols = ['age', 'workclass', 'fnlwgt', 'education', 'education_num', 'marital_status', 'occupation',
            'relationship', 'race', 'sex', 'capital_gain', 'capital_loss', 'hours_per_week', 'native_country', 'income']
    d = pd.read_csv(DATA_ROOT / 'Adult/adult.data', header=None, names=cols, na_values='?', skipinitialspace=True)
    for c in d.select_dtypes(include='object').columns:
        d[c] = d[c].str.strip()
    d['income_binary'] = (d['income'] == '>50K').astype(float)
    return d.dropna().reset_index(drop=True)


def load_adult_ols():
    d = load_adult()
    y = d['income_binary'].to_numpy(float)
    x = d['age'].to_numpy(float)
    Z = one_hot(d,
                categorical=['sex', 'race', 'occupation'],
                numeric=['education_num', 'hours_per_week', 'capital_gain', 'capital_loss'])
    yr, xr = residualize(y, x, Z)
    return {'name': 'Adult / age', 'y': yr, 'x': xr, 'n': len(d), 'raw': d}


def load_sparrows_ols():
    d = pd.read_csv(DATA_ROOT / 'SparrowsElphick.txt', sep='\t')
    cols = ['wt', 'wingcrd', 'tarsus', 'head', 'flatwing', 'culmen', 'nalospi', 'Sex', 'Age']
    d = d[cols].dropna().reset_index(drop=True)
    y = d['tarsus'].to_numpy(float)
    x = d['head'].to_numpy(float)
    Z = d[['wingcrd', 'flatwing', 'culmen', 'nalospi', 'wt', 'Sex', 'Age']].to_numpy(float)
    yr, xr = residualize(y, x, Z)
    return {'name': 'Saltmarsh Sparrow / head', 'y': yr, 'x': xr, 'n': len(d), 'raw': d}


def load_tsetse():
    return pd.read_stata(DATA_ROOT / 'tsetse_data.dta', convert_categoricals=False)


def load_tsetse_ols():
    d = load_tsetse()
    cols = ['plow', 'TSI', 'prop_tropics', 'meantemp', 'meanrh', 'itx', 'malaria_index', 'coast', 'river', 'lon', 'abslat', 'meanalt', 'SI']
    d = d[cols].dropna().reset_index(drop=True)
    y = d['plow'].to_numpy(float)
    x = d['TSI'].to_numpy(float)
    Z = d[[c for c in cols if c not in {'plow', 'TSI'}]].to_numpy(float)
    yr, xr = residualize(y, x, Z)
    return {'name': 'Tsetse / TSI', 'y': yr, 'x': xr, 'n': len(d), 'raw': d}


def load_trust_ols():
    d = pd.read_stata(DATA_ROOT / 'trust_data.dta', convert_categoricals=False)
    cols = ['trust_relatives', 'ln_export_area', 'age', 'age2', 'male', 'urban_dum', 'education', 'occupation',
            'religion', 'living_conditions', 'district_ethnic_frac', 'frac_ethnicity_in_district', 'isocode']
    d = d[cols].dropna().reset_index(drop=True)
    y = d['trust_relatives'].to_numpy(float)
    x = d['ln_export_area'].to_numpy(float)
    Z = one_hot(d,
                categorical=['education', 'occupation', 'religion', 'living_conditions', 'isocode'],
                numeric=['age', 'age2', 'male', 'urban_dum', 'district_ethnic_frac', 'frac_ethnicity_in_district'])
    yr, xr = residualize(y, x, Z)
    return {'name': 'Mistrust / ln_export_area', 'y': yr, 'x': xr, 'n': len(d), 'raw': d}


def _communities_names():
    names = []
    with open(DATA_ROOT / 'Communities/communities.names', encoding='latin1') as f:
        for line in f:
            line = line.strip()
            if line.startswith('@attribute'):
                names.append(line.split()[1])
    return names


def load_communities():
    names = _communities_names()
    d = pd.read_csv(DATA_ROOT / 'Communities/communities.data', header=None, names=names, na_values='?')
    return d


def load_communities_ols():
    d = load_communities()
    cols = ['ViolentCrimesPerPop', 'PctPopUnderPov', 'population', 'racepctblack', 'racePctWhite', 'medIncome',
            'PctUnemployed', 'PctFam2Par', 'PctIlleg', 'PopDens']
    d = _as_numeric_frame(d[cols]).dropna().reset_index(drop=True)
    y = d['ViolentCrimesPerPop'].to_numpy(float)
    x = d['PctPopUnderPov'].to_numpy(float)
    Z = d[[c for c in cols if c not in {'ViolentCrimesPerPop', 'PctPopUnderPov'}]].to_numpy(float)
    yr, xr = residualize(y, x, Z)
    return {'name': 'Communities / PctPopUnderPov', 'y': yr, 'x': xr, 'n': len(d), 'raw': d}


def load_ols_source_problems():
    loaders = [load_wine_ols, load_housing_ols, load_adult_ols, load_sparrows_ols,
               load_tsetse_ols, load_trust_ols, load_communities_ols]
    out = []
    for f in loaders:
        out.append(f())
    return out


def load_microcredit():


    from data_provider.rds_minimal import read_rds, RObj, STRSXP, CHARSXP, SYMSXP, LISTSXP
    path = DATA_ROOT / 'microcredit.rds'
    _, obj, _ = read_rds(path)
    def scalar_string(x):
        if x is None: return None
        if isinstance(x, RObj):
            if x.type == CHARSXP: return x.value
            if x.type == SYMSXP: return scalar_string(x.value)
            if x.type == STRSXP: return [scalar_string(z) for z in x.value]
        return x
    names = None
    attrs = obj.attrs
    while attrs is not None:
        car, cdr = attrs.value
        if scalar_string(attrs.tag) == 'names':
            names = scalar_string(car)
            break
        attrs = cdr
    if names is None:
        names = ['BIH', 'MON', 'ETH', 'MEX', 'MOR', 'PHI', 'IND']
    out = {}
    for name, frame in zip(names, obj.value):
        y = np.asarray(frame.value[0].value, dtype=float)
        D = np.asarray(frame.value[1].value, dtype=float)
        D[D <= -2_000_000_000] = np.nan
        d = pd.DataFrame({'y': y, 'D': D}).replace([np.inf, -np.inf], np.nan).dropna().reset_index(drop=True)
        out[str(name)] = d
    return out
