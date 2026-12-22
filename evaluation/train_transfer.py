"""Train the pretrain -> fine-tune model and compare it with the Gujarat-only baseline.

Replicates the notebook's pipeline (Trend, engineer, prepare, LOYO) and adds the
all-India pretraining pool. Everything is scored under the SAME LOYO protocol the
notebook reports, so anomaly R2 here is directly comparable to its 0.15.

Usage: python train_transfer.py            # uses whatever belt seasons exist
       python train_transfer.py --demo
"""
import argparse, glob, re, sys
import numpy as np, pandas as pd, geopandas as gpd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error

SEED = 0
PERIODS = ['oct', 'nov', 'dec', 'jan15']
T_MID = {'oct': 0.5, 'nov': 1.5, 'dec': 2.5, 'jan15': 3.25}
NAME_MAP = {'Aravali': 'Aravalli', 'Banas Kantha': 'Banas kantha', 'Batod': 'Botad',
            'Chhota Udaipur': 'Chhotaudepur', 'Devbhumi Dwarka': 'Devbhumi dwarka',
            'Gir Somnath': 'Gir somnath', 'Panch Mahals': 'Panch mahals',
            'Sabar Kantha': 'Sabar kantha', 'The Dangs': 'Dang'}


class Trend:
    """yield = a_district + b*t, pooled within-district slope (notebook verbatim)."""
    def fit(self, d, t, y):
        g = pd.DataFrame({'d': np.asarray(d), 't': np.asarray(t, float), 'y': np.asarray(y, float)})
        tc = g.t - g.groupby('d').t.transform('mean')
        yc = g.y - g.groupby('d').y.transform('mean')
        self.b = float((tc * yc).sum() / (tc ** 2).sum())
        self.a = g.groupby('d').y.mean() - self.b * g.groupby('d').t.mean()
        self.a0 = g.y.mean() - self.b * g.t.mean()
        return self

    def predict(self, d, t):
        return self.a.reindex(np.asarray(d)).fillna(self.a0).values + self.b * np.asarray(t, float)


def engineer(df, cutoff='jan15'):
    """Phenology-aware features available to BOTH domains (notebook's shared subset)."""
    P = PERIODS[:PERIODS.index(cutoff) + 1]
    L = P[-1]
    nd = lambda p: df[f'mod_NDVI_mean__{p}'].values
    f = {f'ndvi_{p}': nd(p) for p in P[:-1]}
    f.update({
        'ndvi_last': nd(L),
        'evi_last': df[f'mod_EVI_mean__{L}'].values,
        'ndvi_p90_last': df[f'mod_NDVI_p90__{L}'].values,
        'ndvi_sd_last': df[f'mod_NDVI_stdDev__{L}'].values,
        'ndvi_integral': sum(nd(p) for p in P),
        'gpp_cum': sum(df[f'mod_GPP_sum_mean__{p}'].values for p in P),
        'et_cum': sum(df[f'ET_sum_mm_mean__{p}'].values for p in P),
        'pet_cum': sum(df[f'PET_sum_mm_mean__{p}'].values for p in P),
        'et_ratio_last': df[f'ET_PET_ratio_mean__{L}'].values,
        'pet_last': df[f'PET_sum_mm_mean__{L}'].values,
    })
    for a_, b_ in zip(P[:-1], P[1:]):
        f[f'green_{b_}'] = nd(b_) - nd(a_)
    f['late_sow_idx'] = nd('oct') - nd(L)
    if len(P) >= 3:
        inc = np.clip(np.column_stack([nd(b_) - nd(a_) for a_, b_ in zip(P[:-1], P[1:])]), 0, None)
        tm = np.array([T_MID[p] for p in P[1:]])
        f['greenup_centroid'] = np.where(inc.sum(1) > 1e-4, (inc * tm).sum(1) / (inc.sum(1) + 1e-9), tm[-1])
    return pd.DataFrame(f, index=df.index)


def prepare(tr, te, prev, cutoff='jan15'):
    """Fold-safe: trend + feature detrending + lag fitted on TRAIN rows only."""
    trend = Trend().fit(tr.district, tr.t, tr.yield_t_ha)
    Ftr, Fte = engineer(tr, cutoff), engineer(te, cutoff)
    for c in Ftr.columns:
        ft = Trend().fit(tr.district, tr.t, Ftr[c])
        Ftr[c] = Ftr[c].values - ft.predict(tr.district, tr.t)
        Fte[c] = Fte[c].values - ft.predict(te.district, te.t)
    for F, df in ((Ftr, tr), (Fte, te)):
        ly = np.array([prev.get((d, s)) for d, s in zip(df.district, df.season)], dtype=float)
        F['lag_anom'] = np.nan_to_num(ly - trend.predict(df.district, df.t - 1))
    return dict(Xtr=Ftr, ytr=tr.yield_t_ha.values - trend.predict(tr.district, tr.t),
                Xte=Fte, trend_te=trend.predict(te.district, te.t))


def detrend_per_state(belt):
    """Each state detrended against ITSELF, so only the anomaly is shared.

    prepare() fits ONE pooled slope; without this, faster-improving states (Punjab,
    UP) drag Gujarat's district intercepts by up to 0.45 t/ha - larger than the
    error we are trying to reduce.
    """
    out = []
    for _, g in belt.groupby('state'):
        t = Trend().fit(g.district, g.t, g.yield_t_ha)
        g = g.copy()
        g['yield_t_ha'] = g.yield_t_ha.values - t.predict(g.district, g.t)
        out.append(g)
    return pd.concat(out, ignore_index=True)


def fit_predict(c, alpha=30.0):
    m = make_pipeline(StandardScaler(), Ridge(alpha=alpha)).fit(c['Xtr'], c['ytr'])
    return m.predict(c['Xte']) + c['trend_te']


def loyo(data, prev, belt=None, weight=3, seasons=None):
    """Leave-one-year-out. belt=None -> Gujarat-only baseline."""
    rows = []
    for s in (seasons or sorted(data.season.unique())):
        tr, te = data[data.season != s], data[data.season == s]
        if len(te) == 0 or tr.season.nunique() < 3:
            continue
        pool = tr
        if belt is not None:
            b = belt[~belt.season.isin({s})]                   # no cross-state season leak
            b = b.assign(yield_t_ha=b.yield_t_ha + tr.yield_t_ha.mean())
            cols = [c for c in tr.columns if c in b.columns]
            pool = pd.concat([tr] * weight + [b[cols]], ignore_index=True)
        c = prepare(pool, te, prev)
        # a handful of districts have no valid MODIS pixel in a window (full cloud mask).
        # Drop those TRAIN rows rather than impute; test rows keep the trend prediction.
        ok = c['Xtr'].notna().all(axis=1).values
        if not ok.all():
            c = {**c, 'Xtr': c['Xtr'][ok], 'ytr': c['ytr'][ok]}
        te_ok = c['Xte'].notna().all(axis=1).values
        pred = np.full(len(te), np.nan)
        pred[te_ok] = fit_predict({**c, 'Xte': c['Xte'][te_ok]})
        pred = np.where(np.isnan(pred), c['trend_te'], pred)
        rows.append(pd.DataFrame({'district': te.district.values, 'season': s,
                                  'y': te.yield_t_ha.values, 'pred': pred,
                                  'trend': c['trend_te']}))
    return pd.concat(rows, ignore_index=True)


def score(df, label):
    e = df.pred - df.y
    rmse = float(np.sqrt((e ** 2).mean()))
    anom = df.y - df.trend
    r2 = 1 - (e ** 2).sum() / (anom ** 2).sum()
    tr_rmse = float(np.sqrt(((df.trend - df.y) ** 2).mean()))
    return {'model': label, 'RMSE': round(rmse, 4), 'rRMSE_%': round(100 * rmse / df.y.mean(), 2),
            'anomaly_R2': round(float(r2), 4), 'trend_RMSE': round(tr_rmse, 4),
            'beats_trend': rmse < tr_rmse, 'n': len(df)}


def demo():
    rng = np.random.default_rng(0)
    n = 300
    d = pd.DataFrame({'district': rng.choice(list('ABCDE'), n),
                      'season': rng.choice([f'{y}-{y+1}' for y in range(2005, 2013)], n)})
    d['t'] = d.season.str[:4].astype(int) - 2005
    for p in PERIODS:
        for c in ['mod_NDVI_mean', 'mod_EVI_mean', 'mod_NDVI_p90', 'mod_NDVI_stdDev',
                  'mod_GPP_sum_mean', 'ET_sum_mm_mean', 'PET_sum_mm_mean', 'ET_PET_ratio_mean']:
            d[f'{c}__{p}'] = rng.normal(0.5, 0.1, n)
    d['yield_t_ha'] = 2 + 0.05 * d.t + 2.0 * d['mod_NDVI_mean__jan15'] + rng.normal(0, .15, n)
    prev = {}
    f = engineer(d)
    assert 'lag_anom' not in f and f.isna().sum().sum() == 0, 'engineer produced NaNs'
    c = prepare(d[d.season != '2010-2011'], d[d.season == '2010-2011'], prev)
    assert len(c['Xtr']) == (d.season != '2010-2011').sum()
    assert c['Xtr'].isna().sum().sum() == 0, 'NaNs in design matrix'
    out = loyo(d, prev)
    s = score(out, 'demo')
    assert s['n'] > 0 and np.isfinite(s['RMSE'])
    assert s['anomaly_R2'] > 0, f"planted NDVI signal not recovered: {s}"
    print('demo OK ->', s)


if __name__ == '__main__':
    if '--demo' in sys.argv:
        demo()


def build_gujarat(seasons):
    """Gujarat panel from the notebook's own MODIS + ET feature files."""
    def load(folder, prefix):
        fr = []
        for f in sorted(glob.glob(f'data/{folder}/{prefix}_district_*.csv')):
            m = re.search(r'_(\d{4}-\d{4})_([a-z0-9]+)\.csv$', f)
            if m and m.group(1) in seasons:
                d = pd.read_csv(f); d['season'], d['period'] = m.group(1), m.group(2); fr.append(d)
        return pd.concat(fr, ignore_index=True)
    def wide(df):
        df = df.drop(columns=[c for c in ('shapeID',) if c in df])
        lo = df.melt(id_vars=['shapeName', 'season', 'period'])
        lo['key'] = lo.variable + '__' + lo.period
        return lo.pivot_table(index=['shapeName', 'season'], columns='key',
                              values='value').reset_index().rename_axis(columns=None)
    w = wide(load('features_modis', 'modis')).merge(wide(load('features_et', 'et')),
                                                    on=['shapeName', 'season'])
    w['district'] = w.pop('shapeName').replace(NAME_MAP)
    y = pd.read_csv('data/yield/gujarat_wheat_district_yield_2005_2023.csv')
    p = w.merge(y, on=['district', 'season'], how='inner')
    p = p[p.area_ha >= 1000].sort_values(['district', 'season']).reset_index(drop=True)
    p['t'] = p.season.str[:4].astype(int) - 2005
    return p


# Top-5 wheat states by production share. Excludes Maharashtra/Himachal/Uttarakhand,
# which are low-yield and largely rainfed -- least like near-universally-irrigated Gujarat.
TOP5 = ['Uttar Pradesh', 'Madhya Pradesh', 'Punjab', 'Haryana', 'Rajasthan']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--states', default='all', choices=['all', 'top5'],
                    help='which belt states to pool')
    a, _ = ap.parse_known_args()

    belt = pd.read_csv('data/yield_india/belt_panel_partial.csv')
    if a.states == 'top5':
        belt = belt[belt.state.isin(TOP5)].copy()
        print(f'belt cut to top 5 states: {sorted(belt.state.unique())}')
    seasons = sorted(belt.season.unique())
    gj = build_gujarat(seasons)
    print(f'Gujarat : {len(gj)} rows, {gj.district.nunique()} districts, '
          f'{gj.season.nunique()} seasons ({seasons[0]}..{seasons[-1]})')
    print(f'Belt    : {len(belt)} rows, {belt.district.nunique()} districts, '
          f'{belt.state.nunique()} states')

    ally = pd.read_csv('data/yield/gujarat_wheat_district_yield_2005_2023.csv')
    allseas = sorted(ally.season.unique())
    psn = dict(zip(allseas[1:], allseas[:-1]))
    look = ally.set_index(['district', 'season']).yield_t_ha.to_dict()
    prev = {(d, s): look.get((d, psn.get(s))) for d in ally.district.unique() for s in allseas}

    belt_lev = detrend_per_state(belt)
    print(f'belt re-levelled: per-state anomaly mean '
          f'{belt_lev.groupby("state").yield_t_ha.mean().abs().max():.5f} (want ~0)')

    base = loyo(gj, prev)
    res = [score(base, 'Gujarat-only (baseline)')]
    for w in (1, 3, 5):
        res.append(score(loyo(gj, prev, belt_lev, weight=w), f'+ all-India pretrain (w={w})'))
    out = pd.DataFrame(res)
    print('\n=== LOYO RESULTS ({} seasons) ==='.format(gj.season.nunique()))
    print(out.to_string(index=False))
    path = f'outputs/transfer_loyo_{a.states}.csv'
    out.to_csv(path, index=False)
    print(f'\nsaved -> {path}')


if __name__ == '__main__' and '--demo' not in sys.argv:
    main()
