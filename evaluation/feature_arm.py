"""Phase 2: wire the unused Sentinel-2 / Sentinel-1 / Dynamic World columns.

data/features/sat_district_*.csv holds 252 numeric columns per period -- full S2
reflectance and indices, S1 descending SAR, and Dynamic World class fractions, each
as max/mean/median/min/p10/p90/stdDev. The notebook loads this table as `sat_l` and
never merges it: the model runs on 24 MODIS/ET features.

Two reasons that is not simply an oversight, and why this arm is scored separately:

  1. The S2/S1 record starts in 2017-18, so it overlaps the DES labels for only SIX
     seasons. The MODIS arm has eighteen. Fewer seasons means a weaker trend fit and
     far fewer LOYO folds, so S2 numbers are NOT comparable to the notebook's.
  2. 217 usable columns against ~160 labelled rows is p > n. Anything selected on
     the full set will fit noise, so selection happens INSIDE each fold.

The honest comparison is therefore MODIS-only vs MODIS+S2 ON THE SAME SIX SEASONS.
That is what this reports: if the extra columns carry signal, the paired contrast
shows it; if they do not, the result is a documented negative.

Scored at every scale via scale_eval, because district and state rankings differ.

Usage:  python feature_arm.py [--topk 12] [--no-plot]
        python feature_arm.py --demo
"""
import argparse
import os
import re
import sys
import warnings

warnings.filterwarnings('ignore')
sys.stdout.reconfigure(encoding='utf-8', errors='replace')

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from scale_eval import score_scales, variance_audit

PERIODS = ['oct', 'nov', 'dec', 'jan15']
NAME_MAP = {'Aravali': 'Aravalli', 'Banas Kantha': 'Banas kantha', 'Batod': 'Botad',
            'Chhota Udaipur': 'Chhotaudepur', 'Devbhumi Dwarka': 'Devbhumi dwarka',
            'Gir Somnath': 'Gir somnath', 'Panch Mahals': 'Panch mahals',
            'Sabar Kantha': 'Sabar kantha', 'The Dangs': 'Dang'}
# Families worth keeping: red-edge / moisture indices and SAR are the physically
# distinct ones. Raw reflectance bands are dropped -- they duplicate the indices
# (canonical corr 0.995) and triple the column count.
KEEP_S2 = ('s2_NDRE', 's2_NDMI', 's2_NDWI', 's2_GNDVI', 's2_MSAVI', 's2_SAVI',
           's2_EVI', 's2_NDVI', 's2_NBR')
KEEP_S1 = ('s1des_VV', 's1des_VH', 's1des_VVmVH')
KEEP_DW = ('dw_crops', 'dw_bare', 'dw_water', 'dw_grass')
# Within a district polygon, p90-p10 is a spread: how uneven the crop is. That is
# the one thing a district mean throws away, and the natural candidate for the
# aggregation bias the variance audit measures.
SPREAD_OF = ('s2_NDVI', 's2_NDRE', 's2_NDMI', 'dw_crops')


class Trend:
    """Per-district linear trend with a shared slope (the notebook's estimator)."""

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


# --------------------------------------------------------------------- loading

def load_periodic(folder, prefix, level='district'):
    frames = []
    for f in sorted(os.listdir(folder)):
        m = re.match(rf'{prefix}_{level}_(\d{{4}}-\d{{4}})_([a-z0-9]+)\.csv$', f)
        if m:
            d = pd.read_csv(os.path.join(folder, f))
            d['season'], d['period'] = m.group(1), m.group(2)
            frames.append(d)
    return pd.concat(frames, ignore_index=True)


def to_wide(df, key='shapeName'):
    df = df.drop(columns=[c for c in ('shapeID',) if c in df])
    num = df.select_dtypes(include=[np.number]).columns.tolist()
    long = df.melt(id_vars=[key, 'season', 'period'], value_vars=num)
    long['key'] = long['variable'] + '__' + long['period']
    return (long.pivot_table(index=[key, 'season'], columns='key', values='value')
            .reset_index().rename_axis(columns=None))


def build_panel():
    """Labels joined to MODIS+ET (long record) and to S2/S1/DW (short record)."""
    y = pd.read_csv('data/yield/gujarat_wheat_district_yield_2005_2023.csv')
    y = y[pd.to_numeric(y.yield_t_ha, errors='coerce').notna()].copy()
    y['yield_t_ha'] = y.yield_t_ha.astype(float)
    y['t'] = y.season.str[:4].astype(int) - 2005
    y = y[y.area_ha >= 1000]
    y['district'] = y.district.str.strip().str.capitalize()

    mod = to_wide(load_periodic('data/features_modis', 'modis'))
    et = to_wide(load_periodic('data/features_et', 'et'))
    base = mod.merge(et, on=['shapeName', 'season'], how='inner')
    base['district'] = base.pop('shapeName').replace(NAME_MAP).str.strip().str.capitalize()

    sat = to_wide(load_periodic('data/features', 'sat'))
    sat['district'] = sat.pop('shapeName').replace(NAME_MAP).str.strip().str.capitalize()

    long_panel = y.merge(base, on=['district', 'season'], how='inner')
    short_panel = long_panel.merge(sat, on=['district', 'season'], how='inner')
    return long_panel, short_panel


# ------------------------------------------------------------- feature builders

def modis_feats(df, cutoff='jan15'):
    """The notebook's MODIS/ET block, trimmed to what is reconstructible here."""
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
    })
    for c in ('ET_sum_mm_mean', 'PET_sum_mm_mean'):
        if f'{c}__{L}' in df:
            f[c.split("_")[0].lower() + '_cum'] = sum(df[f'{c}__{p}'].values for p in P)
    if f'ET_PET_ratio_mean__{L}' in df:
        f['et_ratio_last'] = df[f'ET_PET_ratio_mean__{L}'].values
    for a_, b_ in zip(P[:-1], P[1:]):
        f[f'green_{b_}'] = nd(b_) - nd(a_)
    f['late_sow_idx'] = nd('oct') - nd(L)
    return pd.DataFrame(f, index=df.index)


def sat_feats(df, cutoff='jan15'):
    """S2 indices, S1 SAR and Dynamic World, plus within-district spread terms.

    Column CHOICE depends only on names, never on the values in `df`. A builder that
    filtered on coverage or variance would emit a different column set for the train
    and test halves of a fold, which both crashes the join and leaks fold membership
    into the feature definition. Coverage and variance are screened later, per fold,
    in fold_fit -- where they can be judged on train data alone.
    """
    P = PERIODS[:PERIODS.index(cutoff) + 1]
    L = P[-1]
    keep = KEEP_S2 + KEEP_S1 + KEEP_DW
    f = {}
    for c in df.columns:
        if '__' not in c:
            continue
        base, per = c.rsplit('__', 1)
        if per != L or not base.startswith(keep):
            continue
        if not base.endswith(('_mean', '_p90', '_p10', '_stdDev')):
            continue
        f[f'{base}__{L}'] = df[c].values
    # spread: how uneven the crop is inside the polygon, which a mean discards
    for b in SPREAD_OF:
        hi, lo = f'{b}_p90__{L}', f'{b}_p10__{L}'
        if hi in df and lo in df:
            f[f'{b}_spread'] = df[hi].values - df[lo].values
    # growth increment on the strongest S2 index, if an earlier window exists
    if len(P) >= 2:
        prev = P[-2]
        for b in ('s2_NDVI_mean', 's2_NDRE_mean'):
            a, c2 = f'{b}__{prev}', f'{b}__{L}'
            if a in df and c2 in df:
                f[f'{b}_delta'] = df[c2].values - df[a].values
    return pd.DataFrame(f, index=df.index)


def combine(*builders):
    def f(df, cutoff='jan15'):
        return pd.concat([b(df, cutoff) for b in builders], axis=1)
    return f


# --------------------------------------------------------------- fold machinery

def fold_fit(tr, te, builder, topk, static=('irr_frac_lag',)):
    """One LOYO fold. Trend, detrending, SELECTION and scaling all fitted on train.

    Selection inside the fold is the point: with p>n, picking columns on the full
    panel would leak the test season into the feature set and invent skill.
    """
    trend = Trend().fit(tr.district, tr.t, tr.yield_t_ha)
    ytr = tr.yield_t_ha.values - trend.predict(tr.district, tr.t)

    Ftr, Fte = builder(tr), builder(te)
    # Usability is judged on TRAIN only. A test column that is all-NaN would still be
    # unusable, so it is dropped too -- but on the column's own emptiness, never on
    # its values, which would let the test season pick its own features.
    cols = [c for c in Ftr.columns
            if Ftr[c].notna().all() and Ftr[c].std() > 1e-9 and Fte[c].notna().any()]
    if not cols:
        raise ValueError('no usable feature columns in this fold')
    Ftr, Fte = Ftr[cols].copy(), Fte[cols].copy()
    # any residual test gaps -> train mean (0 after detrending), not an imputed value
    Fte = Fte.fillna(Ftr.mean())

    # per-district detrending of every predictor, train-fitted (notebook's prepare)
    for c in cols:
        ft = Trend().fit(tr.district, tr.t, Ftr[c].values)
        Ftr[c] = Ftr[c].values - ft.predict(tr.district, tr.t)
        Fte[c] = Fte[c].values - ft.predict(te.district, te.t)

    # univariate screen on TRAIN only, then ridge on the survivors
    if topk and len(cols) > topk:
        r = np.array([abs(np.corrcoef(Ftr[c].values, ytr)[0, 1]) if Ftr[c].std() > 1e-9 else 0
                      for c in cols])
        cols = [c for _, c in sorted(zip(-np.nan_to_num(r), cols))[:topk]]
        Ftr, Fte = Ftr[cols], Fte[cols]

    m = make_pipeline(StandardScaler(), Ridge(alpha=30.0)).fit(Ftr.values, ytr)
    return trend.predict(te.district, te.t), m.predict(Fte.values), cols


def run_arm(panel, builder, topk, label):
    rows, chosen = [], []
    for s in sorted(panel.season.unique()):
        tr, te = panel[panel.season != s], panel[panel.season == s]
        if len(te) < 5 or tr.season.nunique() < 3:
            continue
        trend_te, pred, cols = fold_fit(tr, te, builder, topk)
        chosen += cols
        rows.append(pd.DataFrame({
            'district': te.district.values, 'season': s,
            'yield_t_ha': te.yield_t_ha.values, 'area_ha': te.area_ha.values,
            'Trend': trend_te, label: trend_te + pred}))
    return pd.concat(rows, ignore_index=True), pd.Series(chosen).value_counts()


# ------------------------------------------------------------------- self-check

def demo():
    """Planted signal: a column that truly drives yield must be selected and must
    beat a panel of pure-noise columns. Guards the in-fold selection path."""
    rng = np.random.default_rng(0)
    seasons = [f'{2017 + i}-{2018 + i}' for i in range(8)]
    dists = [f'd{i}' for i in range(20)]
    rows = []
    for si, s in enumerate(seasons):
        for d in dists:
            sig = rng.normal()
            rows.append({'district': d, 'season': s, 't': si, 'area_ha': 50_000,
                         'yield_t_ha': 3.0 + 0.4 * sig + rng.normal(0, 0.15),
                         'good__jan15': sig, **{f'junk{j}__jan15': rng.normal() for j in range(40)}})
    p = pd.DataFrame(rows)
    bld = lambda df, cutoff='jan15': df[[c for c in df.columns if c.endswith('__jan15')]].copy()

    res, picks = run_arm(p, bld, topk=5, label='M')
    assert 'good__jan15' in picks.index and picks['good__jan15'] >= len(seasons) - 1, picks.head()
    sc = score_scales(res, 'M')
    assert sc['R2_district'] > 0.5, sc['R2_district']

    # and with the signal column removed, skill must collapse
    bld2 = lambda df, cutoff='jan15': df[[c for c in df.columns
                                          if c.endswith('__jan15') and not c.startswith('good')]].copy()
    res2, _ = run_arm(p, bld2, topk=5, label='M')
    assert score_scales(res2, 'M')['R2_district'] < 0.15, score_scales(res2, 'M')['R2_district']
    print(f'demo OK  (planted column selected in {picks["good__jan15"]}/{len(seasons)} folds; '
          f'R2 {sc["R2_district"]:+.3f} with it, {score_scales(res2, "M")["R2_district"]:+.3f} without)')


# ------------------------------------------------------------------------ main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--topk', type=int, default=12,
                    help='features kept by the in-fold screen (0 = keep all)')
    ap.add_argument('--no-plot', action='store_true')
    a = ap.parse_args()

    long_panel, short_panel = build_panel()
    sat_cols = sum(1 for c in short_panel.columns if c.startswith(('s2_', 's1', 'dw_')))
    print('=' * 78)
    print('PANELS')
    print('=' * 78)
    print(f'  MODIS+ET  : {len(long_panel):>4} rows, {long_panel.season.nunique():>2} seasons  '
          f'({min(long_panel.season)} .. {max(long_panel.season)})')
    print(f'  + S2/S1/DW: {len(short_panel):>4} rows, {short_panel.season.nunique():>2} seasons  '
          f'({min(short_panel.season)} .. {max(short_panel.season)})   {sat_cols} sat columns')
    print(f'\n  The S2 arm is scored on the overlap only. Six seasons is the binding')
    print(f'  constraint on everything below, not the model.')

    n_sat = sat_feats(short_panel).shape[1]
    n_mod = modis_feats(short_panel).shape[1]
    print(f'\n  engineered: {n_mod} MODIS/ET + {n_sat} sat = {n_mod + n_sat} candidate features')
    print(f'  in-fold screen keeps top {a.topk} by |corr| with the train anomaly')

    arms = [('MODIS only', modis_feats), ('sat only', sat_feats),
            ('MODIS + sat', combine(modis_feats, sat_feats))]
    results, picks = {}, {}
    for label, bld in arms:
        res, p = run_arm(short_panel, bld, a.topk, label)
        results[label], picks[label] = res, p

    merged = results['MODIS only'][['district', 'season', 'yield_t_ha', 'area_ha', 'Trend']].copy()
    for label in results:
        merged = merged.merge(results[label][['district', 'season', label]],
                              on=['district', 'season'], how='inner')

    audit = variance_audit(merged)
    table = pd.DataFrame([score_scales(merged, label) for label, _ in arms])

    print()
    print('=' * 78)
    print(f'PAIRED COMPARISON on the SAME {merged.season.nunique()} seasons (n={len(merged)})')
    print('=' * 78)
    print(f'  district R2 ceiling on this subset: ~{audit["ceiling_R2_district"]:.2f}')
    show = table.rename(columns={'R2_district': 'R2 dist', 'R2_weighted': 'R2 wtd',
                                 'R2_state': 'R2 STATE', 'RMSE_district': 'RMSE dist',
                                 'RMSE_state': 'RMSE state', 'rRMSE_state_%': 'rRMSE st%'})
    print(show.to_string(index=False, float_format=lambda v: f'{v:+.4f}'))

    base = table[table.model == 'MODIS only'].iloc[0]
    both = table[table.model == 'MODIS + sat'].iloc[0]
    print()
    print(f'  adding 217 sat columns moves district R2 by {both.R2_district - base.R2_district:+.4f}')
    print(f'                                   state R2 by {both.R2_state - base.R2_state:+.4f}')

    print()
    print('=' * 78)
    print('MOST-SELECTED SAT FEATURES (folds chosen / folds run)')
    print('=' * 78)
    nf = merged.season.nunique()
    top = picks['MODIS + sat'].head(14)
    for k, v in top.items():
        tag = 'sat' if k.startswith(('s2_', 's1', 'dw_')) else 'modis'
        print(f'  {v:>2}/{nf}  [{tag:<5}] {k}')

    table.to_csv('outputs/feature_arm.csv', index=False)
    merged.to_csv('outputs/feature_arm_preds.csv', index=False)
    picks['MODIS + sat'].rename('folds_selected').to_csv('outputs/feature_arm_picks.csv')
    print('\nsaved -> outputs/feature_arm.csv, outputs/feature_arm_preds.csv, '
          'outputs/feature_arm_picks.csv')

    if not a.no_plot:
        plot(table, audit, 'outputs/29_feature_arm.png')


def plot(table, audit, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.6))
    yv = np.arange(len(table))
    for off, col, lab, c in [(-0.22, 'R2_district', 'district', '#9aa5b1'),
                             (0.0, 'R2_weighted', 'area-weighted', '#5b8def'),
                             (0.22, 'R2_state', 'STATE', '#1f6f3f')]:
        ax1.barh(yv + off, table[col], height=0.21, label=lab, color=c)
    ax1.axvline(0, color='k', lw=0.8)
    ax1.axvline(audit['ceiling_R2_district'], color='crimson', ls='--', lw=1.2,
                label=f'district ceiling ({audit["ceiling_R2_district"]:.2f})')
    ax1.set_yticks(yv, table.model)
    ax1.set_xlabel('anomaly $R^2$')
    ax1.set_title('Feature arms, paired on the same seasons')
    ax1.legend(fontsize=8)
    ax1.grid(axis='x', alpha=0.3)

    ax2.bar(table.model, table['rRMSE_state_%'], color='#1f6f3f', width=0.55)
    ax2.set_ylabel('state rRMSE (%)')
    ax2.set_title('State-level error (lower is better)')
    ax2.tick_params(axis='x', labelsize=9)
    ax2.grid(axis='y', alpha=0.3)

    fig.tight_layout()
    fig.savefig(path, dpi=140)
    print(f'saved -> {path}')


if __name__ == '__main__':
    demo() if '--demo' in sys.argv else main()
