"""Notebook cell: all-India pretraining wired into the existing prepare()/engineer().

Paste as a new cell AFTER the LOYO cell (the one that builds `loyo`). It reuses
evaluate_split / prepare / engineer / metrics unchanged - the only new idea is that
the TRAINING rows are extended with other states, while the TEST rows stay Gujarat.

Needs:
  data/yield_india/wheat_india_district_yield_harmonised.csv   (download_des_apy.py + harmonise_india_names.py)
  data/features_wheatbelt/wb_district_<season>_<period>.csv    (download_wheatbelt.py)
"""
import re
from pathlib import Path
import numpy as np, pandas as pd

BELT_FEAT = Path('data/features_wheatbelt')
BELT_LAB = Path('data/yield_india/wheat_india_district_yield_harmonised.csv')


def load_belt(engineer_cols, static_src, min_area=1000):
    """Build a belt panel with the SAME columns the Gujarat panel has.

    static_src: the notebook's `static` frame (soil/terrain/landcover + w), used to
    supply STATIC_COLS. Belt districts have no such layers downloaded, so each belt
    district is given the belt-wide median - the static columns then carry no
    district information for belt rows and cannot leak Gujarat levels. The per-district
    intercept in Trend() is what actually separates districts.
    """
    frames = []
    for f in sorted(BELT_FEAT.glob('wb_district_*.csv')):
        m = re.search(r'_(\d{4}-\d{4})_([a-z0-9]+)\.csv$', f.name)
        if m:
            d = pd.read_csv(f)
            d['season'], d['period'] = m.group(1), m.group(2)
            frames.append(d)
    if not frames:
        raise FileNotFoundError(f'no belt features in {BELT_FEAT} - run download_wheatbelt.py first')
    long = pd.concat(frames, ignore_index=True)
    # Three district names occur in two states each (Aurangabad: Bihar + Maharashtra;
    # Hamirpur: HP + UP; Pratapgarh: Rajasthan + UP). Joining on the name alone would
    # pair one state's yield with another's NDVI, so the join carries `state` too and
    # the feature table is keyed by shapeID, unique across all 335 polygons.
    import geopandas as gpd
    bnd = gpd.read_file('data/boundaries/wheatbelt_districts.geojson')[['shapeID', 'shapeName', 'state']]
    wide = (long.drop(columns=[c for c in ('shapeName', 'state') if c in long])
                .melt(id_vars=['shapeID', 'season', 'period'])
                .assign(key=lambda d: d.variable + '__' + d.period)
                .pivot_table(index=['shapeID', 'season'], columns='key', values='value')
                .reset_index().rename_axis(columns=None)
                .merge(bnd, on='shapeID', how='left')
                .rename(columns={'shapeName': 'district'}))

    lab = pd.read_csv(BELT_LAB)
    lab = lab[lab.state != 'Gujarat']                      # Gujarat stays the target domain
    p = wide.merge(lab, on=['district', 'season', 'state'], how='inner')
    assert not p.duplicated(['shapeID', 'season']).any(), 'feature/label join fanned out'
    p = p[p.area_ha >= min_area].sort_values(['district', 'season']).reset_index(drop=True)
    p['t'] = p.season.str[:4].astype(int) - 2005

    # irrigation is unavailable for belt districts: use the belt median, constant per row
    p['irr_frac_lag'] = np.nan
    for c in [c for c in engineer_cols if c in static_src.columns]:
        p[c] = static_src[c].median()
    p['irr_frac_lag'] = p.irr_frac_lag.fillna(static_src.get('irr_frac_lag', pd.Series([0.5])).median()
                                              if 'irr_frac_lag' in static_src else 0.5)
    return p


def detrend_per_state(belt, Trend):
    """Re-level each state against ITSELF before pooling.

    prepare() fits ONE pooled within-district slope. Punjab and UP improved far
    faster than Gujarat (pooled slope 0.064 vs Gujarat's 0.029 t/ha/yr), which
    shifts Gujarat's district intercepts by up to 0.45 t/ha - bigger than the
    error we are trying to reduce. So each state is detrended on its own trend and
    only the ANOMALY is shared; the yield handed to prepare() is Gujarat-levelled.
    """
    out = []
    for _, g in belt.groupby('state'):
        t = Trend().fit(g.district, g.t, g.yield_t_ha)
        g = g.copy()
        g['yield_t_ha'] = g.yield_t_ha.values - t.predict(g.district, g.t)   # anomaly
        out.append(g)
    return pd.concat(out, ignore_index=True)


def evaluate_split_transfer(tr, te, belt, evaluate_split, weight=None, Trend=None, **kw):
    """Gujarat test rows, training rows extended with the belt.

    The held-out SEASON is removed from the belt too: one weather shock hits every
    state at once, so leaving it in would leak the answer across the border.
    Pass Trend=Trend to re-level the belt onto Gujarat's scale (strongly recommended).
    """
    if Trend is not None:
        belt = detrend_per_state(belt, Trend)
        gj_mean = tr.groupby('district').yield_t_ha.mean().mean()
        belt = belt.assign(yield_t_ha=belt.yield_t_ha + gj_mean)   # put anomalies on Gujarat's level
    belt_tr = belt[~belt.season.isin(set(te.season))]
    cols = [c for c in tr.columns if c in belt_tr.columns]
    pooled = pd.concat([tr, belt_tr[cols]], ignore_index=True)
    if weight:    # duplicate Gujarat rows so they count `weight` times
        pooled = pd.concat([pooled] + [tr] * (weight - 1), ignore_index=True)
    return evaluate_split(pooled, te, **kw)


def demo():
    """Self-check: the pooling helper must extend training rows, never test rows,
    and must drop the held-out season from the belt."""
    mk = lambda st, ds, ss: pd.DataFrame([{'state': st, 'district': d, 'season': s,
                                           'yield_t_ha': 3.0, 'area_ha': 5000.0, 't': int(s[:4]) - 2005}
                                          for d in ds for s in ss])
    seasons = [f'{y}-{y+1}' for y in range(2005, 2010)]
    gj, belt = mk('Gujarat', ['A', 'B'], seasons), mk('Punjab', ['P', 'Q', 'R'], seasons)
    seen = {}
    def fake_eval(tr, te, **kw):
        seen['tr'], seen['te'] = tr, te
        return te[['district', 'season']].assign(Trend=3.0)
    te = gj[gj.season == '2007-2008']
    tr = gj[gj.season != '2007-2008']
    evaluate_split_transfer(tr, te, belt, fake_eval)
    assert len(seen['te']) == len(te), 'test rows must stay Gujarat-only'
    assert set(seen['te'].district) <= {'A', 'B'}, 'belt districts leaked into test'
    assert '2007-2008' not in set(seen['tr'].season), 'held-out season leaked via the belt'
    assert len(seen['tr']) == len(tr) + len(belt[belt.season != '2007-2008']), 'belt rows not added'
    w = evaluate_split_transfer(tr, te, belt, fake_eval, weight=3)
    assert len(seen['tr']) == 3 * len(tr) + len(belt[belt.season != '2007-2008']), 'weighting wrong'
    assert len(w) == len(te)

    # re-levelling must not change row counts, and must centre the belt on Gujarat
    class T:
        def fit(s_, d, t, y):
            s_.m = pd.Series(y).groupby(np.asarray(d)).mean(); s_.a0 = float(np.mean(y)); return s_
        def predict(s_, d, t):
            return s_.m.reindex(np.asarray(d)).fillna(s_.a0).values
    hi = belt.assign(yield_t_ha=belt.yield_t_ha + 2.0)       # a much higher-yielding "state"
    evaluate_split_transfer(tr, te, hi, fake_eval, Trend=T)
    added = seen['tr'][seen['tr'].district.isin(['P', 'Q', 'R'])]
    assert len(added) == len(hi[hi.season != '2007-2008']), 're-levelling dropped rows'
    assert abs(added.yield_t_ha.mean() - tr.yield_t_ha.mean()) < 0.5, \
        f'belt not re-levelled onto Gujarat ({added.yield_t_ha.mean():.2f} vs {tr.yield_t_ha.mean():.2f})'
    # duplicate district names must not cross-join between states
    amb = pd.DataFrame([{'district': 'Aurangabad', 'state': st, 'season': '2005-2006', 'ndvi': i}
                        for i, st in enumerate(['Bihar', 'Maharashtra'])])
    lab2 = amb[['district', 'state', 'season']].assign(y=[2.0, 1.4])
    ok = amb.merge(lab2, on=['district', 'season', 'state'])
    bad = amb.merge(lab2, on=['district', 'season'])
    assert len(ok) == 2 and len(bad) == 4, 'state is required to disambiguate district names'

    print('demo OK: train', len(tr), '->', len(seen['tr']), '| test unchanged at', len(seen['te']))


if __name__ == '__main__':
    demo()
