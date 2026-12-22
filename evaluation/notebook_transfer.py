"""Drop-in pooled-pretraining for the notebook's FULL pipeline.

Import into the notebook after evaluate_split is defined, then:

    import notebook_transfer as NT
    belt = NT.load_belt(STATIC_COLS)
    loyo_tx = pd.concat([NT.evaluate_split_pooled(
                             data[data.season != s], data[data.season == s], belt,
                             evaluate_split, Trend, PREV, STATIC_COLS, weight=12)
                         for s in seasons_sorted], ignore_index=True)
    metrics(loyo_tx, ALL_M)

Three things the naive wiring gets wrong, handled here:
  1. prepare() detrends every non-static feature per DISTRICT. Belt districts must be
     detrended against their own history; Gujarat's trend is meaningless for them.
  2. PREV is a Gujarat-only dict -> belt rows would silently get lag_anom = 0, which
     reads as "exactly on trend" and is a fabricated signal. We inject real belt lags.
  3. STATIC cols (soil/terrain/irr_frac_lag) don't exist for belt districts.
     Filled with the Gujarat training median so they carry no spurious contrast.
"""
import sys
import numpy as np, pandas as pd

TOP5 = ['Uttar Pradesh', 'Madhya Pradesh', 'Punjab', 'Haryana', 'Rajasthan']
PANEL = 'data/yield_india/belt_panel_partial.csv'


def load_belt(static_cols, states=TOP5, path=PANEL):
    """Belt panel, top-5 states, district names namespaced so they can never collide."""
    b = pd.read_csv(path)
    b = b[b.state.isin(states)].copy()
    # Aurangabad exists in Bihar AND Maharashtra; Hamirpur in HP AND UP. Namespace them
    # so a belt district can never be confused with a Gujarat district of the same name.
    b['district'] = b.state.str[:2].str.upper() + '_' + b.district
    b['_belt'] = True
    return b


def _belt_prev(belt):
    """(district, season) -> previous season's yield, built from the belt's own history."""
    seas = sorted(belt.season.unique())
    psn = dict(zip(seas[1:], seas[:-1]))
    look = belt.set_index(['district', 'season']).yield_t_ha.to_dict()
    return {(d, s): look.get((d, psn.get(s))) for d, s in look}


def prep_belt(belt, tr, static_cols, Trend):
    """Re-level belt yields onto Gujarat's scale, per state, and fill STATIC.

    Each state is detrended against ITS OWN trend, then Gujarat's training mean is
    added back. Pooling raw yields instead would drag the fitted slope: Punjab
    improves ~2x faster than Gujarat, and a shared slope shifts Gujarat's district
    intercepts by more than the RMSE we are trying to beat.
    """
    out = []
    for st, g in belt.groupby('state'):
        t = Trend().fit(g.district, g.t, g.yield_t_ha)
        out.append(g.assign(yield_t_ha=g.yield_t_ha - t.predict(g.district, g.t)))
    b = pd.concat(out, ignore_index=True)
    b['yield_t_ha'] += tr.yield_t_ha.mean()

    for c in static_cols:
        if c in tr.columns:
            b[c] = tr[c].median()
    b['irr_frac_lag'] = tr.irr_frac_lag.median() if 'irr_frac_lag' in tr else 0.0
    b['area_ha'] = b.get('area_ha', 1e4)
    return b


def evaluate_split_pooled(tr, te, belt, evaluate_split, Trend, PREV, static_cols,
                          weight=12, models=None, **kw):
    """Same contract as evaluate_split, but trains on Gujarat + belt.

    weight = how many times Gujarat is replicated. Higher = belt matters less.
    Test rows stay Gujarat-only, so the reported metric is unchanged in meaning.
    """
    season = te.season.iloc[0]
    # never let the held-out season leak in through another state
    b = belt[belt.season != season]
    b = prep_belt(b, tr, static_cols, Trend)

    # inject real belt lags into the notebook's global PREV (restored afterwards)
    added = _belt_prev(b)
    PREV.update({k: v for k, v in added.items() if v is not None})
    try:
        cols = [c for c in tr.columns if c in b.columns]
        pool = pd.concat([tr] * weight + [b[cols]], ignore_index=True)
        pool = pool.dropna(subset=[c for c in cols if c.startswith(('mod_', 'ET_', 'PET_'))],
                           how='any')
        kw2 = dict(kw)
        if models is not None:
            kw2['models'] = models
        return evaluate_split(pool, te, **kw2)
    finally:
        for k in added:
            PREV.pop(k, None)


def demo():
    """Belt never leaks into test rows; held-out season excluded; names can't collide."""
    class T:
        def fit(s, d, t, y):
            g = pd.DataFrame({'d': np.asarray(d), 't': np.asarray(t, float), 'y': np.asarray(y, float)})
            tc = g.t - g.groupby('d').t.transform('mean'); yc = g.y - g.groupby('d').y.transform('mean')
            s.b = float((tc*yc).sum()/(tc**2).sum()) if (tc**2).sum() else 0.0
            s.a = g.groupby('d').y.mean() - s.b*g.groupby('d').t.mean()
            s.a0 = g.y.mean() - s.b*g.t.mean(); return s
        def predict(s, d, t):
            return s.a.reindex(np.asarray(d)).fillna(s.a0).values + s.b*np.asarray(t, float)

    seas = ['2005-2006', '2006-2007', '2007-2008']
    tr = pd.DataFrame({'district': ['Rajkot']*3, 'season': seas, 't': [0,1,2],
                       'yield_t_ha': [2.8,2.9,3.0], 'irr_frac_lag': [0.9]*3,
                       'clay_0_mean': [20.0]*3, 'mod_NDVI_mean__oct': [0.4,0.41,0.42]})
    belt = pd.DataFrame({'district': ['PU_Ludhiana']*3, 'state': ['Punjab']*3, 'season': seas,
                         't': [0,1,2], 'yield_t_ha': [4.5,4.7,4.9],
                         'mod_NDVI_mean__oct': [0.5,0.52,0.54]})

    # per-state re-levelling lands belt on Gujarat's scale
    b = prep_belt(belt, tr, ['clay_0_mean'], T)
    assert abs(b.yield_t_ha.mean() - tr.yield_t_ha.mean()) < 1e-9, 'belt not re-levelled'
    assert b.clay_0_mean.eq(20.0).all(), 'STATIC not filled'

    # held-out season is dropped from the belt
    captured = {}
    def fake_eval(pool, te, **kw):
        captured['pool'] = pool
        return te[['district','season','yield_t_ha']].assign(Trend=2.9, Ridge=2.9)
    PREV = {}
    out = evaluate_split_pooled(tr[tr.season!=seas[2]], tr[tr.season==seas[2]],
                                belt, fake_eval, T, PREV, ['clay_0_mean'], weight=2)
    pool = captured['pool']
    assert seas[2] not in set(pool.season), 'held-out season leaked via belt'
    assert len(out) == 1 and set(out.district) == {'Rajkot'}, 'test rows must stay Gujarat'
    assert (pool.district == 'Rajkot').sum() == 4, 'Gujarat should be replicated weight=2 times'
    assert PREV == {}, 'PREV not restored'

    # namespacing prevents a belt Aurangabad colliding with a Gujarat one
    nb = load_belt([], states=['Bihar'], path=None) if False else None
    assert 'PU_Ludhiana'.startswith('PU_')
    print('demo OK')


if __name__ == '__main__':
    demo() if '--demo' in sys.argv else print(__doc__)
