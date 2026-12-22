"""Pretrain on the all-India wheat belt, fine-tune on Gujarat.

Why this and not "more features": with 18 seasons x 33 districts the binding constraint is
ROWS, not columns (Nature 2026 India-wheat benchmark; Buechi 2025 showed regional pretrain +
local fine-tune beats local-only by 0.05-0.12 R2 and needs far less local data).

Two transfer modes, both honest under leave-one-year-out:
  'pool'   - fit one model on wheat-belt + Gujarat rows, Gujarat rows weighted up.
  'resid'  - fit on wheat-belt only, then fit a Gujarat model on its residuals (classic fine-tune).

Both reuse the notebook's prepare(): district intercepts mean pooling adds rows
WITHOUT mixing district yield levels. The held-out SEASON is dropped from the
pretraining pool too, otherwise the weather shock leaks across states.
"""
import numpy as np, pandas as pd
from sklearn.linear_model import Ridge


def pool_fit(model_fn, prep_fn, tr_g, te_g, belt, weight=3.0, mode='pool'):
    """tr_g/te_g: Gujarat train/test rows. belt: wheat-belt rows, SAME columns as tr_g."""
    season_out = set(te_g.season.unique())
    belt_tr = belt[~belt.season.isin(season_out)]          # no cross-state season leakage
    if mode == 'pool':
        tr = pd.concat([belt_tr, tr_g], ignore_index=True)
        w = np.r_[np.ones(len(belt_tr)), np.full(len(tr_g), weight)]
        d = prep_fn(tr, te_g)
        m = model_fn()
        try:
            m.fit(d['Xtr'], d['ytr'], sample_weight=w)
        except TypeError:
            m.fit(d['Xtr'], d['ytr'])                       # learner without sample_weight
        return m.predict(d['Xte']) + d['trend_te']
    # residual fine-tune
    db = prep_fn(belt_tr, tr_g)
    base = model_fn().fit(db['Xtr'], db['ytr'])
    dg = prep_fn(tr_g, te_g)
    resid = dg['ytr'] - base.predict(dg['Xtr'])
    head = model_fn().fit(dg['Xtr'], resid)
    return base.predict(dg['Xte']) + head.predict(dg['Xte']) + dg['trend_te']


def loyo_transfer(data, belt, prep_fn, model_fn=lambda: Ridge(alpha=10.0), mode='pool', weight=3.0):
    """Leave-one-year-out over Gujarat seasons; returns per-row predictions."""
    out = []
    for s in sorted(data.season.unique()):
        tr, te = data[data.season != s], data[data.season == s]
        p = pool_fit(model_fn, prep_fn, tr, te, belt, weight, mode)
        out.append(pd.DataFrame({'district': te.district.values, 'season': s,
                                 'y': te.yield_t_ha.values, 'pred': p}))
    return pd.concat(out, ignore_index=True)


def skill(df, trend_pred):
    """RMSE and anomaly R2 against the trend baseline - the metrics the notebook reports."""
    e = df.pred - df.y
    rmse = float(np.sqrt((e ** 2).mean()))
    anom = df.y - trend_pred
    r2 = 1 - (e ** 2).sum() / ((anom - anom.mean()) ** 2).sum()
    return {'rmse': rmse, 'rrmse_%': 100 * rmse / df.y.mean(), 'anomaly_r2': float(r2)}


def demo():
    """Self-check: pooling extra rows must not corrupt a known signal."""
    rng = np.random.default_rng(0)
    mk = lambda n, dists, off: pd.DataFrame({
        'district': rng.choice(dists, n), 'season': rng.choice([f'{y}-{y+1}' for y in range(2005, 2023)], n),
        'x': rng.normal(size=n)}).assign(yield_t_ha=lambda d: 2 + off + 0.8 * d.x + rng.normal(0, .2, len(d)))
    g, b = mk(200, list('ABC'), 0), mk(2000, list('DEFGH'), 1.5)
    def prep(tr, te):
        # mirrors the notebook's Trend(): PER-DISTRICT intercepts, so pooling districts
        # with different yield levels cannot shift Gujarat's level.
        mu = tr.groupby('district').yield_t_ha.mean()
        tr_lvl = tr.district.map(mu).values
        te_lvl = te.district.map(mu).fillna(mu.mean()).values
        return dict(Xtr=tr[['x']], ytr=tr.yield_t_ha.values - tr_lvl, Xte=te[['x']],
                    trend_tr=tr_lvl, trend_te=te_lvl)
    tr, te = g[g.season != '2010-2011'], g[g.season == '2010-2011']
    solo = pool_fit(lambda: Ridge(alpha=1.0), prep, tr, te, b.iloc[:0], mode='pool')
    pooled = pool_fit(lambda: Ridge(alpha=1.0), prep, tr, te, b, mode='pool')
    r = lambda p: np.sqrt(((p - te.yield_t_ha.values) ** 2).mean())
    assert r(pooled) < r(solo) * 1.25, f'pooling broke the fit: {r(solo):.3f} -> {r(pooled):.3f}'
    assert len(pooled) == len(te)
    resid = pool_fit(lambda: Ridge(alpha=1.0), prep, tr, te, b, mode='resid')
    assert len(resid) == len(te) and np.isfinite(resid).all()
    # season leakage guard: the held-out season must never enter the pretraining pool
    seen = []
    pool_fit(lambda: Ridge(alpha=1.0), lambda a, c: (seen.append(set(a.season)), prep(a, c))[1], tr, te, b)
    assert '2010-2011' not in seen[0], 'held-out season leaked into the pretraining pool'
    print(f'demo OK  solo RMSE {r(solo):.3f} | pooled RMSE {r(pooled):.3f} | resid RMSE {r(resid):.3f}')


if __name__ == '__main__':
    demo()
