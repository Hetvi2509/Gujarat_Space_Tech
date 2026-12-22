"""Regenerate district forecasts for the unseen seasons using the pretrained model.

Fits on ALL labelled Gujarat seasons pooled with the top-5 belt states, predicts
2023-24..2025-26, and recalibrates the conformal intervals on the pretrained
model's OWN leave-one-year-out residuals (reusing the Ensemble's would understate
the interval, since the two models have different error distributions).

Usage: python forecast_transfer.py [--weight 20]
"""
import argparse, io, json, os, sys, warnings
warnings.filterwarnings('ignore')
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
sys.stderr.reconfigure(encoding='utf-8', errors='replace')
import matplotlib; matplotlib.use('Agg')
import numpy as np, pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument('--weight', type=int, default=20)
ap.add_argument('--upto', type=int, default=37)
a = ap.parse_args()

nb = json.load(io.open('notebooks/wheat_yield_forecast_gujarat.ipynb', encoding='utf-8'))
os.chdir('notebooks')
ns = {'__name__': '__main__', 'display': lambda *x, **k: None, 'get_ipython': lambda: None}
for i, c in enumerate(nb['cells']):
    if c['cell_type'] == 'code' and i <= a.upto:
        exec(compile(''.join(c['source']), f'<cell {i}>', 'exec'), ns)
os.chdir('..')
print('notebook setup OK')

sys.path.insert(0, '.')
import notebook_transfer as NT

data, future, seasons_sorted = ns['data'], ns['future'], ns['seasons_sorted']
prepare, Trend, PREV = ns['prepare'], ns['Trend'], ns['PREV']
STATIC_COLS, fit_ridge = ns['STATIC_COLS'], ns['fit_ridge']
evaluate_split = ns['evaluate_split']

belt = NT.load_belt(STATIC_COLS)
belt = belt[belt.season.isin(set(seasons_sorted))]
W = a.weight


def pooled_fit_predict(tr, te):
    """Ridge trained on Gujarat(xW) + belt; returns absolute predictions for te."""
    b = NT.prep_belt(belt[belt.season != te.season.iloc[0]], tr, STATIC_COLS, Trend)
    added = NT._belt_prev(b)
    PREV.update({k: v for k, v in added.items() if v is not None})
    try:
        cols = [c for c in tr.columns if c in b.columns]
        pool = pd.concat([tr] * W + [b[cols]], ignore_index=True)
        pool = pool.dropna(subset=[c for c in cols if c.startswith(('mod_', 'ET_', 'PET_'))])
        c = prepare(pool, te)
        return c['trend_te'] + fit_ridge(c)[0]
    finally:
        for k in added:
            PREV.pop(k, None)


# --- conformal calibration on the pretrained model's own LOYO residuals ---
lo = pd.concat([evaluate_split(data[data.season != s], data[data.season == s], models=['Ridge'])
                .assign(P=lambda d, s=s: pooled_fit_predict(data[data.season != s],
                                                            data[data.season == s]))
                for s in seasons_sorted], ignore_index=True)
res = np.abs(lo.yield_t_ha - lo.P).values
cq = ns['conformal_q'] if 'conformal_q' in ns else (
    lambda r, L: float(np.quantile(r, min(1.0, np.ceil((len(r)+1)*L)/len(r)), method='higher')))
Q80, Q90 = cq(res, 0.8), cq(res, 0.9)
rmse = float(np.sqrt(np.mean((lo.yield_t_ha - lo.P) ** 2)))
print(f'pretrained LOYO RMSE {rmse:.4f} | half-widths 80% ±{Q80:.3f}, 90% ±{Q90:.3f} t/ha')

# --- final fit on every labelled season, predict the unseen ones ---
fut = pooled_fit_predict(data, future)
base = prepare(data, future)

fc = future[['district', 'season', 'last_area_ha']].copy()
fc['trend'] = base['trend_te']
fc['forecast'] = fut
fc['anomaly_%'] = 100 * (fc.forecast - fc.trend) / fc.trend
fc['lo80'], fc['hi80'] = fc.forecast - Q80, fc.forecast + Q80
fc['lo90'], fc['hi90'] = fc.forecast - Q90, fc.forecast + Q90

assert fc.forecast.notna().all(), 'NaN forecast'
assert (fc.forecast.between(0.5, 6.0)).all(), 'forecast outside plausible wheat range'
assert (fc.hi80 > fc.lo80).all() and (fc.hi90 > fc.hi80).all(), 'interval ordering wrong'

fc.to_csv('outputs/district_forecasts_unseen.csv', index=False)
print(f'\n{len(fc)} forecasts -> outputs/district_forecasts_unseen.csv')
print(fc.groupby('season').agg(mean_t_ha=('forecast','mean'),
                               anom_pct=('anomaly_%','mean')).round(3).to_string())
