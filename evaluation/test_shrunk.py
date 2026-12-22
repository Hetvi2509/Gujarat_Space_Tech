"""LOYO test: does the shrunk per-district trend beat the pooled one?

Runs the notebook's real pipeline twice, swapping only the Trend class. Trend is
refit inside each fold, so the slope never sees the held-out season.
"""
import io, json, os, sys, warnings
warnings.filterwarnings('ignore')
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
sys.stderr.reconfigure(encoding='utf-8', errors='replace')
import matplotlib; matplotlib.use('Agg')
import numpy as np, pandas as pd

nb = json.load(io.open('notebooks/wheat_yield_forecast_gujarat.ipynb', encoding='utf-8'))
os.chdir('notebooks')
ns = {'__name__': '__main__', 'display': lambda *a, **k: None, 'get_ipython': lambda: None}
for i, c in enumerate(nb['cells']):
    if c['cell_type'] == 'code' and i <= 37:
        exec(compile(''.join(c['source']), f'<cell {i}>', 'exec'), ns)
os.chdir('..')
print('notebook setup OK')

sys.path.insert(0, '.')
from trend_shrunk import TrendShrunk

data, seasons_sorted = ns['data'], ns['seasons_sorted']
evaluate_split, metrics = ns['evaluate_split'], ns['metrics']
PooledTrend = ns['Trend']
MODELS = ['Ridge', 'LightGBM', 'TabPFN']


def run(trend_cls, label):
    ns['Trend'] = trend_cls
    lo = pd.concat([evaluate_split(data[data.season != s], data[data.season == s], models=MODELS)
                    for s in seasons_sorted], ignore_index=True)
    m = metrics(lo, MODELS + ['Ensemble', 'Trend', 'Persistence'])
    print(f'\n=== {label} ===')
    print(m.round(4).to_string())
    return lo, m


lo_a, m_a = run(PooledTrend, 'POOLED slope (notebook as-is)')
lo_b, m_b = run(TrendShrunk, 'SHRUNK per-district slopes')
ns['Trend'] = PooledTrend

r2c = [c for c in m_a.columns if 'anomaly' in c][0]
print('\n' + '=' * 62)
print('CHANGE (shrunk - pooled)')
print('=' * 62)
cmp = pd.DataFrame({'RMSE_pooled': m_a['RMSE (t/ha)'], 'RMSE_shrunk': m_b['RMSE (t/ha)'],
                    'dRMSE_%': 100 * (m_b['RMSE (t/ha)'] / m_a['RMSE (t/ha)'] - 1),
                    'R2a_pooled': m_a[r2c], 'R2a_shrunk': m_b[r2c]})
print(cmp.round(4).to_string())

# the trend baseline itself is what the shrinkage changes most directly
print(f"\nTrend-only RMSE: {m_a.loc['Trend','RMSE (t/ha)']:.4f} -> "
      f"{m_b.loc['Trend','RMSE (t/ha)']:.4f}")
lo_b.to_csv('outputs/loyo_shrunk.csv', index=False)
print('saved -> outputs/loyo_shrunk.csv')
