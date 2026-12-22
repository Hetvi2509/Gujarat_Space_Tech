"""Three-way A/B: does a rabi-specific cropland mask improve yield prediction?

Runs the notebook's real pipeline once per mask, changing ONLY which feature
directory the MODIS/ET tables are read from. Same 471 rows, same 24 features,
same Ridge, same 18 LOYO folds, same Trend. Any difference is the mask.

Usage: python ab_masks.py [--models Ridge]
"""
import argparse, io, json, os, re, sys, warnings
warnings.filterwarnings('ignore')
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
sys.stderr.reconfigure(encoding='utf-8', errors='replace')
import matplotlib; matplotlib.use('Agg')
import numpy as np, pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument('--models', default='Ridge')
ap.add_argument('--upto', type=int, default=37)
a = ap.parse_args()
MODELS = [m.strip() for m in a.models.split(',')]

ARMS = {'ESA lc_40 (current)': ('features_modis', 'features_et'),
        'NRSC rabi3':          ('features_modis_rabi3', 'features_et_rabi3'),
        'NRSC rabi3+5':        ('features_modis_rabi35', 'features_et_rabi35')}

NB = json.load(io.open('notebooks/wheat_yield_forecast_gujarat.ipynb', encoding='utf-8'))
CELLS = [(i, ''.join(c['source'])) for i, c in enumerate(NB['cells'])
         if c['cell_type'] == 'code' and i <= a.upto]


def run_arm(modis_dir, et_dir):
    """Execute notebook cells 0..upto with the feature dirs swapped, return LOYO metrics."""
    os.chdir('notebooks')
    ns = {'__name__': '__main__', 'display': lambda *x, **k: None,
          'get_ipython': lambda: None}
    # Match whichever directory the loader currently names: the notebook's own
    # default is edited between experiments, so a hardcoded 'features_modis'
    # target silently matches nothing and every arm then loads the SAME
    # features -- the A/B would compare a mask with itself and look plausible.
    MOD = re.compile(r"load_periodic\(\s*'features_modis[A-Za-z0-9_]*'\s*,\s*'modis'\s*\)")
    ET  = re.compile(r"load_periodic\(\s*'features_et[A-Za-z0-9_]*'\s*,\s*'et'\s*\)")
    hits = [0, 0]
    try:
        for i, src in CELLS:
            s, n1 = MOD.subn(f"load_periodic('{modis_dir}', 'modis')", src)
            s, n2 = ET.subn(f"load_periodic('{et_dir}', 'et')", s)
            hits[0] += n1; hits[1] += n2
            exec(compile(s, f'<cell {i}>', 'exec'), ns)
    finally:
        os.chdir('..')
    if hits != [1, 1]:
        raise RuntimeError(
            f'loader substitution hit {hits[0]} modis / {hits[1]} et site(s) for '
            f'{modis_dir!r}; expected exactly 1 each -- the arm would not be '
            'testing the mask it claims to test')

    data, seasons = ns['data'], ns['seasons_sorted']
    lo = pd.concat([ns['evaluate_split'](data[data.season != s], data[data.season == s],
                                         models=MODELS)
                    for s in seasons], ignore_index=True)
    return ns['metrics'](lo, MODELS + ['Trend']), len(lo), lo


out, keep = [], {}
for label, (md, ed) in ARMS.items():
    m, n, lo = run_arm(md, ed)
    keep[label] = lo
    r2c = [c for c in m.columns if 'anomaly' in c][0]
    for mod in MODELS:
        out.append({'mask': label, 'model': mod, 'n': n,
                    'RMSE': m.loc[mod, 'RMSE (t/ha)'],
                    'rRMSE_%': m.loc[mod, 'rRMSE (%)'],
                    'MAPE_%': m.loc[mod, 'MAPE (%)'],
                    'R2_anom': m.loc[mod, r2c],
                    'trend_RMSE': m.loc['Trend', 'RMSE (t/ha)']})
    print(f'  done: {label}', flush=True)

d = pd.DataFrame(out)
base = d[d['mask'] == 'ESA lc_40 (current)'].set_index('model')
d['dRMSE_%'] = [100 * (r.RMSE / base.loc[r.model, 'RMSE'] - 1) for r in d.itertuples()]
d['dR2'] = [r.R2_anom - base.loc[r.model, 'R2_anom'] for r in d.itertuples()]

print('\n' + '=' * 78)
print('THREE-WAY MASK A/B  (LOYO, 18 seasons)')
print('=' * 78)
print(d.round(4).to_string(index=False))
os.makedirs('outputs', exist_ok=True)
d.to_csv('outputs/ab_masks.csv', index=False)
print('\nsaved -> outputs/ab_masks.csv')
