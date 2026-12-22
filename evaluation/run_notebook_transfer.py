"""Run the notebook's REAL pipeline, with and without belt pretraining.

Executes notebook cells 2..37 (setup through evaluate_split) in one namespace, so
prepare/engineer/Trend/PREV/STATIC are the notebook's own code -- not a replica.
Then runs LOYO twice and prints both metric tables.

Usage: python run_notebook_transfer.py [--weight 12] [--models Ridge]
"""
import argparse, io, json, os, sys, warnings
warnings.filterwarnings('ignore')
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
sys.stderr.reconfigure(encoding='utf-8', errors='replace')
import matplotlib
matplotlib.use('Agg')   # notebook cells call plt.show()

ap = argparse.ArgumentParser()
ap.add_argument('--weight', type=int, default=12)
ap.add_argument('--models', default='Ridge')
ap.add_argument('--upto', type=int, default=37)
a = ap.parse_args()

NB = 'notebooks/wheat_yield_forecast_gujarat.ipynb'
nb = json.load(io.open(NB, encoding='utf-8'))
os.chdir('notebooks')          # notebook uses relative paths

ns = {'__name__': '__main__', 'display': lambda *a, **k: None,
      'get_ipython': lambda: None}
for i, c in enumerate(nb['cells']):
    if c['cell_type'] != 'code' or i > a.upto:
        continue
    src = ''.join(c['source'])
    try:
        exec(compile(src, f'<cell {i}>', 'exec'), ns)
    except Exception as e:
        print(f'!! cell {i} failed: {type(e).__name__}: {e}')
        raise
os.chdir('..')
print('notebook setup OK')

import pandas as pd
sys.path.insert(0, '.')
import notebook_transfer as NT

data, seasons_sorted = ns['data'], ns['seasons_sorted']
evaluate_split, metrics, Trend = ns['evaluate_split'], ns['metrics'], ns['Trend']
PREV, STATIC_COLS = ns['PREV'], ns['STATIC_COLS']
models = [m.strip() for m in a.models.split(',')]

belt = NT.load_belt(STATIC_COLS)
belt = belt[belt.season.isin(set(seasons_sorted))]
print(f'data: {len(data)} rows, {data.season.nunique()} seasons | '
      f'belt: {len(belt)} rows, {belt.state.nunique()} states, {belt.season.nunique()} seasons')

base = pd.concat([evaluate_split(data[data.season != s], data[data.season == s], models=models)
                  for s in seasons_sorted], ignore_index=True)
tx = pd.concat([NT.evaluate_split_pooled(data[data.season != s], data[data.season == s], belt,
                                         evaluate_split, Trend, PREV, STATIC_COLS,
                                         weight=a.weight, models=models)
                for s in seasons_sorted], ignore_index=True)

cols = models + ['Trend', 'Persistence']
print(f'\n=== BASELINE (notebook as-is), {len(base)} preds ===')
print(metrics(base, cols).round(4).to_string())
print(f'\n=== + TOP-5 PRETRAIN (w={a.weight}), {len(tx)} preds ===')
print(metrics(tx, cols).round(4).to_string())

os.makedirs('outputs', exist_ok=True)
tx.to_csv(f'outputs/loyo_pretrain_w{a.weight}.csv', index=False)
print(f'\nsaved -> outputs/loyo_pretrain_w{a.weight}.csv')
