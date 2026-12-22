"""Deep-learning arm: LSTM and 1D-CNN on the 4-step phenology sequence vs Ridge.

The one honest case for a sequence model here: NDVI/EVI/GPP/ET arrive as an ordered
4-step series (oct, nov, dec, jan15), and Ridge sees them only as flat columns. An
LSTM can in principle learn growth DYNAMICS -- the shape of the curve -- rather than
its levels.

Guards against the obvious failure mode (471 rows, ~50k params):
  - tiny networks (hidden 8-16), dropout, weight decay
  - early stopping on an inner validation split, never on the test fold
  - identical per-district detrending and scaling as the notebook, fitted on train only
  - 5 random seeds per fold, averaged: a single seed on this little data is noise

Usage: python dl_arm.py [--epochs 300] [--seeds 5]
"""
import argparse, io, json, os, sys, warnings
warnings.filterwarnings('ignore')
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
sys.stderr.reconfigure(encoding='utf-8', errors='replace')
import matplotlib; matplotlib.use('Agg')
import numpy as np, pandas as pd
import torch, torch.nn as nn

PERIODS = ['oct', 'nov', 'dec', 'jan15']
SEQ_VARS = ['mod_NDVI_mean', 'mod_EVI_mean', 'mod_GPP_sum_mean', 'ET_sum_mm_mean',
            'PET_sum_mm_mean', 'ET_PET_ratio_mean']


class LSTMReg(nn.Module):
    def __init__(self, nvar, nstat, hid=12, drop=0.3):
        super().__init__()
        self.lstm = nn.LSTM(nvar, hid, batch_first=True)
        self.drop = nn.Dropout(drop)
        self.head = nn.Sequential(nn.Linear(hid + nstat, 8), nn.ReLU(), nn.Linear(8, 1))

    def forward(self, x, s):
        o, _ = self.lstm(x)
        return self.head(torch.cat([self.drop(o[:, -1]), s], 1)).squeeze(-1)


class CNNReg(nn.Module):
    def __init__(self, nvar, nstat, ch=12, drop=0.3):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv1d(nvar, ch, 2), nn.ReLU(), nn.AdaptiveAvgPool1d(1))
        self.drop = nn.Dropout(drop)
        self.head = nn.Sequential(nn.Linear(ch + nstat, 8), nn.ReLU(), nn.Linear(8, 1))

    def forward(self, x, s):
        o = self.conv(x.transpose(1, 2)).squeeze(-1)
        return self.head(torch.cat([self.drop(o), s], 1)).squeeze(-1)


def build_seq(df, Trend, tr_ref, static_cols):
    """(n, 4, nvar) sequence tensor, detrended per district against tr_ref's trend."""
    cols = [[f'{v}__{p}' for p in PERIODS] for v in SEQ_VARS]
    X = np.stack([df[c].values for c in cols], axis=-1)          # (n, 4, nvar)
    return X


def detrend_seq(Xtr, tr, Xte, te, Trend):
    """Remove each district's own linear trend from every (step, var) channel."""
    out_tr, out_te = Xtr.copy(), Xte.copy()
    for s in range(Xtr.shape[1]):
        for v in range(Xtr.shape[2]):
            t = Trend().fit(tr.district, tr.t, Xtr[:, s, v])
            out_tr[:, s, v] = Xtr[:, s, v] - t.predict(tr.district, tr.t)
            out_te[:, s, v] = Xte[:, s, v] - t.predict(te.district, te.t)
    return out_tr, out_te


def fit_one(model_cls, Xtr, Str, ytr, Xte, Ste, seed, epochs, lr=5e-3, wd=1e-3):
    torch.manual_seed(seed); np.random.seed(seed)
    n = len(Xtr)
    idx = np.random.permutation(n)
    cut = max(int(0.8 * n), n - 60)
    tr_i, va_i = idx[:cut], idx[cut:]
    m = model_cls(Xtr.shape[2], Str.shape[1])
    opt = torch.optim.Adam(m.parameters(), lr=lr, weight_decay=wd)
    lossf = nn.MSELoss()
    Xt, St, yt = (torch.tensor(Xtr[tr_i], dtype=torch.float32),
                  torch.tensor(Str[tr_i], dtype=torch.float32),
                  torch.tensor(ytr[tr_i], dtype=torch.float32))
    Xv, Sv, yv = (torch.tensor(Xtr[va_i], dtype=torch.float32),
                  torch.tensor(Str[va_i], dtype=torch.float32),
                  torch.tensor(ytr[va_i], dtype=torch.float32))
    best, best_state, bad = np.inf, None, 0
    for e in range(epochs):
        m.train(); opt.zero_grad()
        loss = lossf(m(Xt, St), yt); loss.backward(); opt.step()
        if e % 5 == 0:
            m.eval()
            with torch.no_grad():
                v = lossf(m(Xv, Sv), yv).item()
            if v < best - 1e-5:
                best, best_state, bad = v, {k: t.clone() for k, t in m.state_dict().items()}, 0
            else:
                bad += 1
                if bad > 12: break
    if best_state: m.load_state_dict(best_state)
    m.eval()
    with torch.no_grad():
        return m(torch.tensor(Xte, dtype=torch.float32),
                 torch.tensor(Ste, dtype=torch.float32)).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--epochs', type=int, default=400)
    ap.add_argument('--seeds', type=int, default=5)
    a = ap.parse_args()

    nb = json.load(io.open('notebooks/wheat_yield_forecast_gujarat.ipynb', encoding='utf-8'))
    os.chdir('notebooks')
    ns = {'__name__': '__main__', 'display': lambda *x, **k: None, 'get_ipython': lambda: None}
    for i, c in enumerate(nb['cells']):
        if c['cell_type'] == 'code' and i <= 37:
            exec(compile(''.join(c['source']), f'<cell {i}>', 'exec'), ns)
    os.chdir('..')
    print('notebook setup OK')

    data, seasons = ns['data'], ns['seasons_sorted']
    Trend, prepare, STATIC = ns['Trend'], ns['prepare'], ns['STATIC']
    evaluate_split, metrics = ns['evaluate_split'], ns['metrics']

    rows = []
    for s in seasons:
        tr, te = data[data.season != s], data[data.season == s]
        c = prepare(tr, te)                        # notebook's own detrend + lag
        trend_te = c['trend_te']
        Xtr_raw = build_seq(tr, Trend, tr, STATIC)
        Xte_raw = build_seq(te, Trend, tr, STATIC)
        Xtr, Xte = detrend_seq(Xtr_raw, tr, Xte_raw, te, Trend)
        mu, sd = Xtr.mean((0, 1)), Xtr.std((0, 1)) + 1e-8
        Xtr, Xte = (Xtr - mu) / sd, (Xte - mu) / sd
        # static/lag block straight from prepare(), already detrended & train-fitted
        scols = [k for k in c['Xtr'].columns if k in STATIC or k == 'lag_anom']
        Str, Ste = c['Xtr'][scols].values, c['Xte'][scols].values
        smu, ssd = Str.mean(0), Str.std(0) + 1e-8
        Str, Ste = (Str - smu) / ssd, (Ste - smu) / ssd
        ytr = c['ytr']

        for name, cls in [('LSTM', LSTMReg), ('CNN1D', CNNReg)]:
            ps = [fit_one(cls, Xtr, Str, ytr, Xte, Ste, sd_, a.epochs)
                  for sd_ in range(a.seeds)]
            rows.append(pd.DataFrame({'district': te.district.values, 'season': s,
                                      'yield_t_ha': te.yield_t_ha.values,
                                      'Trend': trend_te, 'model': name,
                                      'pred': trend_te + np.mean(ps, axis=0)}))
        print(f'  fold {s} done', flush=True)

    dl = pd.concat(rows, ignore_index=True)
    base = pd.concat([evaluate_split(data[data.season != s], data[data.season == s],
                                     models=['Ridge']) for s in seasons], ignore_index=True)
    bm = metrics(base, ['Ridge', 'Trend'])
    r2c = [x for x in bm.columns if 'anomaly' in x][0]

    out = [{'model': 'Ridge (baseline)', 'RMSE': bm.loc['Ridge', 'RMSE (t/ha)'],
            'rRMSE_%': bm.loc['Ridge', 'rRMSE (%)'], 'R2_anom': bm.loc['Ridge', r2c]}]
    for name, g in dl.groupby('model'):
        y, p, t = g.yield_t_ha.values, g.pred.values, g.Trend.values
        rmse = float(np.sqrt(np.mean((y - p) ** 2)))
        ss = 1 - np.sum((y - t - (p - t)) ** 2) / np.sum((y - t - (y - t).mean()) ** 2)
        out.append({'model': name, 'RMSE': rmse, 'rRMSE_%': 100 * rmse / y.mean(),
                    'R2_anom': ss})
    out.append({'model': 'Trend (baseline)', 'RMSE': bm.loc['Trend', 'RMSE (t/ha)'],
                'rRMSE_%': bm.loc['Trend', 'rRMSE (%)'], 'R2_anom': 0.0})
    d = pd.DataFrame(out)
    print('\n' + '=' * 62)
    print(f'DEEP LEARNING ARM (LOYO, 18 folds, {a.seeds} seeds averaged)')
    print('=' * 62)
    print(d.round(4).to_string(index=False))
    d.to_csv('outputs/dl_arm.csv', index=False)
    print('\nsaved -> outputs/dl_arm.csv')


if __name__ == '__main__':
    main()
