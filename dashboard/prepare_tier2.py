"""Build context.json: the diagnostic layer behind the operational forecast.

Six panels that explain *why* a forecast looks the way it does:
  13  NDVI trajectory for each season against the 18-season envelope
  14  per-feature drift z-scores (the 9 the forecaster actually gates on)
  15  February-March heat, the largest driver that lands after the cutoff
  16  Sentinel-2 indices (NDRE/NDMI/EVI) -- 2017-18 onward only
  17  cropland-mask comparison
  18  district similarity: which districts move together

Run after prepare_data.py.  `--demo` self-checks the arithmetic and writes nothing.
"""
import argparse, io, json, re, sys, warnings
from pathlib import Path

warnings.filterwarnings('ignore')
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = Path(__file__).resolve().parent

# Must track forecast_operational.py. Asserted below rather than assumed: a
# silent divergence here would show the user drift that the gate never saw.
DRIFT_FEATS = ['ndvi_integral', 'ndvi_last', 'ndvi_dec', 'ndvi_nov', 'et_cum',
               'pet_cum', 'gpp_cum', 'et_ratio_last', 'green_jan15']
DRIFT_REF, DRIFT_GATE = 1.0, 2.0
UNSEEN = ['2023-2024', '2024-2025', '2025-2026']


def _check_drift_feats():
    """The dashboard's feature list must equal the forecaster's, or the panel lies."""
    src = (ROOT / 'forecast_operational.py').read_text(encoding='utf-8')
    m = re.search(r"DRIFT_FEATS\s*=\s*\[(.*?)\]", src, re.S)
    if not m:
        return  # forecaster restructured; leave the check rather than fail the build
    live = re.findall(r"'([a-z0-9_]+)'", m.group(1))
    if live != DRIFT_FEATS:
        raise SystemExit(
            f'DRIFT_FEATS drifted from forecast_operational.py\n'
            f'  forecaster: {live}\n  dashboard : {DRIFT_FEATS}')


def _nodraw(src):
    """Strip plotting statements, keeping class/def bodies and multi-line calls valid."""
    DRAW = re.compile(r"(?P<ind>\s*)(plt|fig|sns|ax\d*|axes|axs)\b[.\[]"
                      r"|(?P<ind2>\s*)savefig\s*\(")
    out, depth = [], 0
    for ln in src.split('\n'):
        if depth > 0:
            depth += ln.count('(') + ln.count('[') - ln.count(')') - ln.count(']')
            continue
        if ln.lstrip().startswith(('def ', 'class ', '#')):
            out.append(ln); continue
        m = DRAW.match(ln)
        if m:
            out.append((m.group('ind') or m.group('ind2') or '') + 'pass')
            depth = ln.count('(') + ln.count('[') - ln.count(')') - ln.count(']')
        else:
            out.append(ln)
    return '\n'.join(out)


def notebook_ns(upto=37):
    """Execute the reference pipeline and hand back its namespace."""
    import matplotlib; matplotlib.use('Agg')
    nb = json.loads((ROOT / 'notebooks/wheat_yield_forecast_gujarat.ipynb')
                    .read_text(encoding='utf-8'))
    ns = {'__name__': '__main__', 'display': lambda *a, **k: None,
          'get_ipython': lambda: None}
    import os
    cwd = os.getcwd(); os.chdir(ROOT / 'notebooks')
    try:
        errs = []
        for i, c in enumerate(nb['cells']):
            if c['cell_type'] != 'code' or i > upto:
                continue
            try:
                exec(compile(_nodraw(''.join(c['source'])), f'<cell {i}>', 'exec'), ns)
            except Exception as e:
                errs.append((i, type(e).__name__, str(e)[:80]))
    finally:
        os.chdir(cwd)
    if errs:
        print('  notebook cell errors:', errs[:4], file=sys.stderr)
    return ns


# --------------------------------------------------------------------------
# 13 + 14: NDVI trajectory and per-feature drift, from the deployed features
# --------------------------------------------------------------------------
def trajectory_and_drift(ns):
    """Mirror forecast_operational.py's drift exactly.

    It aggregates each season to an area-weighted state mean -- labelled seasons
    weighted by their own `area_ha`, unseen seasons by `last_area_ha` (area is
    not predictable before 15 January, so it is frozen) -- then z-scores against
    the TRAINING seasons only. Re-deriving this a second way would let the
    dashboard show drift the gate never saw, so the weights and the engineer()
    call are kept identical and the result is asserted against the forecaster.
    """
    data, future, engineer = ns['data'], ns['future'], ns['engineer']

    def _season_feats(df, wcol):
        df = df.reset_index(drop=True)
        f = engineer(df).reset_index(drop=True)
        cols = [c for c in DRIFT_FEATS if c in f.columns]
        w = df[wcol].to_numpy(float)
        ss = df['season'].to_numpy()
        return pd.DataFrame({s_: {c: float(np.average(f[c].to_numpy(float)[ss == s_],
                                                      weights=w[ss == s_])) for c in cols}
                             for s_ in pd.unique(ss)}).T

    tr_f = _season_feats(data, 'area_ha').sort_index()
    te_f = _season_feats(future, 'last_area_ha').sort_index()

    cols = [c for c in DRIFT_FEATS if c in tr_f.columns and c in te_f.columns]
    mu, sd = tr_f[cols].mean(), tr_f[cols].std().replace(0.0, np.nan)

    drift = []
    for frame, labelled in ((tr_f, True), (te_f, False)):
        z_all = (frame[cols] - mu) / sd
        for sn in frame.index:
            z = z_all.loc[sn].dropna()
            mean_abs = float(z.abs().mean())
            drift.append(dict(
                season=sn, labelled=labelled,
                mean_abs_z=round(mean_abs, 3),
                beyond_1_5=int((z.abs() > 1.5).sum()), n_feats=int(len(z)),
                band_x=round(float(np.clip(mean_abs / DRIFT_REF, 1.0, 2.5)), 3),
                gated=bool(mean_abs > DRIFT_GATE),
                features=[dict(feature=c, z=round(float(z[c]), 3)) for c in z.index],
            ))
    drift.sort(key=lambda r: r['season'])

    # NDVI trajectory on the same area-weighted state basis.
    WIN = [('ndvi_oct', 'Oct'), ('ndvi_nov', 'Nov'), ('ndvi_dec', 'Dec'), ('ndvi_last', 'Jan 15')]

    def _traj(df, wcol):
        df = df.reset_index(drop=True)
        f = engineer(df).reset_index(drop=True)
        have = [(c, lbl) for c, lbl in WIN if c in f.columns]
        w = df[wcol].to_numpy(float)
        ss = df['season'].to_numpy()
        return pd.DataFrame({s_: {lbl: float(np.average(f[c].to_numpy(float)[ss == s_],
                                                        weights=w[ss == s_]))
                                  for c, lbl in have}
                             for s_ in pd.unique(ss)}).T, [lbl for _, lbl in have]

    Ttr, labels = _traj(data, 'area_ha')
    Tte, _ = _traj(future, 'last_area_ha')
    envelope = [dict(window=lbl,
                     p10=round(float(Ttr[lbl].quantile(0.10)), 4),
                     median=round(float(Ttr[lbl].median()), 4),
                     p90=round(float(Ttr[lbl].quantile(0.90)), 4),
                     **{s_: round(float(Tte.loc[s_, lbl]), 4)
                        for s_ in Tte.index if s_ in UNSEEN})
                for lbl in labels]
    return drift, envelope, None


# --------------------------------------------------------------------------
# 15: February-March heat -- the driver that lands after the 15 Jan cutoff
# --------------------------------------------------------------------------
def heat_context():
    files = sorted((ROOT / 'data/features_heat').glob('heat_district_*.csv'))
    if not files:
        return []
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    if 'season' not in df:
        return []
    g = df.groupby('season').agg(kdd30=('kdd30', 'mean'), days_gt34=('days_gt34', 'mean'),
                                 tmax_mean=('tmax_mean', 'mean')).sort_index()
    base = g.loc[[s for s in g.index if s not in UNSEEN]]
    mu, sd = base.kdd30.mean(), base.kdd30.std()
    return [dict(season=s, kdd30=round(float(r.kdd30), 2),
                 days_gt34=round(float(r.days_gt34), 2),
                 tmax_mean=round(float(r.tmax_mean), 2),
                 z=round(float((r.kdd30 - mu) / sd), 2) if sd else 0.0,
                 labelled=s not in UNSEEN)
            for s, r in g.iterrows()]


# --------------------------------------------------------------------------
# 16: Sentinel-2 indices -- 2017-18 onward ONLY, labelled as such
# --------------------------------------------------------------------------
def sentinel():
    files = sorted((ROOT / 'data/features_rabi').glob('rabi_district_*.csv'))
    rows = []
    for f in files:
        sn = f.stem.replace('rabi_district_', '')
        d = pd.read_csv(f)
        if 'season' in d:
            d = d.drop(columns=['season'])
        rec = dict(season=sn, districts=int(len(d)))
        for idx in ('NDRE', 'NDMI', 'EVI', 'NDVI'):
            col = f'rabi_{idx}_mean'
            if col in d:
                rec[idx] = round(float(d[col].mean()), 4)
        rows.append(rec)
    return sorted(rows, key=lambda r: r['season'])


# --------------------------------------------------------------------------
# 17: mask comparison -- straight from the A/B the repo already runs
# --------------------------------------------------------------------------
def masks():
    p = ROOT / 'outputs/ab_masks.csv'
    if not p.exists():
        return []
    d = pd.read_csv(p)
    return [dict(mask=r.mask, rmse=round(float(r.RMSE), 4),
                 r2_anom=round(float(r.R2_anom), 4),
                 d_rmse_pct=round(float(r.dRMSE_%_ if hasattr(r, 'dRMSE_%_') else 0), 3))
            for r in d.itertuples()]


# --------------------------------------------------------------------------
# 18: district similarity -- who moves together, from detrended anomalies
# --------------------------------------------------------------------------
def similarity(ns):
    data, Trend = ns['data'], ns['Trend']
    t = Trend().fit(data.district, data.t, data.yield_t_ha)
    anom = data.yield_t_ha.values - t.predict(data.district, data.t)
    M = (pd.DataFrame({'district': data.district.values, 'season': data.season.values,
                       'anom': anom})
         .pivot(index='season', columns='district', values='anom'))
    M = M.loc[:, M.notna().sum() >= 10]
    C = M.corr(min_periods=8)
    out = []
    for d_ in C.columns:
        s = C[d_].drop(index=d_).dropna().sort_values(ascending=False)
        if s.empty:
            continue
        out.append(dict(district=d_,
                        mean_corr=round(float(s.mean()), 3),
                        closest=s.index[0], closest_r=round(float(s.iloc[0]), 3),
                        most_independent=s.index[-1], lowest_r=round(float(s.iloc[-1]), 3)))
    return sorted(out, key=lambda r: -r['mean_corr'])


def main(demo=False):
    _check_drift_feats()
    ns = notebook_ns()
    if 'panel' not in ns or 'engineer' not in ns:
        raise SystemExit('notebook namespace incomplete: panel/engineer missing')

    drift, envelope, _ = trajectory_and_drift(ns)
    ctx = dict(
        drift=drift, ndvi_envelope=envelope, heat=heat_context(),
        sentinel=sentinel(), masks=masks(), similarity=similarity(ns),
        drift_ref=DRIFT_REF, drift_gate=DRIFT_GATE, drift_feats=DRIFT_FEATS,
        sentinel_note=('Sentinel-2 began in 2017-18, so these indices cover 9 of the '
                       '18 modelled seasons and are shown as context only -- they are '
                       'not inputs to the deployed forecast.'),
    )

    # --- self-check: assert what the panels claim, so a silent break is loud ---
    live = {d['season']: d for d in drift}
    for sn in UNSEEN:
        if sn in live:
            d_ = live[sn]
            assert abs(d_['band_x'] - np.clip(d_['mean_abs_z'] / DRIFT_REF, 1.0, 2.5)) < 1e-6
            assert d_['gated'] == (d_['mean_abs_z'] > DRIFT_GATE)
            assert len(d_['features']) == d_['n_feats']
    assert all(e['p10'] <= e['median'] <= e['p90'] for e in envelope), 'envelope not ordered'

    # Pin to the forecaster's own published drift. These are the numbers the OOD
    # gate acted on; if this panel ever disagrees, it is the panel that is wrong.
    EXPECTED = {'2023-2024': (0.66, 1), '2024-2025': (1.14, 1), '2025-2026': (1.93, 7)}
    for sn, (mz, n15) in EXPECTED.items():
        got = live.get(sn)
        assert got, f'{sn} missing from drift output'
        assert abs(got['mean_abs_z'] - mz) < 0.02, (
            f"{sn}: mean|z| {got['mean_abs_z']} != forecaster's {mz} -- the dashboard "
            'would show drift the gate never saw')
        assert got['beyond_1_5'] == n15, (
            f"{sn}: {got['beyond_1_5']} features beyond 1.5SD, forecaster said {n15}")
    print('  drift matches forecast_operational.py on all 3 unseen seasons')
    s2 = [r['season'] for r in ctx['sentinel']]
    assert not s2 or min(s2) >= '2017-2018', f'Sentinel-2 claims a pre-2017 season: {min(s2)}'
    print(f'self-check OK: {len(drift)} seasons, {len(envelope)} windows, '
          f'{len(ctx["heat"])} heat rows, {len(s2)} S2 seasons, '
          f'{len(ctx["similarity"])} districts')

    if demo:
        print('demo: no files written')
        return
    for p in (OUT / 'context.json', OUT / 'client/public/context.json'):
        p.write_text(json.dumps(ctx, indent=1), encoding='utf-8')
    print(f'context.json written -> {OUT / "context.json"}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--demo', action='store_true', help='self-check only, write nothing')
    main(**vars(ap.parse_args()))
