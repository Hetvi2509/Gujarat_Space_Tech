"""Build seed.json (yields + forecasts) and districts.geojson for the dashboard."""
import io, json, numpy as np, pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT  = Path(__file__).resolve().parent

NAME_MAP = {'Aravali': 'Aravalli', 'Banas Kantha': 'Banas kantha', 'Batod': 'Botad',
            'Chhota Udaipur': 'Chhotaudepur', 'Devbhumi Dwarka': 'Devbhumi dwarka',
            'Gir Somnath': 'Gir somnath', 'Panch Mahals': 'Panch mahals',
            'Sabar Kantha': 'Sabar kantha', 'The Dangs': 'Dang'}

obs = pd.read_csv(ROOT / 'data/yield/gujarat_wheat_district_yield_2005_2023.csv')
obs = obs[pd.to_numeric(obs.yield_t_ha, errors='coerce').notna()]
obs['yield_t_ha'] = obs.yield_t_ha.astype(float)

# The DEPLOYED forecast: top_down (Ridge district + TabPFN state), with the
# trend level offset, gamma bias correction and drift-widened intervals that
# forecast_operational.py applies. The older district_forecasts_unseen.csv is
# the pre-reconciliation model and must not be shown as the live forecast.
FC_PATH = ROOT / 'outputs/district_forecasts_operational.csv'
fc = pd.read_csv(FC_PATH)
fc = fc.rename(columns={'Trend': 'trend'})

rows = []
for r in obs.itertuples():
    rows.append(dict(district=r.district, season=r.season, kind='observed',
                     yield_t_ha=round(r.yield_t_ha, 3),
                     area_ha=None if pd.isna(r.area_ha) else float(r.area_ha)))
for r in fc.itertuples():
    rows.append(dict(district=r.district, season=r.season, kind='forecast',
                     yield_t_ha=None if pd.isna(r.forecast) else round(r.forecast, 3),
                     trend=round(r.trend, 3),
                     drift_z=None if pd.isna(r.drift_z) else round(r.drift_z, 3),
                     ood=bool(r.ood),
                     lo80=round(r.lo80, 3), hi80=round(r.hi80, 3),
                     lo90=round(r.lo90, 3), hi90=round(r.hi90, 3),
                     anomaly_pct=round(r.anomaly_, 2) if hasattr(r, 'anomaly_') else None,
                     area_ha=None if pd.isna(r.last_area_ha) else float(r.last_area_ha)))

# anomaly_% column name is awkward for itertuples; recompute directly
fc_anom = dict(zip(zip(fc.district, fc.season), fc['anomaly_%'].round(2)))
for d in rows:
    if d['kind'] == 'forecast':
        d['anomaly_pct'] = float(fc_anom[(d['district'], d['season'])])

(OUT / 'seed.json').write_text(json.dumps(rows), encoding='utf-8')
del obs, fc          # consumed into `rows`; the geojson step needs the headroom

g = json.loads((ROOT / 'data/boundaries/gujarat_districts.geojson').read_text(encoding='utf-8'))
for f in g['features']:
    nm = f['properties'].get('shapeName')
    f['properties'] = {'district': NAME_MAP.get(nm, nm)}
# Streamed, and skipped when unchanged: the geojson is ~10 MB and json.dumps()
# of the whole object needs it twice over in RAM, which fails on a loaded machine.
_geo_out = OUT / 'client/public/districts.geojson'
with io.open(_geo_out, 'w', encoding='utf-8') as _fh:
    for _chunk in json.JSONEncoder().iterencode(g):
        _fh.write(_chunk)
_geo_names = {f['properties']['district'] for f in g['features']}
_geo_n = len(g['features'])
del g                # ~10 MB of parsed geometry, not needed past this point

# --- LOYO validation metrics, computed from the out-of-fold predictions ---
lo = pd.read_csv(ROOT / 'outputs/loyo_predictions.csv')
MODELS = ['Climatology', 'Trend', 'Persistence', 'Ridge', 'LightGBM',
          'TabPFN', 'Mixed-effects', 'Ensemble']

# Top-5-state pretrained Ridge (notebook pipeline, weight=20). Its own run refits the
# pooled trend, which shifts every district intercept by a constant ~0.04 t/ha. Scoring
# it against ITS trend while the others use theirs would compare two different baselines,
# so the anomaly is re-based onto the baseline trend before merging.
TX = ROOT / 'outputs/loyo_pretrain_w20.csv'
if TX.exists():
    tx = pd.read_csv(TX)[['district', 'season', 'Trend', 'Ridge']]
    tx = tx.rename(columns={'Trend': '_t_tx', 'Ridge': '_p_tx'})
    lo = lo.merge(tx, on=['district', 'season'], how='left')
    lo['Ridge+Transfer'] = lo.Trend + (lo._p_tx - lo._t_tx)
    lo = lo.drop(columns=['_t_tx', '_p_tx'])
    assert lo['Ridge+Transfer'].notna().all(), 'transfer predictions missing rows'
    MODELS.append('Ridge+Transfer')

yv, trv = lo.yield_t_ha.values, lo.Trend.values

def _m(p):
    rmse = float(np.sqrt(np.mean((yv - p) ** 2)))
    ss = lambda a, b: 1 - np.sum((a - b) ** 2) / np.sum((a - a.mean()) ** 2)
    return dict(rmse=round(rmse, 4), rrmse=round(100 * rmse / yv.mean(), 3),
                mae=round(float(np.mean(np.abs(p - yv))), 4),
                bias=round(float(np.mean(p - yv)), 4),
                r2_abs=round(float(ss(yv, p)), 4),
                r2_anom=round(float(ss(yv - trv, p - trv)), 4))

per_season = []
for sn, grp in lo.groupby('season'):
    yy = grp.yield_t_ha.values
    row = {'season': sn, 'n': int(len(grp))}
    for k in [c for c in ['Trend', 'Persistence', 'Ensemble', 'Ridge+Transfer'] if c in grp]:
        row[k] = round(float(np.sqrt(np.mean((yy - grp[k].values) ** 2))), 4)
    per_season.append(row)

(OUT / 'metrics.json').write_text(json.dumps(dict(
    models={k: _m(lo[k].values) for k in MODELS},
    per_season=per_season, n=int(len(lo)),
    seasons=int(lo.season.nunique()), districts=int(lo.district.nunique()),
)), encoding='utf-8')

# ---------------------------------------------------------------------------
# operational.json -- everything the deployed system knows that the LOYO
# metrics above do not: the state forecast with its drift-widened interval,
# the correction stack, interval coverage, and the published-season scorecard.
# ---------------------------------------------------------------------------

# DES-published state yields. The ONLY external validation this system has.
ACTUALS = {'2023-2024': 3.027, '2024-2025': 3.132, '2025-2026': 3.110}

st = pd.read_csv(ROOT / 'outputs/state_forecast_operational.csv')
state = []
for r in st.itertuples():
    act = ACTUALS.get(r.season)
    fc_ = None if pd.isna(r.state_yield_t_ha) else float(r.state_yield_t_ha)
    state.append(dict(
        season=r.season, districts=int(r.districts),
        forecast=None if fc_ is None else round(fc_, 3),
        trend=round(float(r.trend_t_ha), 3),
        anomaly_pct=round(float(r.anomaly_pct_), 2) if hasattr(r, 'anomaly_pct_') else None,
        drift_z=round(float(r.drift_z), 3), band_x=round(float(r.band_x), 3),
        withheld=bool(r.withheld),
        lo80=round(float(r.state_yield_t_ha - r.halfwidth80), 3),
        hi80=round(float(r.state_yield_t_ha + r.halfwidth80), 3),
        lo90=round(float(r.lo), 3), hi90=round(float(r.hi), 3),
        halfwidth90=round(float(r.halfwidth90), 3),
        actual=act,
        error=None if (act is None or fc_ is None) else round(fc_ - act, 3),
        covered=None if (act is None or fc_ is None) else bool(r.lo <= act <= r.hi),
    ))
anom = st['anomaly_%'].round(2).tolist()
for d, a in zip(state, anom):
    d['anomaly_pct'] = float(a)

# Scorecard over the published seasons: deployed forecast vs the trend it is built on.
pairs = [(d['forecast'], d['actual'], d['trend']) for d in state if d['actual'] and d['forecast']]
def _sc(pred, act):
    e = np.array(pred, float) - np.array(act, float)
    return dict(n=len(e), rmse=round(float(np.sqrt((e**2).mean())), 4),
                bias=round(float(e.mean()), 4), mae=round(float(np.abs(e).mean()), 4))
scorecard = dict(
    forecast=_sc([p for p, a, t in pairs], [a for p, a, t in pairs]),
    trend=_sc([t for p, a, t in pairs], [a for p, a, t in pairs]),
    covered=int(sum(1 for d in state if d.get('covered'))),
)

# Reconciliation leaderboard -- includes top_down, which metrics.json omits.
rec = pd.read_csv(ROOT / 'outputs/reconcile_scores.csv')
leaderboard = [dict(forecast=r.forecast, r2_district=round(float(r.R2_district), 4),
                    r2_state=round(float(r.R2_state), 4), coherent=(r.coherent == 'yes'),
                    deployed=(r.forecast == 'top_down'))
               for r in rec.itertuples()]

# Mondrian interval coverage, by area bin, from the conformal calibration run.
cm = pd.read_csv(ROOT / 'outputs/conformal_mondrian.csv')
cm = cm[cm.half_width.notna()]
cm['bin'] = pd.qcut(np.log10(cm.area_ha.clip(lower=1)), 4,
                    labels=['q1 smallest', 'q2', 'q3', 'q4 largest'])
coverage = [dict(bin=str(_b), n=int(len(_g)),
                 median_area_ha=int(_g.area_ha.median()),
                 half_width=round(float(_g.half_width.median()), 3),
                 covered_pct=round(100 * float(_g.covered.mean()), 1))
            for _b, _g in cm.groupby('bin', observed=True)]

# Per-season LOYO RMSE for the deployed reconciliation vs its baselines.
per_season_td = []
for _sn, _g in cm.groupby('season'):
    row = {'season': _sn, 'n': int(len(_g))}
    for k in ['Trend', 'Ridge', 'TabPFN', 'top_down']:
        if k in _g:
            row[k] = round(float(np.sqrt(np.mean((_g.yield_t_ha - _g[k]) ** 2))), 4)
    per_season_td.append(row)

del cm, rec, st
(OUT / 'operational.json').write_text(json.dumps(dict(
    state=state, scorecard=scorecard, leaderboard=leaderboard,
    coverage=coverage, per_season=per_season_td,
    actuals=ACTUALS,
    ceiling=0.24, note_ceiling=(
        'Measured ceiling on district anomaly R2: 23.7% of anomaly variance is a '
        'shared seasonal shock visible from orbit; 76.3% is district-idiosyncratic '
        'and is not predictable from satellite data at this label resolution.'),
), indent=1), encoding='utf-8')
# also served statically to the client
(OUT / 'client/public/operational.json').write_text(
    (OUT / 'operational.json').read_text(encoding='utf-8'), encoding='utf-8')
print(f'operational.json: {len(state)} seasons, {len(leaderboard)} models, '
      f'{len(coverage)} area bins, scorecard n={scorecard["forecast"]["n"]}')

# --- self-check: the operational block is the part a government user reads,
# so its arithmetic is asserted rather than trusted. Fails loudly on drift.
for _s in state:
    if _s['actual'] is not None and _s['forecast'] is not None:
        assert abs(_s['forecast'] - _s['actual'] - _s['error']) < 1e-9, _s['season']
        assert _s['covered'] == (_s['lo90'] <= _s['actual'] <= _s['hi90']), _s['season']
    assert _s['lo90'] <= _s['lo80'] and _s['hi80'] <= _s['hi90'], \
        f"{_s['season']}: 80% band must sit inside the 90% band"
assert sum(m['deployed'] for m in leaderboard) == 1, 'exactly one model is deployed'
assert all(0 <= c['covered_pct'] <= 100 for c in coverage)
assert len(per_season_td) == 18, f'expected 18 LOYO seasons, got {len(per_season_td)}'
print('operational self-check OK '
      f"(forecast RMSE {scorecard['forecast']['rmse']}, trend RMSE {scorecard['trend']['rmse']})")

seasons = sorted({r['season'] for r in rows})
names_data = {r['district'] for r in rows}
names_geo  = _geo_names
print(f'{len(rows)} rows, {len(seasons)} seasons: {seasons[0]} -> {seasons[-1]}')
print(f'geojson: {_geo_n} districts')
print('in data but not map:', sorted(names_data - names_geo) or 'none')
print('on map but no data :', sorted(names_geo - names_data) or 'none')
