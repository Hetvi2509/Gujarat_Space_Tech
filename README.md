# Samriddhi: Mid-Season Wheat Yield Forecasting for Gujarat

Operational district- and state-level wheat yield forecasts for Gujarat, India,
issued on **15 January** — roughly 110 days before harvest, while the
yield-determining phase (anthesis and grain fill) still lies in the future.

---

## What this is

A forecasting system built on MODIS/Sentinel satellite imagery, ERA5-Land weather
reanalysis and Department of Economics & Statistics (DES) yield records, covering
**18 labelled seasons (2005-06 → 2022-23)** across **31 districts**, with forecasts
issued for three further seasons.

It is accompanied by a dashboard that presents the forecast, its uncertainty, and
the diagnostics needed to judge whether a given season's forecast can be trusted.

## Headline results — read these together

| Metric | Value |
|---|---|
| District anomaly R² (18-season LOYO) | **+0.148** |
| State anomaly R² (18-season LOYO) | **+0.111** |
| Measured ceiling on district anomaly R² | **≈ 0.24** |
| Interval coverage (80% band, 471 district-seasons) | **77.8 – 80.5 %** |
| Forecast RMSE over 3 published seasons | 0.116 t/ha |
| **Trend-only RMSE over the same 3 seasons** | **0.054 t/ha** |

**The last two rows matter.** Over the three seasons for which DES figures have
since been published, a plain linear trend was more accurate than the model. The
model wins on 18-season leave-one-year-out resampling, but on live operation it has
not yet demonstrated an advantage over the trend. Three seasons is far too small a
sample to rank two methods — which is precisely why both are shown side by side in
the dashboard rather than one being presented as the answer.

### Why anomaly R², not absolute R²

Absolute R² on district panel data is inflated by between-district level
differences the model never has to learn. The same model scores **0.71 absolute**
and **0.15 anomaly**. Only the second measures forecasting skill, so it is the
headline here. Published figures of 0.69–0.91 in the literature are almost always
absolute, at field scale, with near-harvest cutoffs.

### The predictability ceiling

Variance decomposition over 471 district-seasons:

```
shared seasonal shock        23.7 %   ← visible from orbit
district-specific residual   76.3 %   ← not visible from orbit
⇒ ceiling on anomaly R²      ≈ 0.24
```

The system currently captures about 62 % of what is theoretically visible. The
remaining gap is bounded by label noise, not by model capacity: DES yield is
derived as production ÷ area, so crop-cutting sampling error enters the target
directly and cannot be modelled away.

---

## Method

The deployed forecast is **`top_down`**, a hierarchical reconciliation:

```
ŷ(d,s) = trend(d,s) + state anomaly Ŝ(s) + district deviation L̂(d,s)
         └─ pooled   └─ TabPFN           └─ Ridge
            slope,      on area-weighted    on district
            per-district state aggregates   residual features
            intercepts
```

District forecasts sum **exactly** to the state figure (coherent by construction) —
a requirement for official statistics. Of the five configurations tested, `top_down`
is the only one that is both coherent and positive at state scale.

Applied on top, in order:

| Stage | Purpose |
|---|---|
| Trend slope re-estimation | re-fits the pooled slope as published seasons arrive |
| Trend level offset | shrunk by `n/(n+2)`, capped at ±0.30 t/ha |
| Multiplicative bias correction γ | fires only on consistent one-sided error; floored at 0.90 |
| Mondrian conformal intervals | per-area-bin half-widths, so small districts get wider bands |
| Drift widening | interval × mean\|z\| of 9 features vs the training distribution |
| Out-of-distribution gate | beyond mean\|z\| = 2.0, the point estimate is withheld entirely |

Every estimator — trend, per-feature detrending, scaling, conformal quantiles — is
refit **inside each fold** on training rows only. Hyperparameters are fixed a
priori, so there is no selection leakage.

## Measured negative results

Six levers were tested under identical leave-one-year-out folds on the same 471
rows. They are reported because knowing what does *not* work is the more
transferable finding:

| Lever | Δ anomaly R² |
|---|---|
| Cross-region pretraining (top-5 states, w=20) | **+0.027** |
| Rabi cropland mask (NRSC 3+5) — state scale | **+0.029** |
| Rabi cropland mask — district scale | +0.005 |
| ERA5-Land weather incl. soil moisture L1 | ~0.000 |
| Per-district trend slopes (guarded) | −0.017 |
| LSTM | −0.081 |
| 1-D CNN | −0.106 |

**Skill falls as capacity rises.** With 471 rows, Ridge's 25 parameters give 17.7
rows per parameter — the only model tested that clears 10. An LSTM sized for this
dataset still has 1,097 parameters. This is not a strawman result; the networks were
deliberately sized small.

One methodological trap is documented in full in `docs/ARCHITECTURE.md` §4.3:
unguarded per-district trend slopes manufacture a 6.3 % RMSE improvement that is
pure overfit, detectable only because anomaly R² *collapses* while RMSE improves.

---

## Repository layout

```
pipeline/      the deployed forecast
  forecast_operational.py   end-to-end: calibration → fit → forecast → export
  reconcile.py              hierarchical reconciliation (bottom_up / top_down / MinT)
  scale_eval.py             district / area-weighted / state scoring
  sowing.py                 parses Gujarat DoA weekly rabi sowing PDFs

extraction/    Google Earth Engine and source-data pullers
evaluation/    the ablation harnesses behind every number above
dashboard/     React + Vite dashboard and its data-preparation scripts
docs/          ARCHITECTURE.md — full specification, ~1,300 lines
notebooks/     reference pipeline (cells ≤ 37 build the modelling table)
outputs/       result CSVs from every experiment
```

## Running it

```bash
# 1. the forecast
python pipeline/forecast_operational.py --tabpfn-estimators 1

# 2. dashboard data
python dashboard/prepare_data.py
python dashboard/prepare_tier2.py          # --demo to self-check without writing

# 3. the dashboard
cd dashboard/server && npm install
npm run create-superadmin                   # once; signup on the site only creates users
npm start                                   # http://localhost:4000 (NODE_ENV=production behind HTTPS)
```

Most scripts ship a `--demo` self-check that asserts their own logic and fails
loudly rather than silently producing plausible numbers.

**Requirements:** Python 3.11, numpy, pandas, scikit-learn, lightgbm, statsmodels,
tabpfn, geopandas; Node 18+ for the dashboard. Earth Engine extraction additionally
requires an authenticated `earthengine-api` account.

## Dashboard

Four tabs:

- **Forecast map** — per-district choropleth with intervals
- **Operational forecast** — state forecast, validation against published DES
  yields, correction stack, model comparison, interval calibration, per-season
  error, and a plainly stated limitations panel
- **Diagnostics** — per-feature drift, canopy development against the historical
  envelope, February–March heat, Sentinel-2 indices, mask comparison, district
  co-movement
- **Model accuracy** — leave-one-year-out metrics (needs the API server on :4000)

Drift figures shown in the dashboard are asserted at build time to match
`forecast_operational.py` exactly. The dashboard cannot display drift the
out-of-distribution gate did not act on.

---

## Data not included

| Excluded | Reason |
|---|---|
| `lulc/*.tif` | **Licence-restricted.** NRSC/ISRO LULC 250k is Government-to-Government; redistribution is not permitted. ~125 MB each, also above GitHub's file limit. |
| `data/` feature CSVs | ~238 MB. Regenerate with the scripts in `extraction/`. |
| `data/boundaries/` | ~127 MB. From [geoBoundaries](https://www.geoboundaries.org/) ADM2. |
| `node_modules/`, `dist/` | build artefacts |

Cite the land-cover source as: *LULC 250k, National Remote Sensing Centre, ISRO,
Government of India, Hyderabad.*

## Known limitations

- **The trend currently beats the model on live seasons** (3 seasons; the model
  wins on 18-season resampling). Read both figures together.
- **A measured ceiling of ≈ 0.24 anomaly R² exists** and is label-driven.
- **Yield labels are derived arithmetic**, so crop-cutting sampling error enters
  the target directly.
- **The forecast is issued before the yield is set.** February–March heat is the
  largest single unmeasured driver; an oracle version of it is worth +0.084
  district / +0.307 state anomaly R², the largest lever measured in this project.
- **Drift is a season-level signal** — it flags an unusual year, not an unusual
  district.
- **Sown area is held fixed** at the last published season for unlabelled years,
  because area is not predictable from satellite data before 15 January
  (measured LOYO R² = −0.227).
- **Sentinel-2 indices begin in 2017-18**, covering 9 of 18 modelled seasons, so
  they are shown as context and are not model inputs.

## Data sources

MODIS MOD13A1 / MOD17A2HGF / MOD16A2GF · Sentinel-1 & 2 · ERA5-Land · CHIRPS ·
ESA WorldCover · NRSC/ISRO LULC 250k · SoilGrids · SRTM · geoBoundaries ·
DES (data.desagri.gov.in) · Gujarat Department of Agriculture weekly sowing reports
