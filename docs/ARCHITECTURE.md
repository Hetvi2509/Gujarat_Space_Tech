# Predictability-Stratified Forecasting — Full Architecture Specification

**Gujarat district wheat yield · 15 January mid-season forecast**

| | |
|---|---|
| **Status** | §1–§4 measured & reproducible. §5–§11 designed, **not yet implemented**. |
| **Baseline** | RMSE 0.357 t/ha · rRMSE 12.36% · anomaly R² 0.135 · absolute R² 0.709 |
| **Best measured** | RMSE 0.351 · rRMSE 12.16% · anomaly R² **0.168** (Ridge + top-5 pretrain, w=20) |
| **Measured ceiling** | anomaly R² ≈ **0.24** at district level |
| **Target of this design** | anomaly R² 0.20–0.28 district · 0.45–0.60 state |

---

# PART I — THE MEASURED PROBLEM

## 1. Problem definition

### 1.1 Task

Forecast wheat yield `y(d,s)` for district *d*, season *s*, issued **15 January**, using only
data observable by that date. Harvest is March–April: lead time **~110 days**, with the
yield-determining phase (anthesis, grain fill) entirely in the future.

### 1.2 Target: detrended anomaly

Absolute R² on district panel data is misleading — districts differ in mean yield level,
which no model must learn. The same model scores **0.709 absolute** and **0.135 anomaly**.
Only the second measures forecasting skill.

```
trend(d,s)   = a_d + b·t(s)
anomaly(d,s) = y(d,s) − trend(d,s)
t(s)         = year(s) − 2005
```

### 1.3 The `Trend` estimator (notebook cell 26, verbatim)

Pooled within-district slope, per-district intercepts. Fitted on **training rows only**,
inside every fold.

```
b    = Σ_d Σ_s (t_ds − t̄_d)(y_ds − ȳ_d) / Σ_d Σ_s (t_ds − t̄_d)²     # one shared slope
a_d  = ȳ_d − b·t̄_d                                                   # per-district intercept
a_0  = ȳ − b·t̄                                                       # fallback, unseen district

ŷ(d,t) = a_d + b·t          (a_d → a_0 if d unseen)
```

```python
class Trend:
    def fit(self, d, t, y):
        g  = pd.DataFrame({'d': d, 't': t, 'y': y})
        tc = g.t - g.groupby('d').t.transform('mean')
        yc = g.y - g.groupby('d').y.transform('mean')
        self.b  = float((tc*yc).sum() / (tc**2).sum())
        self.a  = g.groupby('d').y.mean() - self.b*g.groupby('d').t.mean()
        self.a0 = g.y.mean() - self.b*g.t.mean()
        return self
    def predict(self, d, t):
        return self.a.reindex(d).fillna(self.a0).values + self.b*np.asarray(t, float)
```

**Why pooled slope, not per-district:** see §4.3 — per-district slopes manufacture a 6.3%
apparent RMSE gain that is pure overfit.

### 1.4 Panel dimensions

| Quantity | Value |
|---|---|
| Labelled district-seasons | **471** |
| Seasons | 18 (2005-06 … 2022-23) |
| Districts | 31 modelled (33 polygons; 2 below `MIN_AREA` = 1 000 ha) |
| Features | **24** |
| Anomaly sd | 0.352 t/ha |
| Raw yield sd | 0.663 t/ha |
| Trend slope `b` | 30.2 kg/ha/yr |
| Unlabelled forecast rows | 87 (2023-24 … 2025-26) |

### 1.5 Validation protocol

**Leave-one-year-out (LOYO)**, 18 folds. For fold *s*: train on all seasons ≠ *s*, predict *s*.

Refitted **inside every fold, on training rows only**: `Trend`, all per-feature detrending,
`StandardScaler`, and (in the proposed design) `S(s)` scaling and `β_d`. Hyperparameters are
fixed a priori — no inner search, so no selection leakage.

Forward-chaining (train on *s* < *k* only) is the harsher operational estimate. Under it,
**no learner beats the trend baseline** and persistence is best. Reported, not optimised.

---

## 2. Data layer

### 2.1 Sources

| Source | Product | Native res. | Role |
|---|---|---|---|
| MODIS VI | `MODIS/061/MOD13A1` | 500 m, 16-day | NDVI, EVI |
| MODIS GPP | `MODIS/061/MOD17A2HGF` (+ `MOD17A2H` after 2025-12-27) | 500 m, 8-day | GPP |
| MODIS ET | `MODIS/061/MOD16A2GF` | 500 m, 8-day | ET, PET |
| Weather | `ECMWF/ERA5_LAND/DAILY_AGGR` | ~11 km | temp, SM, radiation, wind |
| Rainfall | CHIRPS | 5 km | precipitation |
| Cropland mask | `ESA/WorldCover/v200` class 40 | 10 m | **current mask** |
| Cropland mask | NRSC/ISRO LULC 250k, classes 3 / 3+5 | 62 m | tested, §4.4 |
| Soil | SoilGrids | 250 m | clay, sand, SOC |
| Terrain | SRTM DEM | 30 m | elevation |
| Boundaries | geoBoundaries ADM2 | — | 33 Gujarat, 335 belt districts |
| Labels | DES (`data.desagri.gov.in`) | district | area, production, yield |

### 2.2 Temporal windows

Four non-overlapping windows from sowing to cutoff:

| Window | Dates | `T_MID` (months since 1 Oct) |
|---|---|---|
| `oct` | 1–31 Oct | 0.5 |
| `nov` | 1–30 Nov | 1.5 |
| `dec` | 1–31 Dec | 2.5 |
| `jan15` | 1–15 Jan | 3.25 |

`T_MID` weights the green-up centroid (§3.1). MODIS composites are selected by start date
< window end, so the final composite may run 1 day past 15 Jan (16-day cycle) — a known,
accepted ~1-day boundary effect.

### 2.3 Zonal reduction

Per district polygon (simplified to 0.002°), per window, under the cropland mask:

```python
R = (ee.Reducer.mean()
     .combine(ee.Reducer.stdDev(),        '', True)
     .combine(ee.Reducer.median(),        '', True)
     .combine(ee.Reducer.percentile([10, 90]), '', True))
```

Yields `{mean, stdDev, median, p10, p90}` per band per window → 147-column wide table.
Reduction at 500 m, `tileScale=4`, batched 50 features per call.

### 2.4 Spatial harmonisation

Gujarat gained districts over the panel (33 today, 25 in 2005-06). Carved districts are
folded into their parent for seasons where the parent still reported:

```
PARENT = {Aravalli→Sabar kantha, Botad→Bhavnagar, Chhotaudepur→Vadodara,
          Devbhumi dwarka→Jamnagar, Gir somnath→Junagadh, Mahisagar→Panch mahals,
          Morbi→Rajkot, Tapi→Surat}
```

Features are combined **area-weighted** by cropland area `w = area_km² × lc_40`.
66 child-polygon rows folded. Labels: area and production **summed**, yield **re-derived**
as `production_t / area_ha` — never averaged.

**Cross-state name collisions** (belt only): Aurangabad exists in Bihar *and* Maharashtra;
Hamirpur in HP *and* UP; Pratapgarh in Rajasthan *and* UP. Features are keyed on `shapeID`,
labels joined on `(district, season, state)`. A name-only join returns 4 rows where 2 are
correct. Enforced by `assert not p.duplicated(['shapeID','season']).any()`.

### 2.5 Label integrity — verified

| Check | Result |
|---|---|
| Scraped Gujarat vs existing file | **517/517 rows, max diff 0.0000** |
| Harmonised state production vs reported | **0.000% in all 18 seasons** |
| `prod/area` vs reported yield, belt | max relative error **0.018** |
| Cross-state yield ordering | PB 4.63 > HR 4.42 > UP 3.20 > RJ 3.11 > **GJ 2.90** > MP 2.74 > BR 2.47 > UK 1.91 > HP 1.50 > MH 1.49 ✓ |

---

## 3. Feature specification — all 24

### 3.1 `engineer()` (notebook cell 24, verbatim)

`P` = windows up to cutoff = `[oct, nov, dec, jan15]`; `L` = `jan15`;
`nd(p)` = `mod_NDVI_mean__{p}`.

**Level features (3)** — NDVI at each pre-cutoff window
```
ndvi_oct = nd(oct)        ndvi_nov = nd(nov)        ndvi_dec = nd(dec)
```

**Cutoff-window state (5)**
```
ndvi_last     = nd(jan15)
evi_last      = mod_EVI_mean__jan15
ndvi_p90_last = mod_NDVI_p90__jan15        # upper canopy, less soil-mixing
ndvi_sd_last  = mod_NDVI_stdDev__jan15     # within-district heterogeneity
pet_last      = PET_sum_mm__jan15
```

**Cumulative features (5)**
```
ndvi_integral = Σ_{p∈P} nd(p)                    # proxy for accumulated canopy-days
gpp_cum       = Σ_{p∈P} mod_GPP_sum_mean__p
et_cum        = Σ_{p∈P} ET_sum_mm_mean__p
pet_cum       = Σ_{p∈P} PET_sum_mm_mean__p
et_ratio_last = ET_PET_ratio_mean__jan15         # water-stress index, 0–1
```

**Growth-rate features (3)**
```
green_nov   = nd(nov)   − nd(oct)
green_dec   = nd(dec)   − nd(nov)
green_jan15 = nd(jan15) − nd(dec)
```

**Phenology features (2)**
```
late_sow_idx = nd(oct) − nd(jan15)       # negative = normal; near 0 = late sowing

                Σ_k max(Δ_k, 0) · T_MID[k]
greenup_centroid = ───────────────────────────  ,  Δ_k = nd(p_{k+1}) − nd(p_k)
                   Σ_k max(Δ_k, 0) + 1e-9
```
Positive NDVI increments weighted by when they occur → **when the crop greened up**, in
months since 1 Oct. Falls back to `T_MID[last]` when `Σ max(Δ,0) ≤ 1e-4`.

**Static features (6)** — in `STATIC`, **exempt from detrending**
```
irr_frac_lag                      # previous season's irrigated fraction, ffill/bfill/median
clay_0_mean  sand_0_mean  soc_0_mean   # SoilGrids 0 cm
DEM_mean                          # SRTM
lc_40                             # ESA cropland fraction
```

**Lag feature (1)** — added in `prepare()`, not `engineer()`
```
lag_anom = y(d, s−1) − trend(d, t−1)      # unknown → 0 (i.e. "on trend")
```

**Total: 24.**

### 3.2 Weather features — `engineer_wx()`, tested, Δ ≈ 0 (§4.5)
```
tmax_dec, tmax_jan   = wx_temperature_2m_max__{dec,jan15}
hotdays_decjan       = wx_days_tmax_gt30__dec + wx_days_tmax_gt30__jan15
gdd_cum              = Σ_P wx_gdd_base0__p
rain_cum             = Σ_P wx_chirps_rain__p
soilw_jan            = wx_volumetric_soil_water_layer_1__jan15     # 0–7 cm ONLY
srad_jan             = wx_surface_solar_radiation_downwards_sum__jan15
```

Also extracted but unused in the 24: `HEAT_PREFIX = ('kdd30_','days_gt34_','tmax_mean_')`
(Feb–Mar heat) — absolute values, **never detrended**, since the physiological threshold is
absolute not relative.

### 3.3 `prepare()` — the only route from raw rows to model inputs

**Every non-static, non-heat feature is detrended per district.** This is the single most
consequential transform in the pipeline — it is why the rabi mask had no effect (§4.4).

```
For each feature c ∉ STATIC ∪ HEAT_PREFIX:
    fit  Trend_c on (district, t, c) over TRAIN rows
    c_tr ← c_tr − Trend_c.predict(district_tr, t_tr)
    c_te ← c_te − Trend_c.predict(district_te, t_te)      # train-fitted, applied to test

y_tr ← y_tr − Trend_y.predict(district_tr, t_tr)
```

Alternative when `detrend_x=False`: subtract the per-district **mean** instead of the fitted
trend; unseen districts get the global mean.

```python
def prepare(tr, te, cutoff='jan15', feat=engineer, detrend_x=True, lag=True):
    trend = Trend().fit(tr.district, tr.t, tr.yield_t_ha)
    Ftr, Fte = feat(tr, cutoff), feat(te, cutoff)
    for c in [c for c in Ftr if c not in STATIC and not c.startswith(HEAT_PREFIX)]:
        if detrend_x:
            ft = Trend().fit(tr.district, tr.t, Ftr[c])
            a_, b_ = ft.predict(tr.district, tr.t), ft.predict(te.district, te.t)
        else:
            mu = Ftr[c].groupby(tr.district.values).mean()
            a_ = mu.loc[tr.district.values].values
            b_ = mu.reindex(te.district.values).fillna(mu.mean()).values
        Ftr[c], Fte[c] = Ftr[c].values - a_, Fte[c].values - b_
    if lag:
        for F, df in ((Ftr, tr), (Fte, te)):
            ly = np.array([PREV.get((d, s)) for d, s in zip(df.district, df.season)], float)
            F['lag_anom'] = np.nan_to_num(ly - trend.predict(df.district, df.t - 1))
    ytr = tr.yield_t_ha.values - trend.predict(tr.district, tr.t)
    return dict(Xtr=Ftr, ytr=ytr, Xte=Fte, trend_te=trend.predict(te.district, te.t), ...)
```

### 3.4 Known collinearity (|ρ| > 0.9)

```
ndvi_dec~ndvi_last 0.93 · ndvi_last~evi_last 0.96 · ndvi_last~ndvi_p90_last 0.97
ndvi_last~et_ratio_last 0.93 · gpp_cum~et_cum 0.95 · et_cum~pet_cum −0.92
clay_0_mean~sand_0_mean −0.97
```

**This is why Ridge (L2) is the right estimator** — it handles collinear blocks by shrinking
them jointly rather than arbitrarily selecting one, as LASSO or a tree split would.

---

## 4. Six measured negative results

All under identical LOYO, 471 rows, 18 folds. Baseline **RMSE 0.357 · anomaly R² 0.135**.

### 4.0 Variance decomposition — the governing measurement

```
total anomaly variance      0.1240   (sd 0.352 t/ha)
shared seasonal shock        23.7%   ← all a satellite can see
district-specific residual   76.3%   ← invisible from orbit
⇒ ceiling on anomaly R²     ~0.24
```

Computed as `Var(E[anom | season]) / Var(anom)`.

**Aggregation test — the shock is real, not an artifact:**
```
district anomaly sd                0.352 t/ha
state    anomaly sd                0.199 t/ha
ratio                              0.57
ratio if districts were independent 0.20   (= 1/√26)
```
0.57 ≫ 0.20 ⇒ a large genuine common shock exists.

**Label construction — part of the residual is irreducible:**
```
|area × yield − production| / production:  median 0.085%  p90 0.170%  max 0.36%
```
Agreement this tight means yield is **derived arithmetic**, not independent measurement.
CCE sampling error propagates directly into the target. (An Odisha CCE study found only 27%
of CCE points matched their remote-sensing stratum.)

**Residual autocorrelation:**
```
lag-1 ac of district residual (29 districts)
  under pooled trend     mean +0.292  median +0.335
  under own-slope trend  mean +0.142  median +0.113
```
Structure exists, but most is a trend-specification artifact — see §4.3.

### 4.1 Cross-region pretraining — the only real gain ✅

Belt: 335 districts, 10 states. Each state detrended **against its own trend**; only the
anomaly is shared, then re-levelled to Gujarat's mean. Gujarat replicated `w×`.

| Pool | RMSE | anomaly R² |
|---|---|---|
| Gujarat only | 0.357 | 0.135 |
| + top-5, w=6 | 0.358 | 0.151 |
| + top-5, w=12 | 0.352 | 0.165 |
| **+ top-5, w=20** | **0.351** | **0.168** |
| + top-5, w=30 | 0.351 | 0.168 |
| + all 10 states | — | **negative** |

**+0.027 R².** Rises then **plateaus** (w=20 = w=30) — the signature of a real effect, not a
tuned one. Optimal w=20–30 means the belt acts as a **weak regulariser**, not new signal.

**Why all-10 failed:** low-yield rainfed states (MH 1.52, HP 1.36 t/ha) have a
differently-shaped NDVI→yield relationship. Measured belt-vs-Gujarat feature correlations:
`gpp_cum` +0.215 vs +0.381; `et_ratio_last` +0.155 vs +0.193 — roughly half.

**Critical implementation detail — pooled-slope contamination.** Fitting `Trend` on
Gujarat+belt *together* changes the slope 0.0293 → 0.0638 t/ha/yr and shifts Gujarat
intercepts by mean 0.3185 / max 0.4477 t/ha — **larger than the 0.354 RMSE being targeted**.
Must detrend per state:

```python
for st, g in belt.groupby('state'):
    t = Trend().fit(g.district, g.t, g.yield_t_ha)
    g['yield_t_ha'] = g.yield_t_ha - t.predict(g.district, g.t)
belt['yield_t_ha'] += train_gujarat.yield_t_ha.mean()
```

### 4.2 Deep learning — LSTM and 1D-CNN ❌

Sequence input **(n, 4, 6)**: 4 windows × `{NDVI, EVI, GPP, ET, PET, ET/PET}` mean.
Per-district detrended channel-wise, standardised on train.

```
LSTMReg:  LSTM(6→12) → last step → Dropout(0.3) → concat(static) → Linear(→8) → ReLU → Linear(→1)
          1 097 parameters
CNNReg:   Conv1d(6→12, k=2) → ReLU → AdaptiveAvgPool1d(1) → Dropout(0.3) → concat(static)
          → Linear(→8) → ReLU → Linear(→1)
          293 parameters
Adam lr 5e-3, weight_decay 1e-3, ≤400 epochs, early stop patience 12 on an INNER split,
5 seeds averaged per fold.
```

| Model | RMSE | rRMSE % | anomaly R² |
|---|---|---|---|
| **Ridge** | **0.357** | **12.36** | **0.135** |
| LSTM | 0.374 | 12.92 | 0.054 |
| CNN1D | 0.379 | 13.09 | 0.029 |
| Trend | 0.384 | 13.28 | 0.000 |

Performance is **inversely related to capacity**. Matches published small-n failures
(Fuentes GRU 0.09–0.23; Ashfaq RNN 0.40). Networks were deliberately sized for n=471 — this
is not a strawman.

### 4.3 Per-district trend slopes — and a methodological trap ⚠️

James–Stein shrinkage toward the pooled slope:

```
β_d^ols = Σ_s (t−t̄_d)(y−ȳ_d) / Σ_s (t−t̄_d)²
se_d²   = σ̂_d² / Σ_s (t−t̄_d)² ,   σ̂_d² = RSS_d/(n_d−2)
τ²      = max( Var_d(β^ols) − E_d[se²] , 0 )        # method of moments
w_d     = τ² / (τ² + se_d²)
b_d     = w_d·β_d^ols + (1−w_d)·b_pooled
```

| Variant | RMSE | anomaly R² |
|---|---|---|
| Pooled slope | 0.357 | 0.135 |
| Shrunk, **guarded** | 0.356 | 0.118 |
| Shrunk, **unguarded** | **0.335** | **0.042** |

**The unguarded row is a trap, not a result.** It looks like a 6.3% RMSE win. It comes from
letting newly-carved districts fit slopes of **−0.2475** (Dang, n=8) and **+0.2605**
(Gir Somnath, n=9) — the latter implies +4.7 t/ha across the panel. Inside LOYO the overfit
is never caught: a 9-point series minus one year still has the same shape.

**The diagnostic tell: anomaly R² collapses to 0.042 while RMSE improves.** The trend is
absorbing signal the model should be predicting. LightGBM goes outright negative (−0.018),
persistence to −0.429.

**Guards:** `min_n = 10` seasons (else pooled), `|b_d − b_0| ≤ 3·|b_0|`. After guarding,
slopes span 0.0156 (Kachchh) – 0.0539 (Anand) around pooled 0.0302, and 8 of 31 districts
correctly fall back. The gain disappears.

### 4.4 Rabi-specific cropland mask ❌ at district scale · ✅ at state scale

NRSC/ISRO LULC 250k, 62 m, union over 2016-17…2020-21.
Classes: `3 = Rabi Crop`, `5 = Double/Triple/Annual`.

| Mask | Coverage | corr(mask area, wheat area) | cv | RMSE | anomaly R² |
|---|---|---|---|---|---|
| ESA lc_40 (current) | 60.5% | 0.375 | 0.958 | 0.3574 | 0.1347 |
| NRSC class 3 | 6.9% | **0.452** | 1.058 | 0.3569 | 0.1375 |
| **NRSC class 3+5** | 21.7% | 0.398 | **0.922** | **0.3564** | **0.1398** |

The mask is genuinely better: mean NDVI rose 0.5448 → 0.5610, **32 of 33 districts changed**
(mean |ΔNDVI| = 0.0218). Pixel counts stayed healthy — minimum 625 (Dangs), zero districts
below 30.

**It changed nothing (+0.005).** Reason: features are *district means of detrended NDVI*.
Mask choice shifts the per-district NDVI **level**; `prepare()` (§3.3) already removes
exactly that by detrending each feature per district. **The dilution was already cancelled.**

3+5 beat 3 despite worse area-correlation — more pixels beat more specificity, consistent
with the averaging argument.

#### State-scale retest — the §7.4 prediction, measured

§7.4 predicted the district null is **scale-specific**: the state aggregate is not
per-district detrended, so mask-induced level differences should survive there. Measured on
the deployed `top_down` (Ridge district + TabPFN state), identical LOYO folds:

| Mask | Ridge R² district | TabPFN R² **state** |
|---|---|---|
| ESA lc_40 | +0.1347 | +0.1281 |
| **NRSC class 3+5** | +0.1559 | **+0.1573** |

**State anomaly R² +0.128 → +0.157.** The mechanism in §7.4 is confirmed: detrending cancels
the mask at district scale and does not at state scale. Since the operational deliverable is
the **state** forecast, the mask is now deployed — notebook cell 6 loads
`features_modis_rabi35`.

Forecast error over the three published seasons (2023-24, 2024-25, 2025-26) moved
**RMSE 0.1336 → 0.1159, bias +0.095 → +0.090**. Treat that as corroborating, not as skill:
**n = 3**, and nearly all of it is one season (2025-26, +0.227 → +0.193).

**Caveat.** The district table above is `ab_masks.py` (swaps MODIS *and* ET dirs, Ridge only);
the state row is the `top_down` harness (MODIS only, Ridge+TabPFN). Different arms — the
district columns are not strictly comparable across the two tables.

> **Reproduction trap.** Both harnesses rewrite the notebook's loader by string match. The
> notebook default is now `features_modis_rabi35`, so a literal `'features_modis'` target
> matches nothing and **every arm silently loads the same features**, printing three
> identical rows that look plausible. Both scripts now match any `features_modis*` /
> `features_et*` directory and **raise** unless they hit exactly one site per arm.
> Verified 2026-12-22: reruns reproduce the table to 16 significant figures.

### 4.5 ERA5-Land weather incl. soil moisture ❌ — with caveats

`engineer_wx()` (§3.2). Net Δ ≈ 0. **But the test was incomplete** — see §7.2:
layer 1 only (0–7 cm), January level only (not depletion), and at district SNR 0.24.

### 4.6 Model family ❌

| Model | anomaly R² |
|---|---|
| **Ridge (α=30)** | **0.152** |
| Ensemble | 0.149 |
| TabPFN | 0.123 |
| LightGBM | 0.081 |
| Mixed-effects | 0.045 |

### 4.7 Summary

| Lever | Δ anomaly R² |
|---|---|
| Top-5 pretraining | **+0.027** |
| Rabi mask (3+5) — district | +0.005 |
| Rabi mask (3+5) — **state** | **+0.029** |
| Per-district slopes (guarded) | −0.017 |
| ERA5 weather + SM L1 | ~0 |
| LSTM | −0.081 |
| CNN1D | −0.106 |

Six independent attacks, one small gain. **The constraint is not capacity or sample size —
it is target specification.**

---

# PART II — THE PROPOSED ARCHITECTURE

## 5. Core claim

The target is not one quantity. It is three, with measured and very different predictability:

```
anomaly(d,s) =  β_d · S(s)   +   L(d,s)   +   ε(d,s)
                ───────────      ────────      ────────
                state shock      local dev     label error
                SNR ~0.57        weak          irreducible
                23.7% of var                   CCE sampling
```

| Term | Definition | Est. method |
|---|---|---|
| `S(s)` | state-level anomaly, season *s* | **predicted** from aggregated features |
| `β_d` | district *d*'s sensitivity to the shock | **estimated** from history + shrunk |
| `L(d,s)` | local deviation | predicted, expected weak |
| `ε(d,s)` | DES/CCE measurement error | not predictable; enters intervals |

A single estimator fitting all three must fit a signal at SNR 0.24 when one component is
available at SNR 0.57. **Noise in `L` and `ε` actively prevents the model from fitting `S`.**

This creates no new signal. It stops forcing one estimator across two regimes.

### Why this is novel

| Field standard | This approach |
|---|---|
| Predict district yield directly | Predict the decomposition, allocate deterministically |
| Heterogeneity = noise to absorb | Heterogeneity = **estimable parameter** `β_d` |
| Report absolute R² (level-inflated) | Report by predictability stratum |
| "Transferability unsolved" (Narimani 2026) | Transferability **is** `β_d` — explicit, portable |

`β_d` answers *"how does this district respond to a regional shock"*. It is physical —
irrigation fraction, soil water-holding capacity, sowing-date spread — so it transfers across
years and plausibly across regions.

---

## 6. Stage specification

```
┌─ STAGE 0 · DECOMPOSITION ─────────────────────────────────────┐
│ trend, anom, S(s), β_d, L(d,s)   — train seasons ONLY         │
└───────────────────────────────────────────────────────────────┘
                            ↓
┌─ STAGE 1 · STATE SHOCK  Ŝ(s)  ────────────────────────────────┐
│ Ridge on area-weighted state aggregates. SNR 0.57.            │
│ Cross-state pretraining applies HERE (§7.1).                  │
└───────────────────────────────────────────────────────────────┘
                            ↓
┌─ STAGE 2 · SENSITIVITY  β_d  ─────────────────────────────────┐
│ Estimated + shrunk, NOT predicted. Guards from §4.3.          │
└───────────────────────────────────────────────────────────────┘
                            ↓
┌─ STAGE 3 · LOCAL  L̂(d,s)  ────────────────────────────────────┐
│ Ridge on residual features. Expected weak — that IS a finding.│
└───────────────────────────────────────────────────────────────┘
                            ↓
┌─ STAGE 4 · RECOMPOSE + INTERVALS ─────────────────────────────┐
│ ŷ = trend + β_d·Ŝ + L̂ ;  conformal half-widths               │
└───────────────────────────────────────────────────────────────┘
```

### Stage 0 — Decomposition

Fitted inside each LOYO fold on **training seasons only**.

```
(0.1)  trend(d,s) = Trend().fit(train).predict(d, t)
(0.2)  anom(d,s)  = y(d,s) − trend(d,s)

(0.3)  S(s) = Σ_d A(d,s)·anom(d,s) / Σ_d A(d,s)          # area-weighted
       A(d,s) = wheat area (ha), so S(s) matches the state production anomaly

(0.4)  β_d = shrunk OLS of anom(d,·) on S(·)              # Stage 2
(0.5)  L(d,s) = anom(d,s) − β_d·S(s)
```

Area-weighting (not a plain mean) makes `S(s)` the quantity that actually matters for
production, and prevents tiny districts from dominating the shock series.

### Stage 1 — State shock model

**Unit of analysis:** one row per (state, season). Gujarat: 18 rows. Belt: 9 × 18 = 162.

**Features** — same `engineer()` transforms, computed on **area-weighted state aggregates**:

```
X_state(s) = Σ_d A(d,s)·x(d,s) / Σ_d A(d,s)     for every x in §3.1
```

plus, new in this stage (§7.2):
```
sm_deep_jan   = wx_volumetric_soil_water_layer_3__jan15      # 28–100 cm   NEW
sm_deep4_jan  = wx_volumetric_soil_water_layer_4__jan15      # 100–289 cm  NEW
sm_depletion  = SM_L2(oct) − SM_L2(jan15)                    # drawdown    NEW
sm_slope      = OLS slope of SM_L2 over [oct,nov,dec,jan15]  # rate        NEW
```

**Detrending:** `S(s)` is already an anomaly, so state features are detrended against the
**state's own** trend, not Gujarat districts'.

**Model:** Ridge, α tuned on the state scale (district α=30 will not transfer — different
feature variance). With n=18 Gujarat rows, α must be large; the belt rows are what make this
tractable.

**Why pretraining is well-posed here:** see §7.1.

### Stage 2 — Sensitivity `β_d`

**Not predicted. Estimated, then shrunk.** `β_d` is a static per-district parameter.

```
(2.1)  β_d^ols = Σ_s anom(d,s)·S(s) / Σ_s S(s)²               # no intercept: both centred

(2.2)  resid_d = anom(d,·) − β_d^ols·S(·)
       se_d²   = Var(resid_d)/(n_d−1) / Σ_s S(s)²

(2.3)  τ²  = max( Var_d(β^ols) − E_d[se_d²] , 0 )             # method of moments
       w_d = τ² / (τ² + se_d²)

(2.4)  β_d = w_d·β_d^ols + (1 − w_d)·1.0                      # shrink toward UNITY
```

Shrinking toward **1.0** (not 0) encodes the prior "a district moves with the state unless
its history says otherwise".

**Guards — directly from the §4.3 failure:**
```
n_d < 10 seasons      ⇒ β_d := 1.0
β_d clipped to [0.3, 2.0]
```

**Optional transferability extension.** Regress `β_d` on physical covariates:
```
β_d ~ γ_0 + γ_1·irr_frac_d + γ_2·soil_AWC_d + γ_3·sowing_spread_d
```
Gives a `β` for districts with no history — this is the formal answer to Narimani's
transferability problem.

**Interpretation:** `β_d < 1` → buffered (irrigated, deep soil); `β_d > 1` → amplified
(rainfed, shallow soil). This is a **publishable map** independent of forecast skill.

### Stage 3 — Local deviation

Target `L(d,s)`. Features: the 24 of §3.1, per-district detrended, plus `lag_anom`.
Model: Ridge.

**Expected weak.** If LOYO R² on `L` ≲ 0.05, set `L̂ = 0` and report the bound — that is a
quantified statement about the limit of district-scale remote sensing, not a failure.

### Stage 4 — Recomposition and intervals

```
(4.1)  ŷ(d,s) = trend(d,s) + β_d·Ŝ(s) + L̂(d,s)

(4.2)  Var(ŷ) = β_d²·Var(Ŝ) + Var(L̂) + σ²_ε
                ─────────────   ──────   ────
                forecast unc.   local    label noise floor

(4.3)  conformal half-width, level α, from the model's OWN LOYO |residuals|:
       q_α = Quantile_{⌈(n+1)α⌉/n}( |y − ŷ|_LOYO ) ,  method='higher'
       PI  = [ŷ − q_α , ŷ + q_α]
```

**Do not reuse another model's intervals** — different models have different error
distributions. Current measured half-widths for the pretrained model: 80% ±0.415,
90% ±0.564 t/ha.

---

## 7. Why dead ends become live inputs

This is what makes the design more than a reframing.

### 7.1 Belt pretraining — failed at district level, well-posed at state level

District-level pooling imported 2 616 rows of **foreign local noise** `L(d,s)` along with the
signal. The model's answer was to weight it down 20×.

At state level there is no local noise to import: `S_state(s)` for 9 belt states × 18 seasons
is a clean transfer problem with a **shared physical driver** (regional weather systems). The
quantity being transferred is the same quantity being predicted. This is the setting Büechi
2025's regional-pretrain result actually describes.

### 7.2 Soil moisture — tested in the wrong stratum, and only partly

**Correction to an earlier recommendation in this project:** ERA5 soil moisture was *already*
present (`wx_volumetric_soil_water_layer_1`, via `engineer_wx`) and returned ~0. Three
reasons that test was incomplete:

1. **Layer 1 only (0–7 cm).** Wheat roots at jointing reach 30–60 cm — layers 2–3.
   **Layers 3 and 4 were never extracted.**
2. **Level, not depletion.** In near-universally irrigated Gujarat, absolute SM mostly
   reflects *irrigation scheduling*. The informative quantity is **drawdown rate**
   oct→nov→dec→jan — root demand versus irrigation supply.
3. **Wrong stratum.** Added as a district feature against SNR 0.24. Deep-layer moisture is a
   *regional water-balance* signal and belongs in Stage 1 at SNR 0.57.

On 15 January, pre-heading, deep SM is one of the few **leading** indicators available: it
constrains February–March grain-fill water availability, which is when yield is set. NDVI,
by contrast, only reports what has already happened.

Independent support: Xie 2026 names ET and soil moisture as the variables that made
mid-season prediction viable; Pan & Liu 2025 measured soil-only R² **0.75** against
remote-sensing-only **0.47**.

### 7.3 `β_d` shrinkage — reuses `trend_shrunk.py`

Same estimator, same method-of-moments τ², same guards, same lesson: short-record districts
must fall back to the pooled/unity value or they manufacture apparent skill (§4.3).

### 7.4 Rabi mask — survives aggregation ✅ **confirmed**

Irrelevant at district level because per-district detrending cancelled it (§4.4). State-level
aggregation of a cleaner mask is a **different test** — the state aggregate is not
per-district detrended, so mask-induced level differences survive.

**Measured, and the prediction held:** state anomaly R² **+0.128 → +0.157** under class 3+5,
against +0.005 at district scale (§4.4). Now deployed. This is the clearest instance of the
§5 thesis — a lever can be null in one stratum and live in another, so a single-scale
ablation can retire a good idea for the wrong reason.

---

## 8. Expected performance and falsification

| Quantity | Current | Expected | Basis |
|---|---|---|---|
| **State** anomaly R² | not measured | **0.45–0.60** | SNR 0.57; pretraining well-posed |
| District anomaly R² | 0.168 | **0.20–0.28** | approaches but cannot exceed ~0.24 |
| District rRMSE | 12.16% | 11.0–11.8% | follows from above |

**Not 0.70.** Literature figures of 0.69–0.91 are *absolute* R², at field or pixel scale,
with near-harvest cutoffs. Our absolute R² is already **0.709**. Detrended district anomaly
at 110-day lead is a strictly harder quantity.

### Falsification criteria — stated before running

| Test | Falsifies the approach if |
|---|---|
| State-level LOYO R² | **< 0.30** — the shock is not predictable; premise fails |
| Recomposed district anomaly R² | **≤ 0.168** — decomposition adds nothing over direct Ridge |
| `β_d` spread after shrinkage | collapses to ~1.0 ∀d — no heterogeneity to exploit |
| Deep SM Δ in Stage 1 | **< 0.02** — soil moisture is dead, not mis-tested |

If all four fail, the correct conclusion is that **district anomaly forecasting is bounded at
~0.17 for this label source** — itself the publishable result.

---

## 9. Implementation order

| # | Task | Effort | Risk | Gate |
|---|---|---|---|---|
| 1 | Stage 0 + state-level LOYO | ~4 h | low | **R² ≥ 0.30 or stop** |
| 2 | `β_d` with shrinkage + guards | ~3 h | low | spread > 0 |
| 3 | Recompose, conformal PI, A/B vs direct Ridge | ~3 h | low | beat 0.168 |
| 4 | ERA5 deep SM (L3+L4) + depletion, Stage 1 only | ~2 h | medium | Δ ≥ 0.02 |
| 5 | Belt pretraining at state level | ~3 h | medium | — |
| 6 | Stage 3 local model | ~2 h | — | result either way |

**Step 1 is the decision point.** Below R² 0.30, stop and write up the ceiling.

Every module must ship a `--demo` self-check that fails loudly if its logic breaks — the
§4.3 trap was caught only because an assertion flagged an implausible slope.

---

## 10. Repository map

### Pipeline
| Path | Role |
|---|---|
| `notebooks/wheat_yield_forecast_gujarat.ipynb` | Reference pipeline; cells ≤37 = setup → `evaluate_split` |
| cell 11 | `PARENT`, `STATIC_COLS`, area-weighted harmonisation |
| cell 13 | Panel assembly, `MIN_AREA=1000`, `PREV`, `irr_frac_lag` |
| cell 24 | `engineer()`, `STATIC`, `HEAT_PREFIX`, `T_MID` |
| cell 26 | `class Trend` |
| cell 35 | `prepare()` — **only route to model inputs** |
| cell 37 | `FITTERS`, `PARAMS`, `evaluate_split`, `metrics` |
| cell 58 | `engineer_wx()` weather ablation |
| cell 76–82 | Final fit, conformal calibration, forecast export |

### Experiment harnesses
| Path | Role |
|---|---|
| `why_hard.py` | Variance decomposition, aggregation, label consistency, autocorrelation |
| `run_notebook_transfer.py` | Headless notebook execution for A/B |
| `notebook_transfer.py` | Belt pooling drop-in for `evaluate_split` |
| `trend_shrunk.py` | Shrunk slopes **with guards** — reuse for `β_d` |
| `dl_arm.py` | LSTM + CNN1D LOYO arm |
| `ab_masks.py` | Three-way mask A/B |
| `build_rabi_mask.py`, `check_mask_variants.py` | NRSC mask build & class selection |
| `forecast_transfer.py` | Unseen-season forecasts, pretrained model |
| `build_belt_panel.py` | Rebuild belt panel from extracted features |
| `dashboard/prepare_data.py` | `seed.json` + `metrics.json` for the dashboard |

### Data
| Path | Contents |
|---|---|
| `data/features_modis/`, `features_et/` | ESA-masked, 84 files each, 21 seasons |
| `data/features_modis_rabi3{,5}/`, `features_et_rabi3{,5}/` | NRSC-masked, 84 files each |
| `data/features/wx_*.csv` | ERA5 + CHIRPS, incl. SM layers 1–2 |
| `data/yield_india/belt_panel_partial.csv` | Belt panel, **17 of 18 seasons** |
| `data/yield_india/..._harmonised.csv` | 5 453 rows, 316 districts, 10 states |
| `lulc/mask_rabi3.tif`, `mask_rabi35.tif` | 6.92% / 21.72%, EPSG:4326, 12420×10118 |

### Known gaps
- **Belt 2022-23 missing** (17/18). Extractor exits with code 0, no error, no `done` line —
  undiagnosed. MODIS data for the window exists (verified: 6 VI, 13 GPP, 13 ET images).
- **ERA5 SM layers 3–4 never extracted** — one line in `download.py`.
- **NRSC LULC is licence-restricted** (Govt-to-Govt). Do **not** redistribute the `.tif`
  files or serve them from the dashboard. Cite: *LULC 250k, National Remote Sensing Centre,
  ISRO, Government of India, Hyderabad.*
- **CCE microdata not obtained** (`gces.dac.gov.in`, Angular SPA, manual download). The only
  identified route to raising the 0.24 ceiling itself.
- **2016-17 LULC raster is on a different grid** (9376×13308) from the other three
  (10118×12420) despite identical bounds — resample before any union.

---

---

# PART III — FIGURE SPECIFICATIONS FOR PUBLICATION

Each figure below is drawable directly from this document — every label, number and data
source is given. Target: **Q1 journal, double-column**. Conventions in §12.0 apply to all.

## 12.0 Global drawing conventions

| Property | Value |
|---|---|
| Canvas | 180 mm wide (double-col) / 88 mm (single-col); height as stated per figure |
| Export | Vector PDF or SVG; raster only at ≥ 600 dpi |
| Body font | Sans-serif (Arial / Helvetica / Inter), 8 pt; axis ticks 7 pt; panel letters 9 pt **bold** |
| Panel letters | **(a) (b) (c)** — top-left, outside the axes |
| Line weights | Boxes 0.75 pt · arrows 1.0 pt · axes 0.5 pt · gridlines 0.25 pt, light grey |
| Measured vs proposed | **Solid** border = measured · **dashed** border = proposed/not yet run |
| Accessibility | No red/green as the sole distinction; every colour pairs with a shape, fill-pattern or direct label |

**Semantic colour map** (use consistently across all figures):

| Role | Hex | Used for |
|---|---|---|
| Data / input | `#E8EEF4` fill, `#5B7C99` border | raster + tabular sources |
| Processing | `#EAF0E6` fill, `#6B8E4E` border | masking, reduction, harmonisation |
| Model | `#1D4E89` fill, white text | estimators (Ridge, Trend, β) |
| Predictable stratum | `#1D4E89` | `S(s)` and `β_d·S(s)` |
| Weak stratum | `#C9A227` | `L(d,s)` |
| Irreducible | `#8A8A8A` | `ε(d,s)`, label error |
| Negative result | `#B4473B` | failed levers |
| Positive result | `#2E7D5B` | pretraining gain, best model |

---

## 12.1 FIGURE 1 — Study area and data pipeline
*Double column · 180 × 95 mm · 3 panels*

**Purpose:** establish geography, temporal coverage, and how raw observations become 24
features. This is the reader's orientation figure.

### Panel (a) — Study area, 60 × 95 mm
- Gujarat state outline, **33 district polygons** from `data/boundaries/gujarat_districts.geojson`
- Choropleth: mean wheat area 2005-06…2022-23, sequential blue, 5 classes
- Hatch (not colour) the **2 excluded districts** (< 1 000 ha `MIN_AREA`); legend entry "excluded, < 1 000 ha"
- Label the 6 largest by wheat area: Ahmadabad (1 401 km²), Sabar kantha (842), Kheda (759), Banas kantha (679), Mahesana (666), Aravalli (628)
- **Inset:** India outline, Gujarat filled, the 5 belt states for transfer (UP, MP, Punjab, Haryana, Rajasthan) in a second tone
- Scale bar, north arrow, "EPSG:4326"

### Panel (b) — Season timeline, 120 × 32 mm
Horizontal axis 1 Oct → 30 Apr.

```
 Oct 1      Nov 1      Dec 1      Jan 1   Jan 15        Mar–Apr
   ├─ oct ───┼─ nov ───┼─ dec ───┼ jan15 ─┤                 │
   │  0.5    │  1.5    │  2.5    │  3.25  │                 │
   └─────── OBSERVED (4 windows) ─────────┤                 │
   sowing ──────── tillering ──── jointing▲ heading ── grain fill ── HARVEST
                                   FORECAST          │
                                   ISSUED         ~110 d
```
- Shade observed region light; leave post-cutoff **white with a dashed boundary** = unobserved
- Vertical red rule at 15 Jan, label **"Forecast issued · 110-day lead"**
- Annotate under the growth bar: *"yield-determining phase (anthesis, grain fill) lies entirely after the cutoff"*
- Show `T_MID` values 0.5 / 1.5 / 2.5 / 3.25 beneath each window

### Panel (c) — Data → feature pipeline, 120 × 58 mm
Left-to-right flow, 4 columns:

```
 SOURCES                 MASK & REDUCE            HARMONISE            FEATURES
┌──────────────┐        ┌───────────────┐       ┌────────────┐      ┌──────────┐
│MOD13A1  500m │───┐    │ cropland mask │       │ PARENT fold│      │ 24 feat. │
│ NDVI, EVI    │   │    │ ESA lc_40 10m │       │ 8 children │      │          │
├──────────────┤   │    │               │       │ area-wtd   │      │ 3 level  │
│MOD17A2HGF    │───┼───▶│ zonal reduce  │──────▶│ w=km²×lc40 │─────▶│ 5 cutoff │
│ GPP          │   │    │ mean, sd, med │       │            │      │ 5 cumul. │
├──────────────┤   │    │ p10, p90      │       │ MIN_AREA   │      │ 3 growth │
│MOD16A2GF     │───┤    │ @500m, ts=4   │       │ 1000 ha    │      │ 2 phenol.│
│ ET, PET      │   │    └───────────────┘       │            │      │ 6 static │
├──────────────┤   │    4 windows × 33 dist.    │ 471 rows   │      │ 1 lag    │
│ERA5 / CHIRPS │───┘    = 147 columns           └────────────┘      └──────────┘
├──────────────┤                                                          │
│SoilGrids,DEM │────────── static, never detrended ───────────────────────┘
└──────────────┘
```
- Annotate the arrow into FEATURES: **`prepare()` — per-district detrending of every non-static feature**
- Footnote: *"Detrending at this step is why cropland-mask choice has no effect — see Fig. 4c"*

**Data:** `data/boundaries/`, §2.1–2.4, §3.1.

---

## 12.2 FIGURE 2 — Variance decomposition and the predictability ceiling ⭐
*Double column · 180 × 70 mm · 4 panels*

**This is the paper's central figure.** It establishes the ceiling that justifies everything.

### Panel (a) — Variance partition, 42 × 60 mm
Single stacked bar, total = 0.1240 (sd 0.352 t/ha):

| Segment | Share | Colour | Label |
|---|---|---|---|
| Shared seasonal shock | **23.7%** | `#1D4E89` | "visible from orbit" |
| District-specific | **76.3%** | `#8A8A8A` | "invisible from orbit" |

- Horizontal dashed line + right-margin annotation: **"⇒ anomaly R² ceiling ≈ 0.24"**
- Caption formula: `share = Var(E[anom | season]) / Var(anom)`

### Panel (b) — Aggregation test, 42 × 60 mm
Grouped bar, y = anomaly sd (t/ha):

| Bar | Value | Style |
|---|---|---|
| District | 0.352 | solid `#5B7C99` |
| State (observed) | **0.199** | solid `#1D4E89` |
| State if independent | 0.20→**0.071** | open bar, dashed outline |

Correct framing: observed ratio **0.57** vs **0.20 = 1/√26** expected under independence.
Plot the two *ratios* as a secondary annotation, or show sd bars with ratio labels above.
- Annotation: **"0.57 ≫ 0.20 ⇒ genuine common shock"**

### Panel (c) — Label derivation, 42 × 60 mm
Histogram of `|area × yield − production| / production`, log-x.
- Vertical lines at median **0.085%**, p90 **0.170%**, max **0.36%**
- Annotation: **"yield is derived arithmetic, not independent measurement ⇒ CCE sampling error enters the target directly"**

### Panel (d) — Capture against ceiling, 42 × 60 mm
Horizontal bullet/progress bar, x = anomaly R², 0 → 0.30:
- Grey track to 0.24, labelled **"measured ceiling"**
- Fill to 0.135 (baseline) in `#5B7C99`, extension to **0.168** in `#2E7D5B`
- Marker at 0.24; annotation **"68% of visible signal captured"**
- Dashed bracket 0.20–0.28 = proposed-design target

**Data:** `why_hard.py` output, §4.0.

---

## 12.3 FIGURE 3 — Proposed architecture ⭐
*Double column · 180 × 150 mm · single integrated diagram*

**The method figure.** Five stages, top to bottom. **Dashed borders throughout** — this is
proposed, not yet validated.

```
╔═ INPUT ════════════════════════════════════════════════════════════════════╗
║  District panel  471 × 24          Belt panel  9 states × 18 seasons       ║
╚═════════════════════════╤═════════════════════════╤════════════════════════╝
                          ▼                         │
╔═ STAGE 0 · DECOMPOSITION ══════════════════════╗   │   fitted on TRAIN
║  trend(d,s) = a_d + b·t                        ║   │   seasons only,
║  anom(d,s)  = y − trend                        ║   │   inside every fold
║  S(s) = Σ_d A(d,s)·anom / Σ_d A(d,s)           ║   │
║  L(d,s) = anom − β_d·S(s)                      ║   │
╚════════╤═══════════════════════════════╤═══════╝   │
         │ S(s)                          │ L(d,s)    │
         ▼                               │           ▼
╔═ STAGE 1 · STATE SHOCK ═══════════╗    │   ╔═ pretraining ═══════╗
║  Ridge on area-wtd aggregates     ║◀───┼───║ 162 belt state-rows ║
║  + deep SM L3/L4, depletion  NEW  ║    │   ║ well-posed HERE §7.1║
║  SNR 0.57   target R² 0.45–0.60   ║    │   ╚═════════════════════╝
╚════════╤══════════════════════════╝    │
         │ Ŝ(s)                          │
         ▼                               │
╔═ STAGE 2 · SENSITIVITY β_d ═══════╗    │
║  β_d^ols = Σ anom·S / Σ S²        ║    │
║  w_d = τ²/(τ²+se_d²)              ║    │
║  β_d = w_d·β^ols + (1−w_d)·1.0    ║    │
║  GUARDS: n_d<10 ⇒ 1.0 ; [0.3,2.0] ║    │
╚════════╤══════════════════════════╝    │
         │ β_d                           ▼
         │                      ╔═ STAGE 3 · LOCAL ════════╗
         │                      ║  Ridge on residual feats ║
         │                      ║  EXPECTED WEAK           ║
         │                      ║  if R²≲0.05 ⇒ L̂ := 0     ║
         │                      ╚═══════╤══════════════════╝
         └──────────┬───────────────────┘
                    ▼
╔═ STAGE 4 · RECOMPOSE ══════════════════════════════════════════════════════╗
║  ŷ(d,s) = trend(d,s) + β_d·Ŝ(s) + L̂(d,s)                                   ║
║  Var(ŷ) = β_d²·Var(Ŝ)  +  Var(L̂)  +  σ²_ε                                  ║
║           forecast unc.   local      label floor                           ║
║  conformal PI: q_α = Quantile_{⌈(n+1)α⌉/n}(|y−ŷ|_LOYO)                     ║
╚════════════════════════════════════════════════════════════════════════════╝
```

**Drawing notes**
- Colour-code the three decomposition terms by stratum throughout: `β_d·S` blue, `L` gold, `ε` grey
- Right gutter: a thin vertical bar annotated **"LOYO fold boundary — every estimator refit inside"**
- Tag Stage 1 and Stage 2 with small badges: "SNR 0.57" and "estimated, not predicted"
- Mark the two **NEW** inputs (deep SM, depletion) with a filled dot and a legend entry

**Data:** §6.

---

## 12.4 FIGURE 4 — Six controlled negative results ⭐
*Double column · 180 × 110 mm · 4 panels*

**The contribution most reviewers will value.** All under identical LOYO, n = 471.

### Panel (a) — Lever effect sizes, 88 × 50 mm
Horizontal diverging bar, x = Δ anomaly R² vs baseline 0.135, zero line emphasised:

| Lever | Δ R² | Colour |
|---|---|---|
| Top-5 pretraining | **+0.027** | `#2E7D5B` |
| Rabi mask (3+5) | +0.005 | `#2E7D5B` |
| ERA5 weather + SM L1 | ~0.000 | `#8A8A8A` |
| Per-district slopes (guarded) | −0.017 | `#B4473B` |
| LSTM | −0.081 | `#B4473B` |
| CNN1D | −0.106 | `#B4473B` |

Annotation: **"six independent levers · one gain of +0.027"**

### Panel (b) — Capacity vs skill, 88 × 50 mm
Scatter, x = log₁₀(parameters or effective complexity), y = anomaly R²:

| Model | Params | R² |
|---|---|---|
| Ridge | 24 | **0.152** |
| Mixed-effects | ~60 | 0.045 |
| LightGBM | ~2 400 | 0.081 |
| TabPFN | pretrained | 0.123 |
| CNN1D | 293 | 0.029 |
| LSTM | 1 097 | 0.054 |

- Downward trend line; annotation **"skill falls as capacity rises — n = 471"**
- Horizontal dashed line at the 0.24 ceiling

### Panel (c) — Mask ablation, 88 × 50 mm
Twin-axis grouped bar, 3 masks:

| Mask | Coverage | corr(mask, wheat area) | anomaly R² |
|---|---|---|---|
| ESA lc_40 | 60.5% | 0.375 | 0.1347 |
| NRSC class 3 | 6.9% | **0.452** | 0.1375 |
| NRSC class 3+5 | 21.7% | 0.398 | **0.1398** |

- Left axis correlation (bars), right axis anomaly R² (markers + connecting line)
- Annotation: **"mask quality improved (corr 0.375 → 0.452); district skill did not (ΔR² = +0.005) — `prepare()` already removes per-district level"**
- Second annotation, state scale: **"same mask, +0.029 state anomaly R² (0.128 → 0.157) — the aggregate is not per-district detrended (§7.4)"**; plot the state R² as a third marker series so the district/state divergence is visible in one panel
- Inset thumbnail: the two mask rasters side by side at 6.9% vs 21.7% coverage

### Panel (d) — The trend-specification trap ⚠️, 88 × 50 mm
**Two bars per variant**, deliberately showing the contradiction:

| Variant | RMSE | anomaly R² |
|---|---|---|
| Pooled slope | 0.357 | 0.135 |
| Shrunk, guarded | 0.356 | 0.118 |
| Shrunk, **unguarded** | **0.335** ↓ | **0.042** ↓ |

- RMSE bars one colour, R² markers another; connect the unguarded pair with a bracket
- Annotation: **"RMSE improves 6.3% while anomaly R² collapses to 0.042 — the trend absorbs signal. Dang (n=8) fits −0.2475 t/ha/yr; Gir Somnath (n=9) fits +0.2605."**
- Small inset: slope distribution before vs after guards (unguarded spread −0.25…+0.26; guarded 0.0156…0.0539 around pooled 0.0302)

**Data:** `outputs/{ab_masks,dl_arm,transfer_loyo_top5,loyo_shrunk}.csv`, §4.1–4.6.

---

## 12.5 FIGURE 5 — Transfer learning behaviour
*Single column · 88 × 70 mm · 2 panels*

### Panel (a) — Weight response curve, 88 × 38 mm
x = Gujarat replication weight w (6, 12, 20, 30), y = anomaly R²:

| w | R² |
|---|---|
| 6 | 0.151 |
| 12 | 0.165 |
| 20 | **0.168** |
| 30 | **0.168** |

- Horizontal dashed line at Gujarat-only 0.135
- Shade the plateau region w ≥ 20; annotation **"rises then plateaus — real effect, not a tuned one"**
- Second series, dashed red: all-10-state pool, which goes **negative**

### Panel (b) — Why all-10 failed, 88 × 32 mm
Paired horizontal bars, feature→anomaly correlation, Gujarat vs belt:

| Feature | Gujarat | Belt |
|---|---|---|
| `gpp_cum` | +0.381 | +0.215 |
| `et_ratio_last` | +0.193 | +0.155 |

Annotation: **"belt coupling ≈ half Gujarat's ⇒ negative transfer when pooled at district level"**

**Data:** §4.1.

---

## 12.6 FIGURE 6 — Validation protocol
*Single column · 88 × 60 mm*

**Schematic, no data.** Pre-empts the reviewer's first methodological question.

```
          2005-06 ──────────────────────────────────── 2022-23
fold  1   ██ ███████████████████████████████████████████   ■ = test
fold  2   ███ ██████████████████████████████████████████   █ = train
fold  3   ████ █████████████████████████████████████████
   ⋮                            ⋮
fold 18   ██████████████████████████████████████████ ███
```

Right-hand callout box listing what is **refit inside every fold**:
```
· Trend  (a_d, b)
· per-feature detrending  (24 × Trend_c)
· StandardScaler
· S(s) scaling            [proposed]
· β_d                     [proposed]
Hyperparameters FIXED a priori — no inner search, no selection leakage.
Belt rows for season s excluded when s is held out.
```

Footnote: *"Forward-chaining (train on s < k) is the harsher operational estimate; under it
no learner beats the trend baseline. Reported, not optimised."*

---

## 12.7 FIGURE 7 — Results and ceiling attainment
*Double column · 180 × 60 mm · 2 panels*

### Panel (a) — Model comparison, 110 × 50 mm
Horizontal bars, anomaly R², sorted descending. Baselines in grey, learners in blue, best in green:

| Model | anomaly R² | RMSE |
|---|---|---|
| **Ridge + top-5 pretrain** | **0.168** | 0.351 |
| Ridge | 0.152 | 0.354 |
| Ensemble | 0.149 | 0.354 |
| TabPFN | 0.123 | 0.360 |
| LightGBM | 0.081 | 0.368 |
| LSTM | 0.054 | 0.374 |
| Mixed-effects | 0.045 | 0.376 |
| CNN1D | 0.029 | 0.379 |
| Trend (baseline) | 0.000 | 0.384 |
| Persistence | −0.150 | 0.412 |
| Climatology | −0.150 | 0.412 |

- Vertical dashed line at the **0.24 ceiling**, labelled
- Second dashed line at 0 = trend baseline

### Panel (b) — Per-season error, 70 × 50 mm
Line chart, x = 18 held-out seasons, y = RMSE (t/ha):
- Series: best model, Trend, Persistence (dashed)
- Annotate the worst fold (2012-13, Trend RMSE 0.586) and best (2020-21, 0.189)

**Data:** `dashboard/metrics.json`, `outputs/loyo_pretrain_w20.csv`.

---

## 12.8 Optional FIGURE 8 — β_d sensitivity map *(after Stage 2 runs)*
*Single column · 88 × 80 mm*

Choropleth of Gujarat, 31 districts, diverging scale centred on β = 1.0:
- `β_d < 1` blue — buffered (irrigated, deep soil)
- `β_d > 1` orange — amplified (rainfed, shallow soil)
- Hatch the 8 districts held at β = 1.0 by the `n_d < 10` guard
- Inset scatter: `β_d` vs `irr_frac_lag`, with fitted line and R²

**This map is publishable independently of forecast skill** — it is the transferability
parameter Narimani 2026 names as the field's open problem, made explicit.

---

## 12.9 Table specifications

**TABLE 1 — Data sources.** Columns: Source · Product ID · Native resolution · Temporal
coverage · Variables · Role. 12 rows from §2.1.

**TABLE 2 — Feature dictionary.** Columns: Name · Formula · Type · Detrended? · Rationale.
24 rows from §3.1. The `Detrended?` column is load-bearing — it explains Fig. 4c.

**TABLE 3 — Ablation results.** Columns: Configuration · RMSE · rRMSE% · MAPE% · anomaly R² ·
absolute R² · Δ vs baseline. One row per lever, §4.7.

**TABLE 4 — Hyperparameters.** Verbatim from Appendix C. Required for reproducibility.

**TABLE 5 — Falsification criteria.** Columns: Test · Threshold · Outcome. From §8, with the
Outcome column left blank until Stage 1 runs — filling it honestly, either way, is the point.

---

## 12.10 Figure-to-claim mapping

| Figure | Supports claim | Section |
|---|---|---|
| 1 | Data and lead-time constraint are as stated | §1–3 |
| **2** | **A measured ceiling of ≈ 0.24 exists and is label-driven** | §4.0 |
| **3** | **The proposed decomposition is well-specified** | §5–6 |
| **4** | **Six controlled negatives; capacity does not help** | §4.1–4.6 |
| 5 | Transfer gain is real but acts as a regulariser | §4.1 |
| 6 | Validation is leakage-free | §1.5 |
| 7 | Where the model sits against the ceiling | §4.7 |
| 8 | β_d is interpretable and physically grounded | §6 Stage 2 |

**Minimum set for a short-format Q1 submission:** Figures **2, 3, 4** plus Tables 2 and 3.
Those four carry the ceiling, the method, and the negative results — the paper's three
contributions.

---

## 11. Publication framing

Four contributions, strongest first:

**1. The measured ceiling.** 23.7% shared / 76.3% district-specific, with label-derivation
evidence (`area×yield − production` agreeing to 0.085% median) and the aggregation test
(0.57 vs 0.20 expected under independence). **No paper reports a cross-validated detrended
district-level anomaly R² for Indian wheat.** Most report absolute R² — one 2026 paper
reaches 0.97 by including total production as a feature, which is leakage.

**2. Six controlled negatives.** Pretraining, rabi masking, per-district trends, ERA5+SM,
LSTM, CNN — identical LOYO, same 471 rows. Explains *why* published architectures do not
transfer to district-scale Indian wheat, which Narimani 2026 names as the field's central
open problem.

**3. The trend-specification trap (§4.3).** Unguarded per-district slopes manufacture a 6.3%
RMSE improvement that is pure overfit, detectable only because anomaly R² collapses while
RMSE improves. Most papers do not report their trend specification at all. Reusable warning.

**4. Predictability-stratified forecasting.** The positive result, with `β_d` as an
interpretable, physically-grounded transferability parameter.

**Honest headline:** *we are not failing to reach the literature's accuracy; we are measuring
something the literature mostly avoids measuring.*

---

## Appendix A — Reproducing every number in this document

```bash
python why_hard.py                                   # §4.0
python run_notebook_transfer.py --weight 20 --models Ridge   # §4.1
python dl_arm.py --epochs 400 --seeds 5              # §4.2
python test_shrunk.py                                # §4.3
python ab_masks.py --models Ridge                    # §4.4  (district; see trap note in §4.4)
python trend_shrunk.py --demo                        # shrinkage self-check
python build_rabi_mask.py --demo                     # mask self-check
```

Outputs: `outputs/{ab_masks,dl_arm,transfer_loyo_top5,loyo_pretrain_w20,loyo_shrunk}.csv`

## Appendix B — Metric conventions

- **RMSE, rRMSE, MAE, MAPE** → lower is better. **R²** → higher is better.
- **anomaly R² is the headline.** Absolute R² reported only to show the gap.
- `rRMSE = 100·RMSE/ȳ` · `anomaly R² = 1 − Σ(a−â)²/Σ(a−ā)²` where `a = y − trend`.
- **Anomaly R² is NOT comparable across runs that refit the trend** — a different trend
  changes the denominator. The all-state pool showed R² 0.094 while being *worse* on RMSE.
  When comparing pooled vs non-pooled, re-base onto a common trend (as
  `dashboard/prepare_data.py` does) or compare RMSE.

## Appendix C — Hyperparameters

```
Ridge        alpha = 30.0, inside StandardScaler pipeline
LightGBM     lr 0.03, n_estimators 300, num_leaves 8, min_child_samples 20,
             subsample 0.8 (freq 1), colsample_bytree 0.7, reg_lambda 1.0
TabPFN       n_estimators 4, device cpu
Transfer     weight w = 20 (Gujarat replication factor)
Shrinkage    min_n = 10, cap = 3·|b_pooled|
Conformal    80% ±0.415 t/ha, 90% ±0.564 t/ha (pretrained model, LOYO-calibrated)
SEED         0 everywhere; DL arm averages seeds 0–4
```
