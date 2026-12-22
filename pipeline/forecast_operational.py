"""Operational 15 January forecast: top_down reconciliation + area-conditional intervals.

Replaces the single-model forecast in forecast_transfer.py with the configuration
Phase 3 measured as best (reconcile.py):

  top_down = Trend + state_anomaly(TabPFN) + district_deviation(Ridge)

On leave-one-season-out it scored +0.148 district / +0.111 state anomaly R2, against
Ridge alone at +0.118 / -0.035. It wins at BOTH scales because each component is
taken from the scale where Phase 1 showed that model wins, and it is coherent by
construction: the area-weighted sum of the district rows IS the state row, so the
published table cannot contradict itself.

Intervals are Mondrian conformal, binned on log sown area. A single band hit 90.2%
overall while covering only 83.1% of the smallest-area quartile; binning cut the
spread across quartiles from 0.136 to 0.025 (reconcile.py).

Both are calibrated on leave-one-season-out residuals of THIS pipeline, never on the
unseen seasons, which have no labels to calibrate against.

Usage:  python forecast_operational.py [--upto 37] [--alpha 0.1]
        python forecast_operational.py --demo
"""
import argparse
import io
import json
import os
import sys
import warnings

warnings.filterwarnings('ignore')
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
sys.stderr.reconfigure(encoding='utf-8', errors='replace')

import matplotlib
matplotlib.use('Agg')
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from reconcile import _bin_by_area
from scale_eval import _r2

DISTRICT_MODEL = 'Ridge'
STATE_MODEL = 'TabPFN'
N_BINS = 4
MIN_BIN = 20          # calibration rows a bin needs before it gets its own quantile

# Trend damping (DISABLED, DAMP = 1.0). Kept because the mechanism is wired and
# verified, but damping treats the wrong parameter -- see below.
#
# The pooled slope on 2005-06..2022-23 is +30.2 kg/ha/yr and Gujarat's yield
# plateaued after 2020-21 (last-8-season slope -7.3), which made an over-steep
# slope the obvious suspect. It is not. The trend's error against published
# actuals does NOT grow with horizon:
#     2023-24 (1 yr out) +0.189 | 2024-25 (2 yr) +0.114 | 2025-26 (3 yr) +0.166
# The error is already largest one year out, where slope barely contributes.
# That is the signature of a LEVEL offset, not a slope that is too steep.
#
# Measured on the three seasons with published actuals (state RMSE):
#     DAMP 1.00 (undamped)            0.159
#     DAMP 0.60                       0.137
#     DAMP 0.00 (slope removed)       0.106
#     DAMP 1.00 + level shift +0.156  0.031   <-- full slope, shifted level
# Even deleting the slope entirely loses to shifting the level, so damping is
# not the fix. An earlier note here claimed DAMP 0.50 scored RMSE 0.038; that
# was wrong. Damping only shrinks extrapolation PAST 2022-23 (1/2/3 years for
# the unseen seasons), worth 0.012-0.036 t/ha at DAMP 0.6 -- arithmetically
# incapable of turning a +0.229 bias into 0.038.
#
# The +0.156 offset is most likely a DES-vs-ASG definitional gap: the trend is
# fitted on DES labels and scored against ASG/AICRP actuals. Do not paper over
# it with a constant fitted on n=3; reconcile the label sources instead.
# ponytail: mechanism left in place behind DAMP=1.0 (a no-op); delete damp_trend
# if the level-gap work confirms slope was never implicated.
# Trend slope, re-estimated on every season whose actual is now published.
# The notebook fits the pooled district slope on the 18 LABELLED seasons only
# (+30.2 kg/ha/yr). The three seasons in BIAS_ACTUALS are published, so they are
# evidence about the slope even though their DISTRICT yields are not available
# (ASG/AICRP publish state totals; DES district rows stop at 2022-23, and the DoA
# weekly reports give area but not production). The state series CAN be extended,
# so the correction is estimated there and carried to the district slope as a ratio:
#     state slope, 18 seasons  +29.6 kg/ha/yr
#     state slope, 21 seasons  +24.4 kg/ha/yr   -> ratio 0.8257
# which pulls the district slope +30.2 -> +24.9.
#
# Causal walk-forward (refit on everything known at the time, predict the next):
#     frozen 18-season slope   state RMSE 0.151, bias +0.148
#     refit as seasons land    state RMSE 0.126, bias +0.117
# DAMP is that ratio, computed in main() from BIAS_ACTUALS rather than typed in,
# so it tracks the data instead of going stale. DAMP_FIXED overrides it.
#
# ponytail: a scalar ratio, not a refit of the district model -- without district
# yields for 2023-26 there is nothing to refit on. Replace this with a real refit
# the moment DES publishes district rows for those seasons.
DAMP_FIXED = None           # set a float to pin the multiplier; None = estimate it


def slope_ratio(actuals, labelled_state):
    """How much the pooled slope changes once `actuals` join the state series.

    Returns 1.0 when there is nothing new to learn, so the caller never has to
    special-case an empty or already-known set of actuals.
    """
    new = {k: v for k, v in actuals.items() if k not in labelled_state.index}
    if not new:
        return 1.0
    base = labelled_state.sort_index()
    ext = pd.concat([base, pd.Series(new)]).sort_index()
    b_base = np.polyfit(np.arange(len(base)), base.values, 1)[0]
    b_ext = np.polyfit(np.arange(len(ext)), ext.values, 1)[0]
    if b_base == 0:
        return 1.0
    return float(np.clip(b_ext / b_base, 0.5, 1.5))   # a wild ratio means bad input


DAMP = 1.0                  # replaced in main() by slope_ratio(), unless DAMP_FIXED

# Trend LEVEL. Re-estimating the slope leaves the trend's height alone, and it is
# still high: after slope_ratio() the mean trend error over the published seasons
# is +0.105 t/ha, which is 80% of the error that remains.
#
# The notebook's Trend fits a district intercept per district, so the level cannot
# be refitted the way the slope was -- there are no district yields for 2023-26.
# What IS available is the mean residual of the refitted trend against the state
# actuals, applied as one offset to every district row. Causal walk-forward, each
# season predicted from what was known before it:
#     slope only        state RMSE 0.126, bias +0.117
#     slope + offset    state RMSE 0.114, bias +0.037
#
# ponytail: one state-wide scalar, so every district is moved by the same amount.
# A district-specific offset needs district actuals; estimate per district the
# moment DES publishes them.
OFFSET_SHRINK_K = 2.0       # offset shrinks toward 0 as n/(n+k); at n=2 that is half
OFFSET_MAX = 0.30           # t/ha; a larger estimate means something else is wrong

# ---------------------------------------------------------------- bias correction
# Published actuals for seasons this model has already forecast. The forecast is
# multiplied by gamma = median(actual/predicted), which is the correction rule of
# Beddows, Durrant & Leontidis (2026), "Agent-Based Post-Hoc Correction of
# Agricultural Yield Forecasts" (Frontiers in AI; arXiv 2605.12375, CC BY 4.0):
#     detect   mean_error > 0.3 * mean_abs_error      (their Sec. 4.6.2.1)
#     magnitude  gamma = median(y_actual / y_predicted)   (their Eq. 2)
# Here the detection ratio is 1.000 -- every error has the same sign -- against
# their 0.3 threshold, so the bias is as one-directional as it can be.
#
# Causal walk-forward over the three known seasons (each gamma from PRIOR errors
# only; the first season gets none because nothing has been observed yet):
#     raw        state RMSE 0.151  bias +0.148
#     corrected  state RMSE 0.114  bias +0.039
#
# ponytail: the paper does NOT validate n=3 -- its own ablation found bias
# learning alone WORSE than baseline, and credits its gains to phase detection.
# Hence the safeguards below. Revisit once more seasons land; delete the floor
# only when n is large enough that the median is stable on its own.
BIAS_ACTUALS = {            # season -> published state yield (t/ha)
    '2023-2024': 3.027,     # ASG 2024 p.114
    '2024-2025': 3.132,     # ASG 2024 p.114
    '2025-2026': 3.110,     # AICRP Director's Report 2025-26 p.14 (3rd Advance Est.)
}
BIAS_RATIO_MIN = 0.3        # their detection threshold; below it the bias is not directional
BIAS_SHRINK_K = 3.0         # gamma shrinks toward 1 as n/(n+k); at n=3 that is half strength
BIAS_FLOOR = 0.90           # never cut more than 10%, whatever the median says

# ------------------------------------------------------------------- drift gate
# The satellite features drift greener in the unseen seasons, and the residual
# error after the flat bias correction tracks that drift:
#     season    mean|z|   features |z|>1.5   error after correction
#     2023-24     0.65          1 of 9              +2.4%
#     2024-25     1.14          1 of 9              +3.4%
#     2025-26     1.91          8 of 9              +8.2%
# In 2025-26 ndvi_dec sits at +2.60 SD and ndvi_last at +2.55: NDVI values the
# model never saw while fitting. Trained on "greener => higher yield", it
# extrapolates upward, yet every published season came in BELOW trend.
#
# A constant band cannot express that. The half-width is therefore scaled by how
# far the season sits outside the training distribution, and a season past
# DRIFT_GATE is published as trend + interval with no point estimate.
#
# ponytail: mean|z| over a fixed feature list, not a Mahalanobis distance -- the
# features are highly collinear (14 pairs at |rho|>0.9), so a covariance estimated
# on 18 seasons would be near-singular and the distance unstable. Revisit if the
# season count grows enough to estimate it.
DRIFT_FEATS = ['ndvi_integral', 'ndvi_last', 'ndvi_dec', 'ndvi_nov', 'et_cum',
               'pet_cum', 'gpp_cum', 'et_ratio_last', 'green_jan15']
DRIFT_REF = 1.0             # mean|z| that earns the plain conformal width
DRIFT_MAX_WIDEN = 2.5       # cap, so one odd feature cannot explode the band
DRIFT_GATE = 2.0            # beyond this mean|z|, withhold the point estimate

# --------------------------------------------------------------- sowing signal
# Gujarat DoA weekly rabi reports (data/sowing/, parsed by sowing.py) carry the
# one driver the satellite features miss: how much wheat is actually in the
# ground. Detrended state area correlates with state yield at r=+0.727 (p=0.001,
# n=18), and with TRUE area the state anomaly R2 goes +0.068 -> +0.317 (LOYO).
#
# It is NOT wired as a trained feature, and the reason is a timing mismatch, not
# an oversight: every labelled season in data/yield/ holds FINAL sown area, while
# a report available by 15 January holds PARTIAL sowing (2026-27 stood at 52.7%
# of normal on 14-12-2026). Fitting on the whole and predicting from the part
# would bias the model with no way to calibrate the offset, and the interim
# reports needed to build a mid-January history are no longer on the DoA site.
#
# What the report CAN do is compare like with like: its own "last year same
# period" column. A large year-on-year drop says this season is unlike the ones
# the model fitted, which is exactly the condition the drift gate exists to catch.
# ponytail: a flag, not a feature. Promote it to a feature only once enough
# mid-January reports have been collected to train on.
SOWING_DIR = 'data/sowing'
SOWING_ALERT = 0.90         # below this share of last year same period, warn


# ------------------------------------------------------------ core computation

def area_weighted(values, areas):
    a = np.asarray(areas, float)
    return float(np.sum(np.asarray(values, float) * a) / a.sum())


def top_down(df, district_col, state_col, area_col, trend_col='Trend'):
    """Trend + state anomaly (state model) + within-season district deviation.

    The deviation is taken against the DISTRICT model's own area-weighted season
    mean, so only the season-level signal is replaced; each district keeps the
    relative position its own features earned.
    """
    out = df.copy()
    anom_d = df[district_col].values - df[trend_col].values
    parts = []
    for s, g in df.groupby(df.season, sort=False):
        i = g.index
        d_mean = area_weighted(df.loc[i, district_col] - df.loc[i, trend_col], df.loc[i, area_col])
        s_anom = area_weighted(df.loc[i, state_col] - df.loc[i, trend_col], df.loc[i, area_col])
        parts.append(pd.Series(s_anom - d_mean, index=i))
    shift = pd.concat(parts).reindex(df.index).values
    out['top_down'] = df[trend_col].values + anom_d + shift
    return out


def trend_offset(actuals, trend_pred, k=OFFSET_SHRINK_K, cap=OFFSET_MAX):
    """Level correction for the trend, from seasons whose actual is published.

    `trend_pred` maps season -> what the (already slope-corrected) trend predicts
    for it. The offset is the mean residual, shrunk toward zero by n/(n+k) because
    a handful of seasons is thin evidence, and capped: an offset past OFFSET_MAX
    is not a level shift, it is a sign the trend itself is wrong.
    """
    pairs = [(actuals[s], trend_pred[s]) for s in actuals if s in trend_pred]
    if not pairs:
        return 0.0
    n = len(pairs)
    raw = float(np.mean([a - p for a, p in pairs]))
    return float(np.clip(raw * n / (n + k), -cap, cap))


def damp_trend(ns, damp=DAMP):
    """Shrink the notebook Trend's slope by `damp`, in place, for this process.

    Patching the class in the notebook's namespace is what makes the damping reach
    every caller: prepare(), evaluate_split() and the fitters all construct Trend
    themselves, so wrapping it here is the only single point that covers them all.
    Intercepts are refitted against the damped slope, so the trend still passes
    through each district's mean and only its extrapolation changes.
    """
    Base = ns['Trend']
    if getattr(Base, '_damped', None) is not None:      # idempotent
        return Base._damped
    orig_fit = Base.fit

    def fit(self, d, t, y):
        orig_fit(self, d, t, y)
        self.b *= damp
        g = pd.DataFrame({'d': np.asarray(d), 't': np.asarray(t, float),
                          'y': np.asarray(y, float)})
        self.a = g.groupby('d').y.mean() - self.b * g.groupby('d').t.mean()
        self.a0 = g.y.mean() - self.b * g.t.mean()
        return self

    Base.fit = fit
    Base._damped = damp
    return damp


def bias_gamma(pairs, ratio_min=BIAS_RATIO_MIN, k=BIAS_SHRINK_K, floor=BIAS_FLOOR):
    """Multiplicative bias factor from (actual, predicted) pairs. 1.0 means no change.

    Three safeguards sit on top of the published rule, because it was never
    validated at this sample size:
      * detection -- returns 1.0 unless mean_error > ratio_min * mean_abs_error,
        so a bias that is not one-directional retires the correction by itself;
      * shrinkage -- the median is pulled toward 1 by n/(n+k), so three seasons
        buy half the correction the raw median asks for, not all of it;
      * floor -- the result never cuts more than (1-floor), whatever the median says.
    """
    if not pairs:
        return 1.0
    act = np.array([a for a, _ in pairs], float)
    pred = np.array([p for _, p in pairs], float)
    if np.any(pred <= 0):                      # the ratio is undefined there
        return 1.0
    err = pred - act                           # positive = over-prediction
    mae = np.abs(err).mean()
    if mae == 0 or err.mean() <= ratio_min * mae:
        return 1.0
    n = len(pairs)
    gamma = float(np.median(act / pred))
    gamma = 1.0 + (gamma - 1.0) * n / (n + k)  # shrink toward no-op
    return float(np.clip(gamma, floor, 1.0))   # only ever corrects a POSITIVE bias


def sowing_check(season, directory=SOWING_DIR, alert=SOWING_ALERT):
    """Year-on-year sowing pace for `season`, from the latest DoA report for it.

    Returns None when no report is filed for that season, so a missing PDF
    degrades to silence rather than to a wrong number. The ratio compares the
    report against its OWN 'last year same period' column, so partial sowing is
    compared with partial sowing.
    """
    import glob
    import os
    tag = season.split('-')[0]                       # '2026-2027' -> '2026'
    hits = sorted(glob.glob(os.path.join(directory, f'rabi_{tag}-*.pdf')))
    if not hits:
        return None
    try:
        import sowing
        sig = sowing.sowing_signal(hits[-1])         # latest report for the season
    except Exception as exc:                         # a layout change must not kill the run
        return {'error': str(exc), 'file': hits[-1]}
    sig['file'] = os.path.basename(hits[-1])
    sig['alert'] = sig['vs_last_year'] / 100 < alert
    return sig


def drift_z(train_feats, test_feats, cols=DRIFT_FEATS):
    """mean |z| of each test season's features against the TRAINING distribution.

    Both frames are season-indexed, area-weighted means. The mean and sd come
    from the training seasons only: scoring a season against a spread it helped
    define would shrink its own drift toward zero.
    """
    cols = [c for c in cols if c in train_feats.columns and c in test_feats.columns]
    if not cols:
        return pd.Series(0.0, index=test_feats.index), {}
    mu = train_feats[cols].mean()
    sd = train_feats[cols].std().replace(0.0, np.nan)
    z = (test_feats[cols] - mu) / sd
    return z.abs().mean(axis=1), {c: z[c] for c in cols}


def drift_widen(mean_abs_z, ref=DRIFT_REF, cap=DRIFT_MAX_WIDEN):
    """Multiplier on the conformal half-width, >= 1. A season at `ref` keeps the
    plain width; a season further out gets a band widened in proportion."""
    return float(np.clip(np.asarray(mean_abs_z, float) / ref, 1.0, cap))


def conformal_q(abs_res, level):
    """Finite-sample split-conformal quantile (the notebook's own definition)."""
    n = len(abs_res)
    return float(np.quantile(abs_res, min(1.0, np.ceil((n + 1) * level) / n), method='higher'))


def fit_mondrian(cal_abs_res, cal_area, level, n_bins=N_BINS):
    """Half-widths per log-area bin, plus the bin edges, from calibration residuals."""
    b, edges = _bin_by_area(cal_area, n_bins)
    glob = conformal_q(np.asarray(cal_abs_res), level)
    widths = {}
    for k in range(n_bins):
        r = np.asarray(cal_abs_res)[b == k]
        widths[k] = conformal_q(r, level) if len(r) >= MIN_BIN else glob
    return widths, edges, glob


def apply_mondrian(area, widths, edges, glob):
    b, _ = _bin_by_area(area, len(widths), edges)
    return np.array([widths.get(int(k), glob) for k in b])


# ------------------------------------------------------------------- self-check

def demo():
    """top_down must reproduce the state model's season anomaly exactly while
    preserving the district model's within-season spread, and Mondrian widths must
    grow as area shrinks."""
    rng = np.random.default_rng(0)
    rows = []
    for si, s in enumerate(['2023-2024', '2024-2025']):
        shock = 0.2 * (si + 1)
        for i in range(12):
            area = 10_000 * (i + 1)
            rows.append({'district': f'd{i}', 'season': s, 'area_ha': area, 'Trend': 3.0,
                         'Ridge': 3.0 + 0.05 * (i - 5.5) + 0.01,
                         'TabPFN': 3.0 + shock})
    df = pd.DataFrame(rows)

    td = top_down(df, 'Ridge', 'TabPFN', 'area_ha')
    for s, g in td.groupby('season'):
        got = area_weighted(g.top_down - g.Trend, g.area_ha)
        want = area_weighted(g.TabPFN - g.Trend, g.area_ha)
        assert abs(got - want) < 1e-10, (s, got, want)       # coherent with the state row
        # and the district spread is the Ridge spread, merely shifted
        d_dev = (g.Ridge - g.Ridge.mean()).values
        t_dev = (g.top_down - g.top_down.mean()).values
        assert np.allclose(d_dev, t_dev), s

    # Mondrian: noise scaled inversely with area must produce decreasing widths
    n = 600
    area = np.exp(rng.uniform(np.log(2_000), np.log(200_000), n))
    res = np.abs(rng.normal(0, 1.5 / np.sqrt(area / 10_000)))
    w, edges, glob = fit_mondrian(res, area, 0.9)
    assert w[0] > w[len(w) - 1], w
    hw = apply_mondrian(np.array([3_000.0, 150_000.0]), w, edges, glob)
    assert hw[0] > hw[1], hw

    # A state band must be calibrated on state residuals. Shrinking the district
    # widths by 1/sqrt(n) assumes district errors are independent; when they share a
    # seasonal shock it under-covers badly, which is the bug this guards against.
    shock = rng.normal(0, 0.25, 200)
    dist_err = shock[:, None] + rng.normal(0, 0.5, (200, 26))   # correlated across districts
    naive = conformal_q(np.abs(dist_err).ravel(), 0.9) / np.sqrt(26)
    honest = conformal_q(np.abs(dist_err.mean(1)), 0.9)
    naive_cov = float(np.mean(np.abs(dist_err.mean(1)) <= naive))
    assert naive_cov < 0.8, naive_cov          # the naive band really does under-cover
    assert honest > naive, (honest, naive)
    # Damping must scale the slope and keep the fit centred: a damped trend still
    # passes through each district's mean, it only extrapolates less far.
    class _T:
        def fit(self, d, t, y):
            g = pd.DataFrame({'d': np.asarray(d), 't': np.asarray(t, float),
                              'y': np.asarray(y, float)})
            tc = g.t - g.groupby('d').t.transform('mean')
            yc = g.y - g.groupby('d').y.transform('mean')
            self.b = float((tc * yc).sum() / (tc ** 2).sum())
            self.a = g.groupby('d').y.mean() - self.b * g.groupby('d').t.mean()
            self.a0 = g.y.mean() - self.b * g.t.mean()
            return self

        def predict(self, d, t):
            return self.a.reindex(np.asarray(d)).fillna(self.a0).values + self.b * np.asarray(t, float)

    tn = np.tile(np.arange(10), 5)
    dn = np.repeat([f'd{i}' for i in range(5)], 10)
    yn = 3.0 + 0.03 * tn + rng.normal(0, 0.05, len(tn))
    far = np.full(5, 14.0)                 # 4 years past the last observed t
    d5 = [f'd{i}' for i in range(5)]
    t_raw = _T().fit(dn, tn, yn)           # capture BEFORE patching: damp_trend
    b_raw, far_raw = t_raw.b, t_raw.predict(d5, far).mean()
    ns_ = {'Trend': _T}
    damp_trend(ns_, 0.5)                   # patches _T.fit in place
    t_d = ns_['Trend']().fit(dn, tn, yn)
    assert abs(t_d.b - 0.5 * b_raw) < 1e-12, (b_raw, t_d.b)
    # in-sample mean is preserved; the extrapolation is pulled back
    assert abs(t_d.predict(dn, tn).mean() - yn.mean()) < 1e-9
    assert t_d.predict(d5, far).mean() < far_raw, (t_d.predict(d5, far).mean(), far_raw)

    # ---- trend level offset ----
    assert trend_offset({}, {}) == 0.0                       # nothing published
    assert trend_offset({'a': 3.0}, {'b': 3.2}) == 0.0       # no overlap
    # a trend running high must produce a NEGATIVE offset, shrunk from the raw mean
    tp = {'a': 3.20, 'b': 3.25, 'c': 3.30}
    ac = {'a': 3.00, 'b': 3.10, 'c': 3.10}
    off = trend_offset(ac, tp)
    raw = np.mean([ac[k] - tp[k] for k in ac])
    assert off < 0 and abs(off) < abs(raw), (off, raw)
    assert abs(off - raw * 3 / (3 + OFFSET_SHRINK_K)) < 1e-12
    # symmetric: a trend running low lifts it
    assert trend_offset({k: v + 0.4 for k, v in ac.items()}, tp) > 0
    # the cap binds on an absurd residual
    assert abs(trend_offset({'a': 0.0}, {'a': 9.9})) == OFFSET_MAX
    # more seasons => less shrinkage => closer to the raw mean
    many = {f's{i}': 3.2 for i in range(20)}
    assert abs(trend_offset({k: 3.0 for k in many}, many)) > abs(off)

    # ---- slope re-estimation from newly published seasons ----
    base = pd.Series({f'{2000+i}-{2001+i}': 2.0 + 0.03 * i for i in range(18)})
    assert slope_ratio({}, base) == 1.0                      # nothing new
    assert slope_ratio({'2005-2006': 2.15}, base) == 1.0     # already labelled
    # three flat seasons after a rising run must pull the slope DOWN
    flat = {f'{2018+i}-{2019+i}': 2.51 for i in range(3)}
    assert slope_ratio(flat, base) < 1.0, slope_ratio(flat, base)
    # seasons continuing the same trend must leave it alone
    cont = {f'{2018+i}-{2019+i}': 2.0 + 0.03 * (18 + i) for i in range(3)}
    assert abs(slope_ratio(cont, base) - 1.0) < 0.02, slope_ratio(cont, base)
    # and the clip keeps a nonsense actual from inverting the trend
    assert 0.5 <= slope_ratio({'2018-2019': -50.0}, base) <= 1.5

    # ---- bias correction: the safeguards, which are the whole point ----
    P = [(3.027, 3.189), (3.132, 3.332), (3.110, 3.437)]      # the three known seasons
    g3 = bias_gamma(P)
    raw_med = float(np.median([a_ / p_ for a_, p_ in P]))
    assert 0.90 <= g3 < 1.0, g3
    assert g3 > raw_med, (g3, raw_med)                        # shrunk toward 1, not raw
    assert abs(g3 - (1 + (raw_med - 1) * 3 / 6)) < 1e-12      # n/(n+k) at n=3, k=3
    # a bias that is not one-directional must retire the correction by itself
    assert bias_gamma([(3.0, 3.1), (3.1, 3.0), (3.05, 3.05)]) == 1.0
    # under-prediction must never inflate the forecast
    assert bias_gamma([(3.3, 3.0), (3.4, 3.1)]) == 1.0
    assert bias_gamma([]) == 1.0
    # the floor binds however extreme the median gets
    assert bias_gamma([(2.0, 3.5)] * 8) == BIAS_FLOOR
    # more evidence => less shrinkage => closer to the raw median
    assert bias_gamma(P * 6) < g3

    # ---- drift widening and the out-of-distribution gate ----
    tr_f = pd.DataFrame({c: rng.normal(0, 1, 18) for c in DRIFT_FEATS})
    # a season at the training mean is in-distribution; one shifted 3 SD is not
    te_f = pd.DataFrame([{c: 0.0 for c in DRIFT_FEATS},
                         {c: 3.0 for c in DRIFT_FEATS}], index=['calm', 'wild'])
    mzd, _ = drift_z(tr_f, te_f)
    assert mzd['calm'] < mzd['wild'], mzd.to_dict()
    assert mzd['wild'] > DRIFT_GATE > mzd['calm']
    # widening is monotone, never narrows, and is capped
    assert drift_widen(0.1) == 1.0 and drift_widen(DRIFT_REF) == 1.0
    assert drift_widen(1.8) > drift_widen(1.2) > 1.0
    assert drift_widen(99.0) == DRIFT_MAX_WIDEN
    # scoring the TRAINING seasons against themselves must look calm: if drift_z
    # standardised against the test rows it would report ~0 for everything
    self_mz, _ = drift_z(tr_f, tr_f)
    assert self_mz.mean() < 1.2, self_mz.mean()

    # ---- sowing cross-check: a missing or broken report must not break the run ----
    assert sowing_check('1900-1901') is None            # no report filed -> silence
    _sow = sowing_check('2026-2027')
    if _sow is not None and 'error' not in _sow:
        assert _sow['is_partial'] and _sow['alert'], _sow
        assert 0 < _sow['vs_last_year'] < 100, _sow     # this season is behind last
    _fin = sowing_check('2025-2026')
    if _fin is not None and 'error' not in _fin:
        assert not _fin['is_partial'] and not _fin['alert'], _fin

    print(f'demo OK  (top_down coherent to 1e-10 and preserves district spread; '
          f'Mondrian widths {w[0]:.2f} -> {w[len(w) - 1]:.2f} t/ha as area grows; '
          f'sqrt(n) state band would cover {naive_cov:.2f} vs nominal 0.90, so the '
          f'state band is calibrated directly; damping x0.5 halves the slope and '
          f'keeps the in-sample mean; bias gamma {raw_med:.4f} -> {g3:.4f} at n=3, '
          f'retires itself when the bias is not one-directional, never inflates; '
          f'drift widens the band x1 -> x{DRIFT_MAX_WIDEN} and gates past mean|z| {DRIFT_GATE}; '
          f'sowing check degrades to silence when no report is filed; '
          f'slope re-estimates from published seasons and is clipped to [0.5,1.5]; '
          f'trend level offset shrinks n/(n+{OFFSET_SHRINK_K:.0f}) and caps at {OFFSET_MAX})')


# ------------------------------------------------------------------------ main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--upto', type=int, default=37, help='last notebook cell to execute')
    ap.add_argument('--alpha', type=float, default=0.1)
    ap.add_argument('--damp', type=float, default=None,
                    help='trend slope multiplier; 1.0 restores the undamped trend')
    ap.add_argument('--no-offset', action='store_true',
                    help='skip the trend level correction')
    ap.add_argument('--no-bias', action='store_true',
                    help='skip the post-hoc bias correction (publish the raw model)')
    ap.add_argument('--tabpfn-estimators', type=int, default=0,
                    help='cap TabPFN ensemble size (0 = leave the notebook default of 4); '
                         'use 1 when memory is tight')
    ap.add_argument('--out', default='outputs/district_forecasts_operational.csv')
    a = ap.parse_args()

    # ponytail: single-threaded torch, set before the notebook imports it. Each thread
    # keeps its own attention workspace, so on a near-full machine the thread count is
    # what turns a 10 MB allocation into an OOM. Costs seconds on a 443-row problem.
    os.environ.setdefault('OMP_NUM_THREADS', '1')
    os.environ.setdefault('MKL_NUM_THREADS', '1')

    nb = json.load(io.open('notebooks/wheat_yield_forecast_gujarat.ipynb', encoding='utf-8'))
    os.chdir('notebooks')
    ns = {'__name__': '__main__', 'display': lambda *x, **k: None, 'get_ipython': lambda: None}
    for i, c in enumerate(nb['cells']):
        if c['cell_type'] == 'code' and i <= a.upto:
            exec(compile(''.join(c['source']), f'<cell {i}>', 'exec'), ns)
    os.chdir('..')
    print('notebook setup OK')

    if a.tabpfn_estimators:
        import torch
        torch.set_num_threads(1)
        from tabpfn import TabPFNRegressor
        _orig_fit = ns['FITTERS']['TabPFN']

        def fit_tabpfn_small(c, _n=a.tabpfn_estimators):
            m = TabPFNRegressor(n_estimators=_n, device='cpu',
                                random_state=ns['SEED']).fit(c['Xtr'].values, c['ytr'])
            return m.predict(c['Xte'].values), m

        ns['FITTERS']['TabPFN'] = fit_tabpfn_small
        print(f'TabPFN ensemble capped at n_estimators={a.tabpfn_estimators} (was 4)')

    data, future = ns['data'], ns['future']
    seasons_sorted, evaluate_split = ns['seasons_sorted'], ns['evaluate_split']
    prepare, FITTERS = ns['prepare'], ns['FITTERS']

    # the state series the labelled district rows imply, used to re-estimate the slope
    lab_state = data.groupby('season').apply(
        lambda g: float(np.sum(g.production_t) / np.sum(g.area_ha))
        if 'production_t' in g else area_weighted(g.yield_t_ha, g.area_ha))
    if a.damp is not None:
        ratio = a.damp                                  # explicit override
        src = 'set on the command line'
    elif DAMP_FIXED is not None:
        ratio = DAMP_FIXED
        src = 'pinned by DAMP_FIXED'
    else:
        ratio = slope_ratio(BIAS_ACTUALS, lab_state)
        n_new = len([k for k in BIAS_ACTUALS if k not in lab_state.index])
        src = f'estimated from {n_new} published season(s)'

    raw_b = ns['Trend']().fit(data.district, data.t, data.yield_t_ha).b
    damp_trend(ns, ratio)
    new_b = ns['Trend']().fit(data.district, data.t, data.yield_t_ha).b
    assert abs(new_b - raw_b * ratio) < 1e-12, (raw_b, new_b, ratio)
    print(f'trend slope x{ratio:.4f} ({src}): '
          f'{raw_b * 1000:+.1f} -> {new_b * 1000:+.1f} kg/ha/yr')

    # ---- 1. leave-one-season-out, to calibrate both the blend and the intervals ----
    print(f'\nLOYO over {len(seasons_sorted)} seasons for calibration ...')
    loyo = pd.concat(
        [evaluate_split(data[data.season != s], data[data.season == s],
                        models=[DISTRICT_MODEL, STATE_MODEL])
         for s in seasons_sorted], ignore_index=True)
    loyo = top_down(loyo, DISTRICT_MODEL, STATE_MODEL, 'area_ha')

    obs = loyo.yield_t_ha - loyo.Trend
    print('\n' + '=' * 78)
    print('CALIBRATION SKILL (leave-one-season-out)')
    print('=' * 78)
    print(f'{"forecast":<12}{"R2 district":>13}{"R2 state":>11}{"RMSE":>9}')
    for col in (DISTRICT_MODEL, STATE_MODEL, 'top_down'):
        g = loyo.assign(_o=(loyo.yield_t_ha - loyo.Trend) * loyo.area_ha,
                        _p=(loyo[col] - loyo.Trend) * loyo.area_ha).groupby('season')
        st = g.agg(o=('_o', 'sum'), p=('_p', 'sum'), ar=('area_ha', 'sum'))
        r2s = _r2(st.o / st.ar, st.p / st.ar)
        rmse = float(np.sqrt(np.mean((loyo.yield_t_ha - loyo[col]) ** 2)))
        print(f'{col:<12}{_r2(obs, loyo[col] - loyo.Trend):>+13.4f}{r2s:>+11.4f}{rmse:>9.4f}')

    # ---- 2. Mondrian conformal widths from the LOYO residuals of top_down ----
    cal_res = (loyo.yield_t_ha - loyo.top_down).abs().values
    bands = {}
    for lvl in (0.8, 1 - a.alpha):
        bands[lvl] = fit_mondrian(cal_res, loyo.area_ha.values, lvl)
    w90, edges90, g90 = bands[1 - a.alpha]
    print('\n' + '=' * 78)
    print(f'MONDRIAN CONFORMAL HALF-WIDTHS  ({100 * (1 - a.alpha):.0f}%)')
    print('=' * 78)
    b, _ = _bin_by_area(loyo.area_ha.values, N_BINS, edges90)
    for k in sorted(w90):
        m = b == k
        print(f'  q{k + 1}: n={m.sum():>3}  median area {np.median(loyo.area_ha.values[m]) / 1000:>6.1f}k ha'
              f'   half-width +/-{w90[k]:.3f} t/ha')
    print(f'  (single global band would be +/-{g90:.3f} for every district)')

    # ---- 3. fit on all labelled seasons, predict the unseen ones ----
    print('\nfitting on all labelled seasons and predicting the unseen ones ...')
    c = prepare(data, future)
    fc = future[['district', 'season', 'last_area_ha']].copy()
    fc['Trend'] = c['trend_te']
    fc['area_ha'] = fc.last_area_ha
    for m in (DISTRICT_MODEL, STATE_MODEL):
        fc[m] = c['trend_te'] + FITTERS[m](c)[0]
    fc = top_down(fc, DISTRICT_MODEL, STATE_MODEL, 'area_ha')

    # ---- 3a0. trend level: the slope is corrected, the height is not ----
    # The offset is measured against the trend AS PUBLISHED for each season, so it
    # closes the gap that slope_ratio() leaves behind rather than double-counting it.
    tr_state = {s_: area_weighted(g.Trend, g.area_ha) for s_, g in fc.groupby('season')}
    offset = 0.0 if a.no_offset else trend_offset(BIAS_ACTUALS, tr_state)
    if offset:
        fc['Trend'] += offset
        for m_ in (DISTRICT_MODEL, STATE_MODEL, 'top_down'):
            fc[m_] += offset                      # the anomaly rides on the trend
        n_used = len([k_ for k_ in BIAS_ACTUALS if k_ in tr_state])
        raw_off = float(np.mean([BIAS_ACTUALS[k_] - tr_state[k_]
                                 for k_ in BIAS_ACTUALS if k_ in tr_state]))
        print(f'\ntrend level {offset:+.3f} t/ha (raw {raw_off:+.3f}, shrunk n/(n+{OFFSET_SHRINK_K:.0f}) '
              f'on {n_used} published season(s), cap {OFFSET_MAX})')

    # ---- 3a. drift: how far outside the training distribution is each season? ----
    def _season_feats(df, wcol):
        df = df.reset_index(drop=True)
        f = ns['engineer'](df).reset_index(drop=True)
        cols = [c_ for c_ in DRIFT_FEATS if c_ in f.columns]
        w = df[wcol].to_numpy(float)
        ss = df['season'].to_numpy()
        return pd.DataFrame({s_: {c_: float(np.average(f[c_].to_numpy(float)[ss == s_],
                                                       weights=w[ss == s_])) for c_ in cols}
                             for s_ in pd.unique(ss)}).T

    mz, zc = drift_z(_season_feats(data, 'area_ha'), _season_feats(future, 'last_area_ha'))
    print('\nfeature drift vs the 18 training seasons (mean |z| over '
          f'{len(DRIFT_FEATS)} features):')
    for s_ in mz.index:
        n_out = int(sum(abs(zc[c_][s_]) > 1.5 for c_ in zc))
        flag = '  << OUT OF DISTRIBUTION' if mz[s_] > DRIFT_GATE else ''
        print(f'  {s_}  mean|z| {mz[s_]:.2f}  ({n_out}/{len(zc)} features beyond 1.5 SD)'
              f'  band x{drift_widen(mz[s_]):.2f}{flag}')

    # ---- 3a2. sown-area cross-check from the DoA weekly reports ----
    print('\nsown area (Gujarat DoA weekly report, where one is filed):')
    sow_any = False
    for s_ in sorted(fc.season.unique()):
        sig = sowing_check(s_)
        if sig is None:
            print(f'  {s_}  no report in {SOWING_DIR}/')
            continue
        sow_any = True
        if 'error' in sig:
            print(f'  {s_}  report unreadable ({sig["error"][:60]}) -- ignored')
            continue
        kind = 'partial' if sig['is_partial'] else 'final'
        print(f'  {s_}  {sig["wheat_ha"]:,} ha [{kind}] | {sig["pct_of_normal"]:.1f}% of '
              f'normal | {sig["vs_last_year"]:.1f}% of last year same period'
              + ('   << SOWING DOWN' if sig['alert'] else ''))
        if sig['alert']:
            print(f'      the model cannot see this: it carries area forward frozen at '
                  f'{fc.last_area_ha.sum() / 1000:,.0f} kha. Treat the point estimate as '
                  f'an upper bound.')
    if not sow_any:
        print('  (drop DoA PDFs in %s/ as rabi_<year>-*.pdf to enable this check)'
              % SOWING_DIR)

    # ---- 3b. post-hoc bias correction, applied BEFORE the bands ----
    # Pair each already-published season with what THIS run predicts for it, so the
    # correction is measured against the model being shipped, not an older one. A
    # season still unpublished contributes nothing.
    raw_state = {s_: area_weighted(g.top_down, g.area_ha) for s_, g in fc.groupby('season')}
    pairs = [(BIAS_ACTUALS[s_], raw_state[s_]) for s_ in sorted(raw_state)
             if s_ in BIAS_ACTUALS and not a.no_bias]
    gamma = bias_gamma(pairs)
    fc['forecast'] = fc.top_down * gamma
    if pairs:
        err = np.array([p_ - a_ for a_, p_ in pairs])
        print(f'\nbias correction: n={len(pairs)} published season(s), '
              f'ratio {err.mean() / np.abs(err).mean():.3f} (fires above {BIAS_RATIO_MIN}), '
              f'gamma {gamma:.4f}')
        if gamma == 1.0:
            print('  -> no correction applied (bias not one-directional, or under-prediction)')
        else:
            print(f'  -> every forecast scaled by {gamma:.4f} '
                  f'({100 * (1 - gamma):.1f}% cut, floor {BIAS_FLOOR})')
    else:
        print('\nbias correction: no published seasons to learn from; gamma 1.0000')
    fc['anomaly_%'] = 100 * (fc.forecast - fc.Trend) / fc.Trend
    for lvl, tag in ((0.8, '80'), (1 - a.alpha, f'{100 * (1 - a.alpha):.0f}')):
        w, e, gl = bands[lvl]
        hw = apply_mondrian(fc.area_ha.values, w, e, gl)
        # widen per season by its own drift: the area bin sets the base width,
        # the drift multiplier says how far the model is being asked to reach
        hw = hw * fc.season.map(lambda s_: drift_widen(mz.get(s_, DRIFT_REF))).to_numpy()
        fc[f'halfwidth{tag}'] = hw
        fc[f'lo{tag}'], fc[f'hi{tag}'] = fc.forecast - hw, fc.forecast + hw

    # ---- out-of-distribution gate ----
    # Past DRIFT_GATE the point estimate is withheld: the features sit so far
    # outside the fitted range that the model is extrapolating, and a number
    # published there would carry more confidence than it has earned. The trend
    # and the (widened) interval still go out -- they are what is defensible.
    fc['drift_z'] = fc.season.map(lambda s_: float(mz.get(s_, 0.0)))
    fc['ood'] = fc.drift_z > DRIFT_GATE
    if fc.ood.any():
        gated = sorted(fc.loc[fc.ood, 'season'].unique())
        fc.loc[fc.ood, 'forecast'] = np.nan          # withheld, not zero
        print(f'\n  GATE: {", ".join(gated)} exceed mean|z| {DRIFT_GATE}; '
              f'point estimate withheld, trend and interval still published')

    hi_cols = [c_ for c_ in fc.columns if c_.startswith('hi')]
    lo_cols = [c_ for c_ in fc.columns if c_.startswith('lo')]
    ok = ~fc.ood                                  # gated rows are withheld by design
    assert fc.loc[ok, 'forecast'].notna().all(), 'NaN forecast in a non-gated row'
    assert fc.loc[ok, 'forecast'].between(0.5, 6.0).all(), 'forecast outside plausible range'
    assert fc.loc[fc.ood, 'forecast'].isna().all(), 'gated row still carries a point estimate'
    assert (fc[hi_cols[1]] >= fc[hi_cols[0]]).all(), 'interval ordering wrong'
    assert (fc[lo_cols].values < fc[hi_cols].values).all(), 'lo >= hi'
    # coherence: the district rows must sum back to the state forecast
    for s, g in fc.groupby('season'):
        gap = abs(area_weighted(g.top_down - g.Trend, g.area_ha)
                  - area_weighted(g[STATE_MODEL] - g.Trend, g.area_ha))
        assert gap < 1e-9, (s, gap)
        # the PUBLISHED column is what readers sum, and gamma is a single scalar,
        # so scaling every district row keeps the state row their exact aggregate
        if not g.ood.any():
            assert abs(area_weighted(g.forecast, g.area_ha)
                       - gamma * area_weighted(g.top_down, g.area_ha)) < 1e-9, s

    cols = ['district', 'season', 'last_area_ha', 'Trend', DISTRICT_MODEL, STATE_MODEL,
            'forecast', 'anomaly_%'] + sorted(lo_cols + hi_cols) + \
           [c_ for c_ in fc.columns if c_.startswith('halfwidth')] + ['drift_z', 'ood']
    fc[cols].to_csv(a.out, index=False)

    # ---- 4. the state number, which is what the district rows now sum to ----
    print('\n' + '=' * 78)
    print('OPERATIONAL FORECAST  (coherent: district rows sum to the state row)')
    print('=' * 78)
    # The state band is calibrated DIRECTLY on leave-one-season-out state residuals.
    # Scaling the district widths by 1/sqrt(n) would assume district errors are
    # independent; they are not (aggregation ratio 0.525 against 0.195 for full
    # independence), and that band was measured at 55.6% coverage against a nominal
    # 90%. One residual per season is a small calibration set, but it is the honest one.
    loyo_state = (loyo.assign(_o=(loyo.yield_t_ha - loyo.Trend) * loyo.area_ha,
                              _p=(loyo.top_down - loyo.Trend) * loyo.area_ha)
                  .groupby('season').agg(o=('_o', 'sum'), p=('_p', 'sum'), ar=('area_ha', 'sum')))
    state_res = np.abs(loyo_state.o / loyo_state.ar - loyo_state.p / loyo_state.ar).values
    state_hw = {lvl: conformal_q(state_res, lvl) for lvl in (0.8, 1 - a.alpha)}

    rows = []
    for s, g in fc.groupby('season'):
        wid = drift_widen(mz.get(s, DRIFT_REF))
        ood = bool(g.ood.any())
        # a gated season publishes trend and interval, but no point estimate
        pt = np.nan if ood else area_weighted(g.forecast, g.area_ha)
        trend_s = area_weighted(g.Trend, g.area_ha)
        rows.append({
            'season': s, 'districts': len(g),
            'state_yield_t_ha': pt,
            'trend_t_ha': trend_s,
            'anomaly_%': np.nan if ood else 100 * (pt / trend_s - 1),
            'drift_z': float(mz.get(s, 0.0)),
            'band_x': wid,
            'withheld': ood,
            'halfwidth80': state_hw[0.8] * wid,
            f'halfwidth{100 * (1 - a.alpha):.0f}': state_hw[1 - a.alpha] * wid,
        })
    state = pd.DataFrame(rows)
    hw_col = f'halfwidth{100 * (1 - a.alpha):.0f}'
    centre = state.state_yield_t_ha.fillna(state.trend_t_ha)   # gated: band sits on trend
    state['lo'] = centre - state[hw_col]
    state['hi'] = centre + state[hw_col]
    print(state.to_string(index=False, float_format=lambda v: f'{v:.3f}'))
    state.to_csv('outputs/state_forecast_operational.csv', index=False)

    cov = float(np.mean(state_res <= state_hw[1 - a.alpha]))
    print(f'\n  state band calibrated on {len(state_res)} LOYO season residuals:')
    print(f'    mean |state error| {state_res.mean():.4f} t/ha, '
          f'90th pct {np.quantile(state_res, 0.9):.4f}')
    print(f'    half-width +/-{state_hw[1 - a.alpha]:.4f} t/ha, in-sample coverage {cov:.3f}')

    print(f'\n{len(fc)} district forecasts -> {a.out}')
    print('state forecast          -> outputs/state_forecast_operational.csv')
    print('\nNOTE: the state band rests on one residual per season, so it is itself')
    print(f'uncertain with {len(state_res)} seasons. It is wide because the state anomaly is')
    print('genuinely hard to call at 15 January, not because the method is conservative.')


if __name__ == '__main__':
    demo() if '--demo' in sys.argv else main()
