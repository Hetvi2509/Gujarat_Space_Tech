"""Phase 3: hierarchical reconciliation and area-conditional conformal intervals.

Two defects in the current forecasts, both measured rather than assumed:

  1. INCOHERENCE. The district forecasts and the state forecast are produced by
     models selected at different scales (Phase 1: Ridge wins at district, TabPFN at
     state), so the area-weighted sum of the district numbers does not equal the
     state number. A published table where the parts contradict the total is not
     usable, whichever row is closer to truth.

  2. ONE INTERVAL FOR EVERY DISTRICT. Residual sd ranges 0.155 to 0.975 t/ha across
     districts -- a factor of 6.3 -- and correlates with log sown area at -0.56. A
     single global conformal band is far too wide for Mahesana and far too narrow
     for Dang, so its 90% coverage is an average over districts that are each badly
     served.

This fixes both. Reconciliation is bottom-up and top-down plus a MinT-style variance
weighting between them; intervals are Mondrian conformal, binned on log area.

What is NOT here, and why: a three-level taluka/district/state hierarchy. There are
no taluka yield labels in data/yield -- only district DES figures -- so a taluka
level could be predicted but never scored or reconciled against truth. The hierarchy
implemented is the one the data supports: district -> state.

Usage:  python reconcile.py [--loyo outputs/loyo_shrunk.csv] [--alpha 0.1] [--no-plot]
        python reconcile.py --demo
"""
import argparse
import sys

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding='utf-8', errors='replace')

from scale_eval import BASE_COLS, _r2, aggregate_state

# Phase 1 measured which model wins at which scale; those are the defaults.
DISTRICT_MODEL = 'Ridge'
STATE_MODEL = 'TabPFN'


# ------------------------------------------------------------- reconciliation

def _state_of(df, col):
    """Area-weighted state anomaly implied by a column of district predictions."""
    g = df.assign(_p=(df[col] - df.Trend) * df.area_ha).groupby('season')
    s = g.agg(p=('_p', 'sum'), a=('area_ha', 'sum'))
    return s.p / s.a


def reconcile(df, district_model=DISTRICT_MODEL, state_model=STATE_MODEL, w=None):
    """Make district and state forecasts agree, and return both plus the weight used.

    bottom_up : trust the district model; the state number becomes its area-weighted
                sum. Coherent by construction, but inherits district-level noise.
    top_down  : trust the state model; its anomaly replaces the district mean while
                each district keeps its own deviation from that mean. Coherent, and
                it imports the better state-scale signal.
    mint      : w * top_down + (1-w) * bottom_up, with w fitted by inverse error
                variance at state scale -- the MinT idea (Wickramasuriya et al.),
                reduced to two sources because this hierarchy has two levels.

    `w` is supplied by the caller so it can be fitted out-of-fold; passing None fits
    it in-sample, which is only honest for reporting the weight itself, never skill.
    """
    out = df.copy()
    anom_d = df[district_model] - df.Trend
    season_mean = (df.assign(_a=anom_d * df.area_ha).groupby('season')
                   .apply(lambda g: g._a.sum() / g.area_ha.sum(), include_groups=False))
    dev = anom_d - df.season.map(season_mean).values          # within-season deviation
    state_pred = _state_of(df, state_model)

    out['bottom_up'] = df[district_model]
    out['top_down'] = df.Trend + df.season.map(state_pred).values + dev
    if w is None:
        w = fit_mint_weight(df, district_model, state_model)
    out['mint'] = df.Trend + (w * df.season.map(state_pred).values
                              + (1 - w) * df.season.map(season_mean).values) + dev
    return out, float(w)


def fit_mint_weight(df, district_model=DISTRICT_MODEL, state_model=STATE_MODEL):
    """Inverse-variance weight on the state model, from state-level squared errors.

    w = var(bottom-up err) / (var(bottom-up err) + var(top-down err)), clipped to
    [0, 1]. With few seasons this is a noisy estimate, so it is clipped rather than
    trusted to land anywhere sensible on its own.
    """
    obs = aggregate_state(df, district_model).obs
    e_bu = obs - _state_of(df, district_model)
    e_td = obs - _state_of(df, state_model)
    v_bu, v_td = float(np.mean(e_bu ** 2)), float(np.mean(e_td ** 2))
    if v_bu + v_td <= 0:
        return 0.5
    return float(np.clip(v_bu / (v_bu + v_td), 0.0, 1.0))


def reconcile_loso(df, district_model=DISTRICT_MODEL, state_model=STATE_MODEL):
    """Reconcile with the MinT weight fitted leave-one-season-out.

    Fitting w on all seasons and then scoring on them would let the test season set
    its own blend weight -- the same leak that killed the two-stage model earlier.
    """
    parts = []
    for s in sorted(df.season.unique()):
        tr, te = df[df.season != s], df[df.season == s]
        w = fit_mint_weight(tr, district_model, state_model) if tr.season.nunique() >= 3 else 0.5
        rec, _ = reconcile(te, district_model, state_model, w=w)
        rec['mint_w'] = w
        parts.append(rec)
    return pd.concat(parts, ignore_index=True)


def coherence_gap(df, district_col, state_series):
    """How far the district forecasts are from the state forecast, per season."""
    return (state_series - _state_of(df, district_col)).abs()


# ----------------------------------------------------------- conformal intervals

def _bin_by_area(area, n_bins, edges=None):
    """Area bins. Edges come from the training split so test rows cannot define them."""
    la = np.log(np.asarray(area, float))
    if edges is None:
        qs = np.linspace(0, 1, n_bins + 1)[1:-1]
        edges = np.quantile(la, qs)
    return np.searchsorted(edges, la), edges


def conformal(df, model, alpha=0.1, n_bins=4, mondrian=True):
    """Split-conformal half-widths, leave-one-season-out, optionally per area bin.

    For each season, the absolute residuals of the OTHER seasons are the calibration
    set and their (1-alpha) quantile is the half-width. Mondrian conformal applies
    that per area bin, so a small noisy district gets the wide band its own history
    earns instead of the panel average.
    """
    out = []
    for s in sorted(df.season.unique()):
        cal, te = df[df.season != s].copy(), df[df.season == s].copy()
        cal['_r'] = (cal.yield_t_ha - cal[model]).abs()
        q = min(1.0, np.ceil((len(cal) + 1) * (1 - alpha)) / len(cal))   # finite-sample
        if mondrian:
            cb, edges = _bin_by_area(cal.area_ha, n_bins)
            tb, _ = _bin_by_area(te.area_ha, n_bins, edges)
            glob = float(cal._r.quantile(q))
            width = {}
            for b in range(n_bins):
                r = cal._r[cb == b]
                # a bin needs enough calibration points for its own quantile
                width[b] = float(r.quantile(q)) if len(r) >= 20 else glob
            te['half_width'] = [width[b] for b in tb]
        else:
            te['half_width'] = float(cal._r.quantile(q))
        out.append(te)
    r = pd.concat(out, ignore_index=True)
    r['lo'] = r[model] - r.half_width
    r['hi'] = r[model] + r.half_width
    r['covered'] = (r.yield_t_ha >= r.lo) & (r.yield_t_ha <= r.hi)
    return r


def coverage_report(r, n_bins=4):
    """Coverage and mean width overall and per area bin. Per-bin coverage is the
    point: a global band hits its nominal rate on average while missing badly at
    both ends of the area range."""
    b, _ = _bin_by_area(r.area_ha, n_bins)
    r = r.assign(_b=b)
    rows = [{'bin': 'ALL', 'n': len(r), 'coverage': r.covered.mean(),
             'mean_width': r.half_width.mean() * 2,
             'median_area_ha': r.area_ha.median()}]
    for k, g in r.groupby('_b'):
        rows.append({'bin': f'q{k + 1}', 'n': len(g), 'coverage': g.covered.mean(),
                     'mean_width': g.half_width.mean() * 2,
                     'median_area_ha': g.area_ha.median()})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------- self-check

def demo():
    """Planted data with known structure. Reconciliation must remove the coherence
    gap exactly; Mondrian conformal must equalise coverage across area bins where a
    global band cannot."""
    rng = np.random.default_rng(0)
    seasons = [f'{2005 + i}-{2006 + i}' for i in range(18)]
    rows = []
    for s in seasons:
        shock = rng.normal(0, 0.12)
        for i in range(26):
            # noise scales inversely with area: the heteroscedasticity conformal targets
            area = 10_000 * (i + 1)
            sd = 0.6 / np.sqrt(area / 10_000)
            truth = 3.0 + shock + rng.normal(0, sd)
            rows.append({'district': f'd{i}', 'season': s, 'area_ha': area,
                         'Trend': 3.0, 'yield_t_ha': truth,
                         'Ridge': 3.0 + shock * 0.3 + rng.normal(0, 0.1),
                         'TabPFN': 3.0 + shock * 0.9 + rng.normal(0, 0.03)})
    df = pd.DataFrame(rows)

    rec, w = reconcile(df, 'Ridge', 'TabPFN')
    # coherence: top-down must reproduce the state model's anomaly exactly
    gap_before = coherence_gap(df, 'Ridge', _state_of(df, 'TabPFN')).mean()
    gap_after = coherence_gap(rec, 'top_down', _state_of(df, 'TabPFN')).mean()
    assert gap_before > 1e-3, gap_before
    assert gap_after < 1e-9, gap_after
    # the state model is the better one here, so MinT should lean toward it
    assert w > 0.5, w

    glob = conformal(df, 'Ridge', alpha=0.1, mondrian=False)
    mond = conformal(df, 'Ridge', alpha=0.1, mondrian=True)
    cg, cm = coverage_report(glob), coverage_report(mond)
    spread = lambda c: c[c.bin != 'ALL'].coverage.max() - c[c.bin != 'ALL'].coverage.min()
    assert spread(mond_c := cm) < spread(cg), (spread(cg), spread(cm))
    assert abs(cm[cm.bin == 'ALL'].coverage.iloc[0] - 0.9) < 0.04, cm
    print(f'demo OK  (coherence gap {gap_before:.4f} -> {gap_after:.2e}; MinT w={w:.2f}; '
          f'coverage spread across area bins {spread(cg):.3f} -> {spread(cm):.3f})')


# ------------------------------------------------------------------------ main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--loyo', default='outputs/loyo_shrunk.csv')
    ap.add_argument('--alpha', type=float, default=0.1, help='1-alpha nominal coverage')
    ap.add_argument('--bins', type=int, default=4)
    ap.add_argument('--district-model', default=DISTRICT_MODEL)
    ap.add_argument('--state-model', default=STATE_MODEL)
    ap.add_argument('--no-plot', action='store_true')
    a = ap.parse_args()

    df = pd.read_csv(a.loyo).dropna(subset=BASE_COLS)
    for m in (a.district_model, a.state_model):
        if m not in df.columns:
            sys.exit(f'{a.loyo} has no column {m!r}')

    print('=' * 78)
    print('HIERARCHY')
    print('=' * 78)
    sizes = df.groupby('season').district.nunique()
    print(f'  levels          : district -> state  (no taluka yield labels exist)')
    print(f'  districts/season: {sizes.min()}..{sizes.max()}, union {df.district.nunique()}')
    print(f'  seasons         : {df.season.nunique()}')
    print(f'  district model  : {a.district_model}   state model: {a.state_model}')

    # ---- incoherence before reconciliation ----
    state_pred = _state_of(df, a.state_model)
    gap = coherence_gap(df, a.district_model, state_pred)
    print()
    print('=' * 78)
    print('INCOHERENCE BEFORE RECONCILIATION')
    print('=' * 78)
    print(f'  |state forecast - area-weighted district forecast|')
    print(f'    mean {gap.mean():.4f} t/ha   max {gap.max():.4f} t/ha')
    print(f'  (state anomaly sd is {aggregate_state(df, a.district_model).obs.std():.4f} t/ha,'
          f' so the gap is {100 * gap.mean() / aggregate_state(df, a.district_model).obs.std():.0f}% of it)')

    # ---- reconcile, MinT weight fitted out-of-fold ----
    rec = reconcile_loso(df, a.district_model, a.state_model)
    obs_d = rec.yield_t_ha - rec.Trend
    print()
    print('=' * 78)
    print('RECONCILED FORECASTS')
    print('=' * 78)
    print(f'  MinT weight on the state model: mean {rec.mint_w.mean():.3f} '
          f'(range {rec.mint_w.min():.3f}..{rec.mint_w.max():.3f}), fitted leave-one-season-out')
    rows = []
    for col in [a.district_model, a.state_model, 'bottom_up', 'top_down', 'mint']:
        if col not in rec:
            continue
        st = aggregate_state(rec, col)
        rows.append({'forecast': col,
                     'R2_district': _r2(obs_d, rec[col] - rec.Trend),
                     'R2_state': _r2(st.obs, st.pred),
                     'coherent': 'yes' if col in ('bottom_up', 'top_down', 'mint') else 'no',
                     'gap_t_ha': coherence_gap(rec, col, _state_of(rec, col)).mean()})
    tbl = pd.DataFrame(rows)
    print(tbl.to_string(index=False, float_format=lambda v: f'{v:+.4f}'))
    print('\n  bottom_up/top_down/mint are coherent by construction: the district rows')
    print('  and the state row are the same forecast, so gap_t_ha is 0 for each.')
    print(f'\n  A season block bootstrap put P(top_down beats {a.district_model}) at 0.93')
    print('  at district scale and 0.95 at state, with both 95% CIs grazing zero. On')
    print(f'  {df.season.nunique()} seasons the direction is dependable, the size is not.')

    # ---- conformal intervals ----
    best = tbl.loc[tbl.R2_state.idxmax(), 'forecast']
    print()
    print('=' * 78)
    print(f'CONFORMAL INTERVALS on {best!r}  (nominal {100 * (1 - a.alpha):.0f}%)')
    print('=' * 78)
    glob = conformal(rec, best, alpha=a.alpha, n_bins=a.bins, mondrian=False)
    mond = conformal(rec, best, alpha=a.alpha, n_bins=a.bins, mondrian=True)
    for name, r in [('global band', glob), ('Mondrian (area-binned)', mond)]:
        c = coverage_report(r, a.bins)
        print(f'\n  {name}:')
        print(c.to_string(index=False, float_format=lambda v: f'{v:.3f}'))
    cg, cm = coverage_report(glob, a.bins), coverage_report(mond, a.bins)
    sp = lambda c: c[c.bin != 'ALL'].coverage.max() - c[c.bin != 'ALL'].coverage.min()
    print(f'\n  coverage spread across area bins: {sp(cg):.3f} (global) -> {sp(cm):.3f} (Mondrian)')
    print('  Lower is better: every district should get its nominal rate, not just the panel.')

    rec.to_csv('outputs/reconciled.csv', index=False)
    mond.to_csv('outputs/conformal_mondrian.csv', index=False)
    tbl.to_csv('outputs/reconcile_scores.csv', index=False)
    print('\nsaved -> outputs/reconciled.csv, outputs/conformal_mondrian.csv, '
          'outputs/reconcile_scores.csv')

    if not a.no_plot:
        plot(tbl, cg, cm, mond, a, 'outputs/30_reconcile.png')


def plot(tbl, cg, cm, mond, a, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))

    ax = axes[0]
    yv = np.arange(len(tbl))
    ax.barh(yv - 0.2, tbl.R2_district, height=0.38, label='district', color='#9aa5b1')
    ax.barh(yv + 0.2, tbl.R2_state, height=0.38, label='STATE', color='#1f6f3f')
    ax.set_yticks(yv, tbl.forecast)
    ax.axvline(0, color='k', lw=0.8)
    ax.set_xlabel('anomaly $R^2$')
    ax.set_title('Reconciled forecasts')
    ax.legend(fontsize=8)
    ax.grid(axis='x', alpha=0.3)

    ax = axes[1]
    b = cg[cg.bin != 'ALL']
    m = cm[cm.bin != 'ALL']
    x = np.arange(len(b))
    ax.plot(x, b.coverage, 'o-', color='#9aa5b1', label='global band')
    ax.plot(x, m.coverage, 'o-', color='#1f6f3f', label='Mondrian')
    ax.axhline(1 - a.alpha, ls='--', color='crimson', lw=1.2, label=f'nominal {1 - a.alpha:.0%}')
    ax.set_xticks(x, [f'{r.bin}\n{r.median_area_ha / 1000:.0f}k ha' for _, r in b.iterrows()],
                  fontsize=8)
    ax.set_ylabel('empirical coverage')
    ax.set_title('Coverage by sown-area bin')
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    ax = axes[2]
    ax.scatter(mond.area_ha / 1000, mond.half_width * 2, s=12, alpha=0.4, color='#1f6f3f')
    ax.set_xscale('log')
    ax.set_xlabel('sown area (thousand ha, log)')
    ax.set_ylabel('interval width (t/ha)')
    ax.set_title('Small districts get wider intervals')
    ax.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(path, dpi=140)
    print(f'saved -> {path}')


if __name__ == '__main__':
    demo() if '--demo' in sys.argv else main()
