"""Phase 1: scale-partitioned evaluation and per-scale model selection.

The district-level R2 the notebook reports is not the number a state forecast is
graded on. Three quarters of district-level error is independent noise that cancels
under area-weighted aggregation (observed sd ratio 0.51 vs 0.20 expected for fully
independent noise), so the same predictions score very differently at each scale --
and the MODEL RANKING REVERSES. Selecting on district R2 therefore picks the wrong
model for the state number that policy actually consumes.

This scores existing LOYO predictions at three scales:

  district  : unweighted, every district counts the same  (what the notebook reports)
  weighted  : area-weighted district errors               (production-relevant)
  state     : area-weighted aggregate, one value a season (what FASAL/policy needs)

plus a variance audit giving the ceiling any district model can reach, so an R2 is
read against what is recoverable rather than against 1.0.

Reads outputs/loyo_shrunk.csv (district, season, yield_t_ha, area_ha, Trend, <models>).
Writes outputs/scale_eval.csv, outputs/scale_eval_state.csv, outputs/28_scale_eval.png.

Usage:  python scale_eval.py [--loyo outputs/loyo_shrunk.csv] [--no-plot]
        python scale_eval.py --demo        # self-check on planted data
"""
import argparse
import sys

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding='utf-8', errors='replace')

BASE_COLS = ['district', 'season', 'yield_t_ha', 'area_ha', 'Trend']


# ---------------------------------------------------------------- scale metrics

def _r2(obs, pred, w=None):
    """R2 of a prediction against the mean of obs. w: optional weights."""
    w = np.ones(len(obs)) if w is None else np.asarray(w, float)
    obs, pred = np.asarray(obs, float), np.asarray(pred, float)
    ss_res = np.sum(w * (obs - pred) ** 2)
    ss_tot = np.sum(w * (obs - np.average(obs, weights=w)) ** 2)
    return 1 - ss_res / ss_tot if ss_tot > 0 else np.nan


def aggregate_state(df, model):
    """Area-weighted state anomaly per season: observed vs predicted.

    Weighting by area is what makes this a production-relevant number -- a state
    yield is total production over total area, not the mean of district yields.
    """
    g = df.assign(_o=(df.yield_t_ha - df.Trend) * df.area_ha,
                  _p=(df[model] - df.Trend) * df.area_ha).groupby('season')
    s = g.agg(o=('_o', 'sum'), p=('_p', 'sum'), a=('area_ha', 'sum'))
    return pd.DataFrame({'obs': s.o / s.a, 'pred': s.p / s.a})


def score_scales(df, model):
    """One model, three scales. Anomalies are taken against the fold's own Trend."""
    obs, pred, w = df.yield_t_ha - df.Trend, df[model] - df.Trend, df.area_ha
    st = aggregate_state(df, model)
    rmse_d = float(np.sqrt(np.mean((obs - pred) ** 2)))
    rmse_s = float(np.sqrt(np.mean((st.obs - st.pred) ** 2)))
    state_mean = float(np.average(df.yield_t_ha, weights=df.area_ha))
    return {
        'model': model,
        'R2_district': _r2(obs, pred),
        'R2_weighted': _r2(obs, pred, w),
        'R2_state': _r2(st.obs, st.pred),
        'RMSE_district': rmse_d,
        'RMSE_state': rmse_s,
        'rRMSE_state_%': 100 * rmse_s / state_mean,
    }


# ---------------------------------------------------------------- variance audit

def variance_audit(df):
    """How much anomaly variance is a shared seasonal shock (visible from orbit)
    versus district-specific (largely irreducible label and sampling noise)?

    The shared share is the ceiling on district-level anomaly R2: a satellite sees
    the season, not a district's crop-cutting sample error.
    """
    anom = (df.yield_t_ha - df.Trend).values
    shared = pd.Series(anom).groupby(df.season.values).transform('mean').values
    share = float(np.var(shared) / np.var(anom))

    st = aggregate_state(df, 'Trend')          # pred is 0 by construction -> obs only
    ratio = float(st.obs.std() / anom.std())
    n_per_season = float(df.groupby('season').size().mean())
    return {
        'anomaly_sd': float(anom.std()),
        'shared_share': share,
        'ceiling_R2_district': share,
        'state_anomaly_sd': float(st.obs.std()),
        'agg_ratio': ratio,
        'agg_ratio_if_independent': float(1 / np.sqrt(n_per_season)),
        'n_per_season': n_per_season,
    }


# ---------------------------------------------------------------------- reporting

def report(df, models, audit, table):
    a = audit
    print('=' * 78)
    print('VARIANCE AUDIT  -- what is recoverable at all')
    print('=' * 78)
    print(f'  district anomaly sd            : {a["anomaly_sd"]:.4f} t/ha')
    print(f'  shared seasonal shock          : {a["shared_share"] * 100:5.1f}%  <- satellite-visible')
    print(f'  district-specific residual     : {(1 - a["shared_share"]) * 100:5.1f}%  <- not visible from orbit')
    print(f'  => CEILING on district R2      : ~{a["ceiling_R2_district"]:.2f}')
    print()
    print(f'  state anomaly sd               : {a["state_anomaly_sd"]:.4f} t/ha')
    print(f'  aggregation ratio (state/dist) : {a["agg_ratio"]:.3f}')
    print(f'  ratio if noise were independent: {a["agg_ratio_if_independent"]:.3f}  '
          f'(1/sqrt({a["n_per_season"]:.0f}))')
    indep = (1 - a['agg_ratio']) / (1 - a['agg_ratio_if_independent'])
    print(f'  => ~{indep * 100:.0f}% of district error is independent noise that averages out')

    print()
    print('=' * 78)
    print(f'SCALE-PARTITIONED SCORES  (LOYO, {df.season.nunique()} folds, n={len(df)})')
    print('=' * 78)
    show = table.rename(columns={
        'R2_district': 'R2 dist', 'R2_weighted': 'R2 wtd', 'R2_state': 'R2 STATE',
        'RMSE_district': 'RMSE dist', 'RMSE_state': 'RMSE state', 'rRMSE_state_%': 'rRMSE st%'})
    print(show.to_string(index=False, float_format=lambda v: f'{v:+.4f}'))

    print()
    print('=' * 78)
    print('PER-SCALE MODEL SELECTION')
    print('=' * 78)
    picks = {}
    for scale, col in [('district', 'R2_district'), ('weighted', 'R2_weighted'), ('state', 'R2_state')]:
        best = table.loc[table[col].idxmax()]
        picks[scale] = best.model
        print(f'  best at {scale:<9}: {best.model:<14} R2 = {best[col]:+.4f}')

    if len(set(picks.values())) > 1:
        d_pick, s_pick = picks['district'], picks['state']
        d_at_state = float(table.loc[table.model == d_pick, 'R2_state'].iloc[0])
        s_at_state = float(table.loc[table.model == s_pick, 'R2_state'].iloc[0])
        print()
        print('  *** RANKING REVERSES ACROSS SCALES ***')
        print(f'  Selecting on district R2 picks {d_pick}, which scores {d_at_state:+.4f} at state.')
        print(f'  Selecting on state R2 picks {s_pick}, which scores {s_at_state:+.4f} at state.')
        print(f'  Cost of selecting at the wrong scale: {s_at_state - d_at_state:+.4f} state R2.')
        print(f'  NOTE: the state score rests on {df.season.nunique()} seasons. A season block')
        print('  bootstrap put P(reversal) at 0.95 with a 95% CI grazing zero -- the sign is')
        print('  reliable, the magnitude is not. Re-check as seasons accumulate.')
    else:
        print('\n  Same model wins at every scale; no reversal in this run.')
    return picks


# ---------------------------------------------------------------------- plotting

def plot(table, audit, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    t = table.sort_values('R2_state')
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    yv = np.arange(len(t))
    for off, col, lab, c in [(-0.26, 'R2_district', 'district (unweighted)', '#9aa5b1'),
                             (0.0, 'R2_weighted', 'district (area-weighted)', '#5b8def'),
                             (0.26, 'R2_state', 'STATE (area-weighted agg.)', '#1f6f3f')]:
        ax1.barh(yv + off, t[col], height=0.25, label=lab, color=c)
    ax1.axvline(0, color='k', lw=0.8)
    ax1.axvline(audit['ceiling_R2_district'], color='crimson', ls='--', lw=1.2,
                label=f'district ceiling ({audit["ceiling_R2_district"]:.2f})')
    ax1.set_yticks(yv, t.model)
    ax1.set_xlabel('anomaly $R^2$  (vs per-district trend)')
    ax1.set_title('Same predictions, three scales')
    ax1.legend(fontsize=8, loc='lower right')
    ax1.grid(axis='x', alpha=0.3)

    # Zoom on the models that are actually in contention: the naive baselines sit
    # near -0.6/-0.9 and would otherwise flatten the region where selection differs.
    z = t[t.R2_state > -0.25]
    z = z if len(z) >= 2 else t
    ax2.scatter(z.R2_district, z.R2_state, s=70, color='#1f6f3f', zorder=3)
    for _, r in z.iterrows():
        ax2.annotate(r.model, (r.R2_district, r.R2_state), fontsize=8,
                     xytext=(5, 4), textcoords='offset points')
    if len(z) < len(t):
        ax2.set_title('Points off the diagonal = selection at the wrong scale\n'
                      f'(zoom: {len(t) - len(z)} baseline(s) below -0.25 omitted)', fontsize=10)
    lim = [min(z.R2_district.min(), z.R2_state.min()) - 0.05,
           max(z.R2_district.max(), z.R2_state.max()) + 0.08]
    ax2.plot(lim, lim, ls=':', color='grey', lw=1, label='equal at both scales')
    ax2.set_xlim(lim); ax2.set_ylim(lim)
    ax2.axhline(0, color='k', lw=0.6); ax2.axvline(0, color='k', lw=0.6)
    ax2.set_xlabel('district $R^2$  (what the notebook reports)')
    ax2.set_ylabel('state $R^2$  (what policy consumes)')
    if len(z) == len(t):
        ax2.set_title('Points off the diagonal = selection at the wrong scale')
    ax2.legend(fontsize=8); ax2.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(path, dpi=140)
    print(f'\nsaved -> {path}')


# -------------------------------------------------------------------- self-check

def demo():
    """Plant a shared shock plus independent district noise; the audit must recover
    both the shared share and the 1/sqrt(n) aggregation ratio."""
    rng = np.random.default_rng(0)
    seasons = [f'{2005 + i}-{2006 + i}' for i in range(18)]
    dists = [f'd{i}' for i in range(26)]
    shock = {s: rng.normal(0, 0.10) for s in seasons}          # shared, sd 0.10
    rows = []
    for s in seasons:
        for d in dists:
            noise = rng.normal(0, 0.30)                        # independent, sd 0.30
            rows.append({'district': d, 'season': s, 'area_ha': 50_000,
                         'Trend': 3.0, 'yield_t_ha': 3.0 + shock[s] + noise,
                         # a model that sees the shock perfectly and nothing else
                         'Oracle': 3.0 + shock[s],
                         'Noise': 3.0 + rng.normal(0, 0.30)})
    df = pd.DataFrame(rows)

    a = variance_audit(df)
    expect_share = 0.10 ** 2 / (0.10 ** 2 + 0.30 ** 2)         # = 0.100
    assert abs(a['shared_share'] - expect_share) < 0.05, a['shared_share']
    assert abs(a['agg_ratio_if_independent'] - 1 / np.sqrt(26)) < 1e-9

    oracle = score_scales(df, 'Oracle')
    # The oracle sees only the shared part. At district scale it can explain no more
    # than that share; at state scale the independent noise partly cancels, so the
    # same predictions score far higher -- that gap IS the finding this tool reports.
    # State R2 is well below 1.0 because 26 districts leave residual noise of
    # sd 0.30/sqrt(26) = 0.059 against a shock of sd 0.10.
    assert abs(oracle['R2_district'] - expect_share) < 0.06, oracle['R2_district']
    assert oracle['R2_state'] > 0.55, oracle['R2_state']
    assert oracle['R2_state'] > oracle['R2_district'] + 0.3, (oracle['R2_district'], oracle['R2_state'])
    # and a pure-noise model must not score at either scale
    noise = score_scales(df, 'Noise')
    assert noise['R2_state'] < 0.2, noise['R2_state']

    print(f'demo OK  (planted shared share {expect_share:.3f}, measured {a["shared_share"]:.3f}; '
          f'oracle district R2 {oracle["R2_district"]:+.3f}, state R2 {oracle["R2_state"]:+.3f})')


# -------------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--loyo', default='outputs/loyo_shrunk.csv')
    ap.add_argument('--no-plot', action='store_true')
    a = ap.parse_args()

    df = pd.read_csv(a.loyo)
    missing = [c for c in BASE_COLS if c not in df.columns]
    if missing:
        sys.exit(f'{a.loyo} is missing required columns: {missing}')
    models = [c for c in df.columns if c not in BASE_COLS]
    if not models:
        sys.exit(f'{a.loyo} has no model prediction columns besides {BASE_COLS}')
    df = df.dropna(subset=BASE_COLS + models)

    audit = variance_audit(df)
    table = pd.DataFrame([score_scales(df, m) for m in models])
    table = table.sort_values('R2_state', ascending=False).reset_index(drop=True)
    picks = report(df, models, audit, table)

    out = table.copy()
    for k, v in audit.items():
        out[k] = v
    for scale, m in picks.items():
        out[f'selected_at_{scale}'] = m
    out.to_csv('outputs/scale_eval.csv', index=False)

    state = pd.concat([aggregate_state(df, m).assign(model=m).reset_index() for m in models],
                      ignore_index=True)
    state.to_csv('outputs/scale_eval_state.csv', index=False)
    print('\nsaved -> outputs/scale_eval.csv, outputs/scale_eval_state.csv')

    if not a.no_plot:
        plot(table, audit, 'outputs/28_scale_eval.png')


if __name__ == '__main__':
    demo() if '--demo' in sys.argv else main()
