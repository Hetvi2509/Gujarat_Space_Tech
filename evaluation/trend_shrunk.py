"""Per-district trend slopes with James-Stein style shrinkage toward the pooled slope.

The notebook's Trend fits ONE slope for every district. The residual diagnostic showed
districts improve at genuinely different rates: allowing own slopes cuts residual sd
0.308 -> 0.260 (-16%) and drops lag-1 autocorrelation +0.29 -> +0.14.

Plain per-district OLS overfits at n=18 (a slope fitted on 18 noisy points is itself
noisy), so each district's slope is shrunk toward the pooled slope by its reliability:

    b_d = w_d * b_ols_d + (1 - w_d) * b_pooled
    w_d = tau^2 / (tau^2 + se_d^2)

tau^2 = between-district slope variance net of sampling noise (method of moments),
se_d^2 = sampling variance of that district's OLS slope. A district with few or noisy
observations gets w ~ 0 and keeps the pooled slope; a long clean series gets w ~ 1.

Usage: python trend_shrunk.py --demo
"""
import sys
import numpy as np, pandas as pd


class TrendShrunk:
    """yield = a_d + b_d * t, b_d shrunk toward the pooled within-district slope."""

    def __init__(self, shrink=True, min_n=10, cap=3.0):
        # min_n: districts with fewer seasons keep the pooled slope outright. Gujarat's
        # carved districts (Dang n=8, Gir somnath n=9) have steep genuine short-record
        # trends that do not extrapolate -- Gir somnath's OLS slope is +0.26 t/ha/yr,
        # which would add 4.7 t/ha over the panel.
        # cap: final slopes are clipped to cap * |pooled| as a last guard.
        self.shrink, self.min_n, self.cap = shrink, min_n, cap

    def fit(self, d, t, y):
        g = pd.DataFrame({'d': np.asarray(d), 't': np.asarray(t, float),
                          'y': np.asarray(y, float)})
        # pooled within-district slope (identical to the notebook's Trend)
        tc = g.t - g.groupby('d').t.transform('mean')
        yc = g.y - g.groupby('d').y.transform('mean')
        self.b0 = float((tc * yc).sum() / (tc ** 2).sum())

        if not self.shrink:
            self.b = pd.Series(self.b0, index=g.d.unique())
        else:
            stats = []
            for dd, gg in g.groupby('d'):
                n = len(gg)
                sxx = float(((gg.t - gg.t.mean()) ** 2).sum())
                if n < self.min_n or sxx < 1e-9:   # too short to trust a slope
                    stats.append((dd, self.b0, np.inf)); continue
                b_ols = float(((gg.t - gg.t.mean()) * (gg.y - gg.y.mean())).sum() / sxx)
                resid = gg.y - (gg.y.mean() + b_ols * (gg.t - gg.t.mean()))
                s2 = float((resid ** 2).sum() / max(n - 2, 1))
                stats.append((dd, b_ols, s2 / sxx))     # se^2 of the slope
            S = pd.DataFrame(stats, columns=['d', 'b_ols', 'se2']).set_index('d')
            ok = np.isfinite(S.se2)
            # method of moments: observed slope spread minus mean sampling variance
            tau2 = max(float(S.b_ols[ok].var(ddof=1) - S.se2[ok].mean()), 0.0)
            w = tau2 / (tau2 + S.se2) if tau2 > 0 else pd.Series(0.0, index=S.index)
            w = w.fillna(0.0).clip(0, 1)
            b = w * S.b_ols + (1 - w) * self.b0
            lim = self.cap * abs(self.b0)
            self.b = b.clip(self.b0 - lim, self.b0 + lim)
            self.tau2, self.w = tau2, w

        bd = g.d.map(self.b).fillna(self.b0).values
        self.a = (g.y - bd * g.t).groupby(g.d).mean()
        self.a0 = float((g.y - self.b0 * g.t).mean())
        return self

    def predict(self, d, t):
        d = np.asarray(d); t = np.asarray(t, float)
        a = self.a.reindex(d).fillna(self.a0).values
        b = self.b.reindex(d).fillna(self.b0).values
        return a + b * t


def demo():
    """Shrinkage recovers real slope differences and ignores fake ones."""
    rng = np.random.default_rng(0)

    # A: districts genuinely differ in slope -> shrinkage should keep much of it
    rows = []
    true_b = {f'd{i}': 0.02 + 0.04 * (i % 3) for i in range(12)}
    for d, b in true_b.items():
        for t in range(18):
            rows.append({'d': d, 't': t, 'y': 2.5 + b * t + rng.normal(0, 0.15)})
    g = pd.DataFrame(rows)
    m = TrendShrunk().fit(g.d, g.t, g.y)
    spread_true = np.std(list(true_b.values()))
    spread_est = float(m.b.std())
    assert spread_est > 0.5 * spread_true, f'over-shrunk: {spread_est:.4f} vs {spread_true:.4f}'

    # B: all districts share ONE slope -> shrinkage should collapse toward pooled
    rows = [{'d': f'd{i}', 't': t, 'y': 2.5 + 0.03 * t + rng.normal(0, 0.4)}
            for i in range(12) for t in range(18)]
    g2 = pd.DataFrame(rows)
    m2 = TrendShrunk().fit(g2.d, g2.t, g2.y)
    ols_spread = g2.groupby('d').apply(
        lambda x: np.polyfit(x.t, x.y, 1)[0], include_groups=False).std()
    assert float(m2.b.std()) < ols_spread, 'shrinkage did not shrink noise'

    # C: matches the pooled Trend exactly when shrink is off
    m3 = TrendShrunk(shrink=False).fit(g.d, g.t, g.y)
    assert np.allclose(m3.b.values, m3.b0), 'shrink=False must be the pooled slope'

    # D: unseen district falls back to pooled, no crash
    p = m.predict(['NEW_DISTRICT'], [5])
    assert np.isfinite(p).all(), 'unseen district must fall back'

    # E: a short, steep series must NOT get its own slope (the Gir somnath case)
    rows = [{'d': 'long', 't': t, 'y': 2.5 + 0.03 * t + rng.normal(0, 0.1)} for t in range(18)]
    rows += [{'d': 'short', 't': t, 'y': 1.0 + 0.30 * t} for t in range(9)]   # steep, n=9
    g5 = pd.DataFrame(rows)
    m5 = TrendShrunk(min_n=10).fit(g5.d, g5.t, g5.y)
    assert abs(m5.b['short'] - m5.b0) < 1e-9, 'short series must keep the pooled slope'

    # F: cap bounds any surviving slope
    m6 = TrendShrunk(min_n=2, cap=2.0).fit(g5.d, g5.t, g5.y)
    assert abs(m6.b['short'] - m6.b0) <= 2.0 * abs(m6.b0) + 1e-9, 'cap not applied'

    print(f'demo OK (true slope sd {spread_true:.4f} -> kept {spread_est:.4f}; '
          f'noise-only sd {ols_spread:.4f} -> {m2.b.std():.4f}; short series guarded)')


if __name__ == '__main__':
    demo() if '--demo' in sys.argv else print(__doc__)
