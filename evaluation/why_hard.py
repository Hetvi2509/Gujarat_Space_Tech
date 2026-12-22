"""Why is district-level wheat yield anomaly hard to predict? Decompose the variance.

Four tests, each answering one question:
  1. How much anomaly variance is a SHARED seasonal shock vs district-specific?
  2. Does predictability improve when districts are aggregated to state level?
  3. Are the DES labels internally consistent (area x yield = production)?
  4. Is the residual noise temporally random (= measurement) or structured (= missing signal)?
"""
import sys, numpy as np, pandas as pd
sys.stdout.reconfigure(encoding='utf-8', errors='replace')


class Trend:
    def fit(s, d, t, y):
        g = pd.DataFrame({'d': np.asarray(d), 't': np.asarray(t, float), 'y': np.asarray(y, float)})
        tc = g.t - g.groupby('d').t.transform('mean'); yc = g.y - g.groupby('d').y.transform('mean')
        s.b = float((tc*yc).sum()/(tc**2).sum()); s.a = g.groupby('d').y.mean() - s.b*g.groupby('d').t.mean()
        s.a0 = g.y.mean() - s.b*g.t.mean(); return s
    def predict(s, d, t):
        return s.a.reindex(np.asarray(d)).fillna(s.a0).values + s.b*np.asarray(t, float)


def main():
    y = pd.read_csv('data/yield/gujarat_wheat_district_yield_2005_2023.csv')
    y = y[pd.to_numeric(y.yield_t_ha, errors='coerce').notna()].copy()
    y['yield_t_ha'] = y.yield_t_ha.astype(float)
    y['t'] = y.season.str[:4].astype(int) - 2005
    y = y[y.area_ha >= 1000]

    tr = Trend().fit(y.district, y.t, y.yield_t_ha)
    y['anom'] = y.yield_t_ha - tr.predict(y.district, y.t)

    # --- 1. shared seasonal shock vs district-specific ---
    sm = y.groupby('season').anom.transform('mean')
    shared = sm.var() / y.anom.var()
    print('=' * 68)
    print('1. VARIANCE DECOMPOSITION of the yield anomaly')
    print('=' * 68)
    print(f'  total anomaly variance      : {y.anom.var():.4f} (sd {y.anom.std():.3f} t/ha)')
    print(f'  shared seasonal shock       : {shared*100:5.1f}%  <- all a satellite can see')
    print(f'  district-specific residual  : {(1-shared)*100:5.1f}%  <- invisible from orbit')
    print(f'  => ceiling on anomaly R2    : ~{shared:.2f}')

    # --- 2. aggregate to state level ---
    print('\n' + '=' * 68)
    print('2. DOES AGGREGATION HELP? (noise averages out, signal does not)')
    print('=' * 68)
    st = (y.assign(prod=y.yield_t_ha*y.area_ha).groupby('season')
            .agg(prod=('prod','sum'), area=('area_ha','sum')).reset_index())
    st['yld'] = st['prod'] / st['area']
    st['t'] = st.season.str[:4].astype(int) - 2005
    st['d'] = 'GJ'
    st_tr = Trend().fit(st.d, st.t, st.yld)
    st['anom'] = st.yld - st_tr.predict(st.d, st.t)
    print(f'  district anomaly sd : {y.anom.std():.3f} t/ha')
    print(f'  STATE    anomaly sd : {st.anom.std():.3f} t/ha')
    print(f'  ratio               : {st.anom.std()/y.anom.std():.2f}')
    n = y.groupby('season').size().mean()
    print(f'  if district noise were INDEPENDENT, ratio would be ~{1/np.sqrt(n):.2f} (1/sqrt({n:.0f}))')
    print('  closer to 1.00 => districts share a real common shock')
    print('  closer to 1/sqrt(n) => district variation is mostly independent noise')

    # --- 3. label self-consistency ---
    print('\n' + '=' * 68)
    print('3. ARE THE LABELS INTERNALLY CONSISTENT?')
    print('=' * 68)
    if 'production_t' in y.columns:
        d = y[y.production_t.notna() & (y.production_t > 0)]
        rel = ((d.area_ha*d.yield_t_ha - d.production_t).abs()/d.production_t)
        print(f'  |area*yield - production|/production :')
        print(f'    median {rel.median()*100:.3f}%  p90 {rel.quantile(.9)*100:.3f}%  max {rel.max()*100:.2f}%')
        print('  (small => yield is DERIVED from the other two, not measured independently)')
    else:
        print('  production column absent')

    # --- 4. is the residual temporally random? ---
    print('\n' + '=' * 68)
    print('4. IS THE DISTRICT RESIDUAL NOISE OR SIGNAL?')
    print('=' * 68)
    y['resid'] = y.anom - sm
    ac = []
    for d, g in y.sort_values('t').groupby('district'):
        if len(g) > 6:
            a, b = g.resid.values[:-1], g.resid.values[1:]
            if a.std() > 1e-9 and b.std() > 1e-9:
                ac.append(np.corrcoef(a, b)[0, 1])
    ac = np.array(ac)
    print(f'  lag-1 autocorrelation of district residual, across {len(ac)} districts:')
    print(f'    mean {ac.mean():+.3f}   median {np.median(ac):+.3f}')
    print('  ~0  => white noise: unpredictable in principle (measurement error)')
    print('  >0.3 => persistent structure: a missing feature could capture it')

    print('\n' + '=' * 68)
    print('VERDICT')
    print('=' * 68)
    print(f'  Satellite-visible share of anomaly : {shared*100:.0f}%')
    print(f'  Model currently achieves (R2)      : 0.162')
    print(f'  Fraction of the visible captured   : {0.162/shared*100:.0f}%')


def demo():
    """Decomposition is arithmetically right on a planted signal."""
    rng = np.random.default_rng(0)
    seasons, dists = range(10), range(20)
    shock = {s: rng.normal(0, 1.0) for s in seasons}           # shared
    rows = [{'district': f'd{d}', 't': s, 'season': f'{2005+s}-{2006+s}',
             'yield_t_ha': 3 + shock[s] + rng.normal(0, 1.0), 'area_ha': 5000}
            for s in seasons for d in dists]
    y = pd.DataFrame(rows)
    tr = Trend().fit(y.district, y.t, y.yield_t_ha)
    y['anom'] = y.yield_t_ha - tr.predict(y.district, y.t)
    share = y.groupby('season').anom.transform('mean').var() / y.anom.var()
    # equal shared and idiosyncratic variance -> shared share should be near 0.5
    assert 0.3 < share < 0.7, f'decomposition wrong: {share}'
    print(f'demo OK (planted 50/50, measured {share:.2f})')


if __name__ == '__main__':
    demo() if '--demo' in sys.argv else main()
