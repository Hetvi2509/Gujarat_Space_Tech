"""Rebuild data/yield_india/belt_panel_partial.csv from whatever wb_district_* files exist.

Only seasons with all 4 periods (oct/nov/dec/jan15) are kept. Keyed on shapeID,
never district name -- Aurangabad/Hamirpur/Pratapgarh each exist in two states.

Usage: python build_belt_panel.py
       python build_belt_panel.py --demo
"""
import glob, os, re, sys
import pandas as pd

PERIODS = ['oct', 'nov', 'dec', 'jan15']
FEAT = 'data/features_wheatbelt/wb_district_{s}_{p}.csv'
OUT = 'data/yield_india/belt_panel_partial.csv'
LAB = 'data/yield_india/wheat_india_district_yield_harmonised.csv'
BND = 'data/boundaries/wheatbelt_districts.geojson'


def complete_seasons():
    seen = {}
    for f in glob.glob('data/features_wheatbelt/wb_district_*.csv'):
        m = re.match(r'wb_district_(\d{4}-\d{4})_(\w+)\.csv', os.path.basename(f))
        if m:
            seen.setdefault(m.group(1), set()).add(m.group(2))
    return sorted(s for s, p in seen.items() if p >= set(PERIODS))


def wide(season):
    """One row per shapeID for this season, columns suffixed __<period>."""
    out = None
    for p in PERIODS:
        d = pd.read_csv(FEAT.format(s=season, p=p))
        d = d[[c for c in d.columns if c == 'shapeID' or d[c].dtype != object]]
        d = d.rename(columns={c: f'{c}__{p}' for c in d.columns if c != 'shapeID'})
        out = d if out is None else out.merge(d, on='shapeID', how='outer')
    out['season'] = season
    return out


def main():
    seasons = complete_seasons()
    print(f'complete seasons: {len(seasons)} ({seasons[0]}..{seasons[-1]})')
    feats = pd.concat([wide(s) for s in seasons], ignore_index=True)
    assert not feats.duplicated(['shapeID', 'season']).any(), 'dup shapeID/season'

    # shapeID -> (district, state); the ONLY safe way to attach labels
    import geopandas as gpd
    b = gpd.read_file(BND)[['shapeID', 'shapeName', 'state']]
    b = b.rename(columns={'shapeName': 'district'})
    feats = feats.merge(b, on='shapeID', how='left')

    lab = pd.read_csv(LAB)[['state', 'district', 'season', 'area_ha', 'production_t', 'yield_t_ha']]
    p = feats.merge(lab, on=['district', 'season', 'state'], how='inner')
    p['t'] = p.season.str[:4].astype(int) - 2005
    assert not p.duplicated(['shapeID', 'season']).any(), 'dup after label join'

    p.to_csv(OUT, index=False)
    print(f'{len(p)} rows, {p.district.nunique()} districts, {p.state.nunique()} states, '
          f'{p.season.nunique()} seasons -> {OUT}')
    print(f'nulls: {p.isna().mean().mean()*100:.2f}%')


def demo():
    """Season is complete only with all 4 periods; shapeID join beats name join."""
    seen = {'a': {'oct', 'nov', 'dec', 'jan15'}, 'b': {'oct', 'nov'}}
    assert [s for s, q in seen.items() if q >= set(PERIODS)] == ['a']

    # name-only join cross-contaminates duplicate district names
    f = pd.DataFrame({'shapeID': ['X', 'Y'], 'district': ['Aurangabad'] * 2,
                      'state': ['Bihar', 'Maharashtra'], 'ndvi': [0.5, 0.3]})
    l = pd.DataFrame({'district': ['Aurangabad'] * 2, 'state': ['Bihar', 'Maharashtra'],
                      'yield_t_ha': [2.2, 1.5]})
    assert len(f.merge(l, on='district')) == 4, 'name join should over-match'
    good = f.merge(l, on=['district', 'state'])
    assert len(good) == 2 and good.set_index('state').loc['Bihar', 'yield_t_ha'] == 2.2
    print('demo OK')


if __name__ == '__main__':
    demo() if '--demo' in sys.argv else main()
