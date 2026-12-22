"""Map DES district names onto the geoBoundaries names in wheatbelt_districts.geojson.

DES and geoBoundaries disagree three ways: spelling (Dholpur/Dhaulpur), spacing
(Barabanki/Bara Banki) and real renamings (Aurangabad -> Chhatrapati Sambhajinagar).
Spelling and spacing are resolved by fuzzy match; renamings cannot be and are listed
explicitly below. Districts created after the boundary file are folded into their
parent, the same trick the notebook's PARENT dict uses for Gujarat.

Usage: python harmonise_india_names.py          # writes the harmonised CSV
       python harmonise_india_names.py --demo
"""
import difflib, sys
import pandas as pd, geopandas as gpd

SRC = 'data/yield_india/wheat_india_district_yield.csv'
DST = 'data/yield_india/wheat_india_district_yield_harmonised.csv'
BND = 'data/boundaries/wheatbelt_districts.geojson'

# Renamings and splits fuzzy matching cannot find. '' = drop (no boundary available).
MANUAL = {
    'Ahilyanagar': 'Ahmadnagar',                  # renamed 2024
    'Chhatrapati Sambhajinagar': 'Aurangabad',    # renamed 2023
    'Dharashiv': 'Osmanabad',                     # renamed 2023
    'Beed': 'Bid',
    'Dang': 'The Dangs',
    'Botad': 'Bhavnagar',                         # carved from Bhavnagar 2013
    'Chhotaudepur': 'Chhota Udaipur',
    'Agar malwa': 'Shajapur',                     # carved from Shajapur 2013
    'Charki dadri': 'Bhiwani',                    # carved from Bhiwani 2016
    'Amroha': 'Jyotiba Phule Nagar',              # same district, older name
    'Hathras': 'Mahamaya Nagar',                  # same district, older name
    'Kasganj': 'Kanshiram Nagar',
    'Sambhal': 'Moradabad',                       # carved 2011
    'Shamli': 'Muzaffarnagar',                    # carved 2011
    'Hapur': 'Ghaziabad',                         # carved 2011
    'Prayagraj': 'Allahabad',
    'Ayodhya': 'Faizabad',
}
CUTOFF = 0.80


def build_map(des_names, bnd_names):
    """DES name -> boundary name. Returns (mapping, unresolved)."""
    exact = {n.lower(): n for n in bnd_names}
    out, bad = {}, []
    for n in sorted(set(des_names)):
        if n.lower() in exact:
            out[n] = exact[n.lower()]
        elif n in MANUAL:
            t = MANUAL[n]
            if t.lower() in exact:
                out[n] = exact[t.lower()]
            else:
                bad.append(f'{n} -> {t} (target missing from boundaries)')
        else:
            c = difflib.get_close_matches(n, bnd_names, 1, CUTOFF)
            if c:
                out[n] = c[0]
            else:
                bad.append(n)
    return out, bad


def main():
    d = pd.read_csv(SRC)
    g = gpd.read_file(BND)
    names = sorted(g.shapeName.unique())
    m, bad = build_map(d.district, names)
    d['district_des'] = d.district
    d['district'] = d.district.map(m)
    kept = d[d.district.notna()].copy()
    # a carved-out district and its parent can both report: sum area/production, recompute yield
    agg = (kept.groupby(['state', 'district', 'season'], as_index=False)
                .agg(area_ha=('area_ha', 'sum'), production_t=('production_t', 'sum')))
    agg['yield_t_ha'] = (agg.production_t / agg.area_ha).round(2)
    agg.to_csv(DST, index=False)
    print(f'harmonised -> {DST}')
    print(f'  rows {len(d)} -> {len(agg)} after folding carved districts into parents')
    print(f'  districts matched: {d.district.notna().sum()}/{len(d)} rows '
          f'({100*d.district.notna().mean():.1f}%)')
    if bad:
        print(f'  UNRESOLVED ({len(bad)}), dropped:')
        for b in bad:
            print('   ', b)


def demo():
    """Self-check: each mapping kind resolves, and nothing maps to a non-existent boundary."""
    bnd = ['Ahmadabad', 'Bhavnagar', 'Bara Banki', 'Dhaulpur', 'Ahmadnagar', 'The Dangs']
    m, bad = build_map(['Ahmadabad', 'Barabanki', 'Dholpur', 'Ahilyanagar', 'Dang', 'Botad', 'Zzz Nowhere'], bnd)
    assert m['Ahmadabad'] == 'Ahmadabad', 'exact match failed'
    assert m['Barabanki'] == 'Bara Banki', 'spacing fuzzy match failed'
    assert m['Dholpur'] == 'Dhaulpur', 'spelling fuzzy match failed'
    assert m['Ahilyanagar'] == 'Ahmadnagar', 'manual rename failed'
    assert m['Dang'] == 'The Dangs', 'manual rename failed'
    assert m['Botad'] == 'Bhavnagar', 'carved-district parent fold failed'
    assert 'Zzz Nowhere' not in m and 'Zzz Nowhere' in bad, 'unknown name must not be guessed'
    assert set(m.values()) <= set(bnd), 'mapped to a name with no boundary'
    print('demo OK ->', len(m), 'mapped,', len(bad), 'unresolved')


if __name__ == '__main__':
    demo() if '--demo' in sys.argv else main()
