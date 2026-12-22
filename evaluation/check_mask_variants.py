"""Which NRSC class combination best tracks reported wheat area?

Compares candidate masks against DES wheat area for the four LULC years. Two criteria:
  corr  - does a bigger mask mean more wheat? (across districts)
  cv    - is wheat/mask a stable ratio? (lower = mask is proportional to wheat)
A mask that is proportional to wheat is the right thing to average NDVI over.
"""
import sys
import numpy as np, pandas as pd, geopandas as gpd, rasterio, rasterio.io
from rasterio.mask import mask as rmask

NAME_MAP = {'Aravali': 'Aravalli', 'Banas Kantha': 'Banas kantha', 'Batod': 'Botad',
            'Chhota Udaipur': 'Chhotaudepur', 'Devbhumi Dwarka': 'Devbhumi dwarka',
            'Gir Somnath': 'Gir somnath', 'Panch Mahals': 'Panch mahals',
            'Sabar Kantha': 'Sabar kantha', 'The Dangs': 'Dang'}
YEARS = ['2016-2017', '2017-2018', '2018-2019', '2020-2021']
# 1718 first: it defines the 10118x12420 reference grid that 3 of the 4 years share.
FILES = ['lulc/lulc250k_1718_28544.tif', 'lulc/lulc250k_1819_28544.tif',
         'lulc/lulc250k_2021_28544.tif', 'lulc/lulc250k_1617_28544.tif']
CANDIDATES = {'3 (Rabi only)': {3}, '5 (Double/Annual)': {5}, '3+5': {3, 5},
              '3+5+6 (+fallow)': {3, 5, 6}, '3+4+5': {3, 4, 5}}


def frac_per_district(classes):
    """Union across years of 'pixel is in classes', averaged per district."""
    g = gpd.read_file('data/boundaries/gujarat_districts.geojson')
    g['district'] = g.shapeName.replace(NAME_MAP)
    g['area_km2'] = g.to_crs(3857).area / 1e6
    # 2016-17 sits on a different grid from the other three; resample every year onto
    # one reference grid before OR-ing, or the union combines misaligned pixels.
    from rasterio.enums import Resampling
    acc, prof, shp = None, None, None
    for f in FILES:
        with rasterio.open(f) as s:
            if prof is None:
                prof, shp = s.profile.copy(), (s.height, s.width)
            a = s.read(1, out_shape=shp, resampling=Resampling.nearest)
            assert a.shape == shp, (f, a.shape, shp)
        m = np.isin(a, list(classes)).astype(np.uint8)
        acc = m if acc is None else (acc | m)
    prof.update(dtype='uint8', count=1, nodata=0)

    with rasterio.io.MemoryFile() as mf:
        with mf.open(**prof) as ds:
            ds.write(acc, 1)
        with mf.open() as ds:
            out = []
            for _, r in g.to_crs(ds.crs).iterrows():
                arr, _ = rmask(ds, [r.geometry], crop=True, filled=True, nodata=0)
                out.append((r.district, float(arr[0].mean())))
    d = pd.DataFrame(out, columns=['district', 'frac']).merge(
        g[['district', 'area_km2']], on='district')
    d['mask_km2'] = d.frac * d.area_km2
    return d, float(acc.mean())


def main():
    y = pd.read_csv('data/yield/gujarat_wheat_district_yield_2005_2023.csv')
    y = y[y.season.isin(YEARS)]
    w = y.groupby('district').area_ha.mean().reset_index()
    w['wheat_km2'] = w.area_ha / 100

    lc = pd.read_csv('data/features/district_landcover.csv')
    k = [c for c in lc.columns if 'hapeName' in c or c == 'district'][0]
    lc['district'] = lc[k].replace(NAME_MAP)

    rows = []
    for name, cls in CANDIDATES.items():
        d, cover = frac_per_district(cls)
        m = d.merge(w, on='district').query('mask_km2 > 0')
        ratio = m.wheat_km2 / m.mask_km2
        rows.append({'mask': name, 'state_cover_%': 100 * cover, 'n': len(m),
                     'corr': m.wheat_km2.corr(m.mask_km2),
                     'cv': ratio.std() / ratio.mean()})

    # the incumbent, for reference
    g = gpd.read_file('data/boundaries/gujarat_districts.geojson')
    g['district'] = g.shapeName.replace(NAME_MAP)
    g['area_km2'] = g.to_crs(3857).area / 1e6
    e = g[['district', 'area_km2']].merge(lc[['district', 'lc_40']], on='district')
    e['mask_km2'] = e.lc_40 * e.area_km2
    m = e.merge(w, on='district').query('mask_km2 > 0')
    ratio = m.wheat_km2 / m.mask_km2
    rows.append({'mask': 'ESA lc_40 (current)', 'state_cover_%': 100 * e.lc_40.mean(),
                 'n': len(m), 'corr': m.wheat_km2.corr(m.mask_km2),
                 'cv': ratio.std() / ratio.mean()})

    out = pd.DataFrame(rows).sort_values('corr', ascending=False)
    print(out.round(3).to_string(index=False))
    print('\ncorr: higher is better | cv: LOWER is better (mask proportional to wheat)')


def demo():
    """Union across years, and corr/cv respond the right way to a planted mask."""
    rng = np.random.default_rng(0)
    wheat = rng.uniform(100, 1000, 30)
    good = wheat * 2 + rng.normal(0, 20, 30)      # proportional to wheat
    bad = rng.uniform(100, 2000, 30)              # unrelated
    cg, cb = np.corrcoef(wheat, good)[0, 1], np.corrcoef(wheat, bad)[0, 1]
    assert cg > 0.9 > cb, (cg, cb)
    rg, rb = wheat / good, wheat / bad
    assert (rg.std() / rg.mean()) < (rb.std() / rb.mean()), 'cv must favour the good mask'
    a = np.isin(np.array([[3, 2]], np.uint8), [3]).astype(np.uint8)
    b = np.isin(np.array([[2, 3]], np.uint8), [3]).astype(np.uint8)
    assert (a | b).sum() == 2, 'union must grow'
    print('demo OK')


if __name__ == '__main__':
    demo() if '--demo' in sys.argv else main()
