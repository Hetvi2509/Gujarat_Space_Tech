"""NIRv (near-infrared reflectance of vegetation) per district, Oct 1 .. Jan 15.

NIRv = NDVI * NIR  (Badgley et al. 2017). It tracks the fraction of radiation
absorbed by the canopy rather than greenness alone, and Jhajharia (2025) found
it correlated with Rajasthan wheat yield as strongly as EVI. MODIS MOD09A1
8-day surface reflectance supplies NIR, which MOD13A3 does not carry.

Usage: python download_nirv.py <gee-project-id>
"""
import sys, os, json
import ee, geopandas as gpd, pandas as pd

ee.Initialize(project=sys.argv[1])
B, OUT = 'data/boundaries', 'data/features_nirv'
os.makedirs(OUT, exist_ok=True)

def load(name, key):
    g = gpd.read_file(f'{B}/gujarat_{name}.geojson')[['shapeName', 'shapeID', 'geometry']]
    g['geometry'] = g.simplify(0.002)
    return ee.FeatureCollection(json.loads(g.to_json())), key

UNITS = [load('districts', 'district')]
CROP = ee.ImageCollection('ESA/WorldCover/v200').first().eq(40)

def nirv(a, b):
    def prep(i):
        qa = i.select('QA')
        clear = qa.bitwiseAnd(3).eq(0)                       # MODLAND QA: ideal quality
        r = i.select(['sur_refl_b01', 'sur_refl_b02']).multiply(1e-4).updateMask(clear)
        red, nir = r.select('sur_refl_b01'), r.select('sur_refl_b02')
        ndvi = nir.subtract(red).divide(nir.add(red))
        return ee.Image.cat([
            ndvi.multiply(nir).rename('nirv'),
            nir.rename('nir'),
        ])
    c = ee.ImageCollection('MODIS/061/MOD09A1').filterDate(a, b).map(prep)
    return ee.Image.cat([
        c.select('nirv').mean().rename('nirv_mean'),
        c.select('nirv').max().rename('nirv_max'),
        c.select('nirv').sum().rename('nirv_cum'),
        c.select('nir').mean().rename('nir_mean'),
    ]).updateMask(CROP)

def fetch(img, fc, key, scale, path):
    if os.path.exists(path):
        print('skip', path); return
    red = ee.Reducer.mean().combine(ee.Reducer.stdDev(), '', True)
    t = img.reduceRegions(fc, red, scale).getInfo()
    rows = [{**f['properties']} for f in t['features']]
    pd.DataFrame(rows).to_csv(path, index=False)
    print('wrote', path, len(rows))

WINDOWS = {'oct': ('10-01', '11-01'), 'nov': ('11-01', '12-01'),
           'dec': ('12-01', '01-01'), 'jan15': ('01-01', '01-16')}

for y in range(2005, 2026):
    season = f'{y}-{y+1}'
    for p, (s, e) in WINDOWS.items():
        a = f'{y}-{s}' if s[:2] in ('10', '11', '12') else f'{y+1}-{s}'
        b = f'{y}-{e}' if e[:2] in ('11', '12') else f'{y+1}-{e}'
        for fc, key in UNITS:
            path = f'{OUT}/nirv_{key}_{season}_{p}.csv'
            try:
                fetch(nirv(a, b), fc, key, 250, path)
            except Exception as ex:
                print('ERR', season, p, str(ex)[:120])
