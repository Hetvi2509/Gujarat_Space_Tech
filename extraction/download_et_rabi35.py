"""MODIS evapotranspiration (MOD16A2GF/MOD16A2), 500 m, seasons 2005-06..2025-26, Oct..15 Jan, cropland-masked.
Usage: python download_modis.py <gee-project-id>   (resumes; skips existing CSVs)
"""
import sys, os, json
import ee, geopandas as gpd, pandas as pd

ee.Initialize(project=sys.argv[1])
B, OUT = 'data/boundaries', 'data/features_et_rabi35'
os.makedirs(OUT, exist_ok=True)
CROP = ee.Image('projects/plated-reducer-465014-v7/assets/mask_rabi35').unmask(0).eq(1)  # NRSC LULC rabi mask (rabi35), union of 2016-17..2020-21
R = (ee.Reducer.mean().combine(ee.Reducer.stdDev(), '', True).combine(ee.Reducer.median(), '', True)
     .combine(ee.Reducer.percentile([10, 90]), '', True))


def units(name):
    g = gpd.read_file(f'{B}/gujarat_{name}.geojson')[['shapeName', 'shapeID', 'geometry']]
    g['geometry'] = g.simplify(0.002)
    return ee.FeatureCollection(json.loads(g.to_json()))


def img(a, b):
    # ET/PET kg/m2 per 8 days (scale 0.1). GF covers 2000-2025; plain 061 fills after.
    c = (ee.ImageCollection('MODIS/061/MOD16A2GF').filterDate('2000-01-01', '2025-12-27')
         .merge(ee.ImageCollection('MODIS/061/MOD16A2').filterDate('2025-12-27', '2030-01-01'))
         .filterDate(a, b).select(['ET', 'PET']))
    s = c.sum().multiply(0.1)
    return (s.rename(['ET_sum_mm', 'PET_sum_mm'])
            .addBands(s.select('ET').divide(s.select('PET')).rename('ET_PET_ratio'))
            .updateMask(CROP))


for name in ('districts', 'talukas'):
    fc = units(name)
    n = fc.size().getInfo()
    for y in range(2005, 2026):
        for p, a, b in [('oct', f'{y}-10-01', f'{y}-11-01'), ('nov', f'{y}-11-01', f'{y}-12-01'),
                        ('dec', f'{y}-12-01', f'{y+1}-01-01'), ('jan15', f'{y+1}-01-01', f'{y+1}-01-16')]:
            path = f'{OUT}/et_{name[:-1]}_{y}-{y+1}_{p}.csv'
            if os.path.exists(path):
                continue
            rows = []
            for i in range(0, n, 50):
                part = ee.FeatureCollection(fc.toList(50, i))
                r = img(a, b).reduceRegions(part, R, 500, tileScale=4).map(lambda f: f.setGeometry(None))
                rows += [f['properties'] for f in r.getInfo()['features']]
            pd.DataFrame(rows).assign(season=f'{y}-{y+1}', period=p).to_csv(path, index=False)
            print('saved', path)
print('done')
