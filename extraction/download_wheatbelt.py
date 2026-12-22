"""MODIS VI/GPP + ET for all wheat-belt districts (pretraining pool), seasons 2005-06..2025-26, Oct..15 Jan.
Same bands, mask, reducers and windows as download_modis.py / download_et.py so features are identical to Gujarat's.
Usage: python download_wheatbelt.py <gee-project-id>   (resumes; skips existing CSVs)
"""
import sys, os, json, time
import socket
import ee, geopandas as gpd, pandas as pd

# ponytail: a stalled HTTPS read (not a dropped one) hung an unattended run for
# 12 min with no exception to retry on. A global socket timeout turns that hang
# into an error the retry loop below can actually catch.
socket.setdefaulttimeout(300)

ee.Initialize(project=sys.argv[1])
OUT = 'data/features_wheatbelt'
os.makedirs(OUT, exist_ok=True)
CROP = ee.ImageCollection('ESA/WorldCover/v200').first().eq(40)  # ponytail: 2021 mask applied to all years, as in Gujarat
R = (ee.Reducer.mean().combine(ee.Reducer.stdDev(), '', True).combine(ee.Reducer.median(), '', True)
     .combine(ee.Reducer.percentile([10, 90]), '', True))

g = gpd.read_file('data/boundaries/wheatbelt_districts.geojson')[['shapeName', 'shapeID', 'state', 'geometry']]
g['geometry'] = g.simplify(0.002)
FC = ee.FeatureCollection(json.loads(g.to_json()))
N = len(g)


def img(a, b):
    v = (ee.ImageCollection('MODIS/061/MOD13A1').filterDate(a, b)
         .map(lambda i: i.select(['NDVI', 'EVI']).multiply(1e-4).updateMask(i.select('SummaryQA').lte(1))))
    gpp = (ee.ImageCollection('MODIS/061/MOD17A2HGF').filterDate('2000-01-01', '2025-12-27')
           .merge(ee.ImageCollection('MODIS/061/MOD17A2H').filterDate('2025-12-27', '2030-01-01'))
           .filterDate(a, b).select('Gpp'))
    et = (ee.ImageCollection('MODIS/061/MOD16A2GF').filterDate('2000-01-01', '2025-12-27')
          .merge(ee.ImageCollection('MODIS/061/MOD16A2').filterDate('2025-12-27', '2030-01-01'))
          .filterDate(a, b).select(['ET', 'PET']))
    s = et.sum().multiply(0.1)
    return (v.mean().regexpRename('^', 'mod_')
            .addBands(v.select('NDVI').max().rename('mod_NDVI_peak'))
            .addBands(gpp.sum().multiply(1e-4).rename('mod_GPP_sum'))
            .addBands(s.rename(['ET_sum_mm', 'PET_sum_mm']))
            .addBands(s.select('ET').divide(s.select('PET')).rename('ET_PET_ratio'))
            .updateMask(CROP))


for y in range(2005, 2026):
    for p, a, b in [('oct', f'{y}-10-01', f'{y}-11-01'), ('nov', f'{y}-11-01', f'{y}-12-01'),
                    ('dec', f'{y}-12-01', f'{y+1}-01-01'), ('jan15', f'{y+1}-01-01', f'{y+1}-01-16')]:
        path = f'{OUT}/wb_district_{y}-{y+1}_{p}.csv'
        if os.path.exists(path):
            continue
        rows = []
        for i in range(0, N, 50):
            part = ee.FeatureCollection(FC.toList(50, i))
            # ponytail: retry transient network/quota drops; a 6 h unattended job
            # was already killed once by a DNS blip mid-run.
            for attempt in range(6):
                try:
                    r = img(a, b).reduceRegions(part, R, 500, tileScale=4).map(lambda f: f.setGeometry(None))
                    rows += [f['properties'] for f in r.getInfo()['features']]
                    break
                except Exception as exc:
                    if attempt == 5:
                        raise
                    wait = 20 * (attempt + 1)
                    print(f'  retry {attempt+1}/5 in {wait}s after {type(exc).__name__}', flush=True)
                    time.sleep(wait)
        pd.DataFrame(rows).assign(season=f'{y}-{y+1}', period=p).to_csv(path, index=False)
        print('saved', path, len(rows), flush=True)
print('done')
