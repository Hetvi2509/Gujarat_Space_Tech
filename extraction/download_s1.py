"""Sentinel-1 GRD C-band backscatter per Gujarat district, seasons 2015-16..2025-26, Oct..15 Jan.
VV, VH and the VH/VV ratio are all kept: the literature disagrees on which polarisation
carries the wheat biomass signal (VV negative-correlated in some studies, VH/VV ratio R2>0.6 in others),
so the model chooses rather than us.
Usage: python download_s1.py <gee-project-id>   (resumes; skips existing CSVs)
"""
import sys, os, json
import ee, geopandas as gpd, pandas as pd

ee.Initialize(project=sys.argv[1])
OUT = 'data/features_s1'
os.makedirs(OUT, exist_ok=True)
CROP = ee.ImageCollection('ESA/WorldCover/v200').first().eq(40)
R = (ee.Reducer.mean().combine(ee.Reducer.stdDev(), '', True).combine(ee.Reducer.median(), '', True)
     .combine(ee.Reducer.percentile([10, 90]), '', True))

g = gpd.read_file('data/boundaries/gujarat_districts.geojson')[['shapeName', 'shapeID', 'geometry']]
g['geometry'] = g.simplify(0.002)
FC = ee.FeatureCollection(json.loads(g.to_json()))
N = len(g)


def img(a, b):
    # IW GRD, descending only: one orbit direction keeps the backscatter time series comparable.
    c = (ee.ImageCollection('COPERNICUS/S1_GRD').filterDate(a, b)
         .filter(ee.Filter.eq('instrumentMode', 'IW'))
         .filter(ee.Filter.eq('orbitProperties_pass', 'DESCENDING'))
         .filter(ee.Filter.listContains('transmitterReceiverPolarisation', 'VV'))
         .filter(ee.Filter.listContains('transmitterReceiverPolarisation', 'VH'))
         .select(['VV', 'VH']))
    m = c.mean()                      # dB, already terrain-corrected in this collection
    # ratio in dB is a difference; also keep the linear cross-ratio used as a biomass proxy
    lin = m.expression('10 ** (x / 10)', {'x': m})
    return (m.rename(['s1_VV', 's1_VH'])
            .addBands(m.select('VH').subtract(m.select('VV')).rename('s1_VHVV_db'))
            .addBands(lin.select('VH').divide(lin.select('VV')).rename('s1_VHVV_lin'))
            .updateMask(CROP))


for y in range(2015, 2026):
    for p, a, b in [('oct', f'{y}-10-01', f'{y}-11-01'), ('nov', f'{y}-11-01', f'{y}-12-01'),
                    ('dec', f'{y}-12-01', f'{y+1}-01-01'), ('jan15', f'{y+1}-01-01', f'{y+1}-01-16')]:
        path = f'{OUT}/s1_district_{y}-{y+1}_{p}.csv'
        if os.path.exists(path):
            continue
        rows = []
        for i in range(0, N, 50):
            part = ee.FeatureCollection(FC.toList(50, i))
            r = img(a, b).reduceRegions(part, R, 100, tileScale=4).map(lambda f: f.setGeometry(None))
            rows += [f['properties'] for f in r.getInfo()['features']]
        pd.DataFrame(rows).assign(season=f'{y}-{y+1}', period=p).to_csv(path, index=False)
        print('saved', path, len(rows))
print('done')
