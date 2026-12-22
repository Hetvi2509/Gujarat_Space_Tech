"""Sentinel-2 Rabi crop mask per season + Rabi-only S2 stats, per district/taluka. Uses data <= 15 Jan only.
Rule: cropland (WorldCover) AND Oct..mid-Nov NDVI p10 < 0.35 (bare/sown) AND max NDVI Dec..15 Jan > 0.5 (green-up).
ponytail: threshold heuristic; replace with classifier trained on ground-truth wheat points when available.
Usage: python download_rabi.py <gee-project-id>
"""
import sys, os, json
import ee, geopandas as gpd, pandas as pd

ee.Initialize(project=sys.argv[1])
B, OUT = 'data/boundaries', 'data/features_rabi'
os.makedirs(OUT, exist_ok=True)
CROP = ee.ImageCollection('ESA/WorldCover/v200').first().eq(40)


def units(name):
    g = gpd.read_file(f'{B}/gujarat_{name}.geojson')[['shapeName', 'shapeID', 'geometry']]
    g['geometry'] = g.simplify(0.002)
    return ee.FeatureCollection(json.loads(g.to_json()))


def s2(a, b):
    def prep(i):
        ok = i.select('SCL').remap([4, 5, 6, 7, 11], [1] * 5, 0)
        r = i.select(['B2', 'B3', 'B4', 'B5', 'B8', 'B11']).divide(1e4).updateMask(ok)
        return ee.Image.cat([r.normalizedDifference(['B8', 'B4']).rename('NDVI'),
                             r.normalizedDifference(['B8', 'B5']).rename('NDRE'),
                             r.normalizedDifference(['B8', 'B11']).rename('NDMI'),
                             r.expression('2.5*(N-R)/(N+6*R-7.5*B+1)',
                                          {'N': r.select('B8'), 'R': r.select('B4'), 'B': r.select('B2')}).rename('EVI')])
    return (ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED').filterDate(a, b)
            .filterBounds(ee.Geometry.Rectangle([68, 20, 75, 24.8]))
            .filter(ee.Filter.lt('CLOUDY_PIXEL_PERCENTAGE', 60)).map(prep))


R = ee.Reducer.mean().combine(ee.Reducer.stdDev(), '', True).combine(ee.Reducer.percentile([10, 50, 90]), '', True)
FCS = [(units('districts'), 'district'), (units('talukas'), 'taluka')]

for y in range(2017, 2026):
    octo = s2(f'{y}-10-01', f'{y}-11-16').select('NDVI').reduce(ee.Reducer.percentile([10]))  # bare at some point
    late = s2(f'{y}-12-01', f'{y+1}-01-16')
    rabi = CROP.And(octo.lt(0.35)).And(late.select('NDVI').max().gt(0.5)).unmask(0).rename('rabi')
    area = rabi.multiply(ee.Image.pixelArea()).divide(1e4).rename('rabi_ha')
    stats = late.median().updateMask(rabi).regexpRename('^', 'rabi_')
    peak = late.select('NDVI').max().updateMask(rabi).rename('rabi_NDVI_peak')
    for fc, k in FCS:
        path = f'{OUT}/rabi_{k}_{y}-{y+1}.csv'
        if os.path.exists(path):
            continue
        rows = []
        n = fc.size().getInfo()
        for i in range(0, n, 5):
          for j in range(3):  # retry timeouts
           try:
            part = ee.FeatureCollection(fc.toList(5, i))
            a = area.addBands(rabi.rename('rabi_frac')).reduceRegions(part, ee.Reducer.sum().combine(ee.Reducer.mean(), '', True), 100, tileScale=16)
            s = stats.addBands(peak).reduceRegions(a, R, 100, tileScale=16).map(lambda f: f.setGeometry(None))
            rows += [f['properties'] for f in s.getInfo()['features']]
            break
           except Exception as e:
            print('retry', i, e)
            if j == 2: raise
        df = pd.DataFrame(rows).drop(columns=['rabi_ha_mean', 'rabi_frac_sum'], errors='ignore')
        df.assign(season=f'{y}-{y+1}').to_csv(path, index=False)
        print('saved', path)
print('done')
