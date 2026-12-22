"""Daily ERA5-Land weather per district, 1 Oct .. 15 Jan, cropland-masked.

Feeds the thermal-time (GDD) phenology clock and a bucket soil-water balance:
both need DAILY values, which the monthly window aggregates cannot supply.
Stops at 15 January, the forecast issue date, so no post-cutoff leakage.

Usage: python download_daily.py <gee-project-id>
Re-runs resume: a season whose CSV already exists is skipped.
"""
import sys, os, json
import ee, geopandas as gpd, pandas as pd

ee.Initialize(project=sys.argv[1])
B, OUT = 'data/boundaries', 'data/features_daily'
os.makedirs(OUT, exist_ok=True)

g = gpd.read_file(f'{B}/gujarat_districts.geojson')[['shapeName', 'shapeID', 'geometry']]
g['geometry'] = g.simplify(0.002)
FC = ee.FeatureCollection(json.loads(g.to_json()))
CROP = ee.ImageCollection('ESA/WorldCover/v200').first().eq(40)

VARS = ['temperature_2m_min', 'temperature_2m_max',
        'total_precipitation_sum', 'surface_solar_radiation_downwards_sum']

def daily(a, b):
    c = ee.ImageCollection('ECMWF/ERA5_LAND/DAILY_AGGR').filterDate(a, b).select(VARS)
    def one(i):
        d = (i.select(['temperature_2m_min', 'temperature_2m_max']).subtract(273.15)
             .addBands(i.select('total_precipitation_sum').multiply(1000))      # m -> mm
             .addBands(i.select('surface_solar_radiation_downwards_sum').divide(1e6))
             .updateMask(CROP))
        return d.reduceRegions(FC, ee.Reducer.mean(), 1000).map(
            lambda f: f.set('date', i.date().format('YYYY-MM-dd')))
    return c.map(one).flatten()

for y in range(2005, 2026):
    season = f'{y}-{y+1}'
    path = f'{OUT}/daily_district_{season}.csv'
    if os.path.exists(path):
        print('skip', season); continue
    try:
        # fetch in two halves: one season at once can exceed the request limit
        rows = []
        for a, b in [(f'{y}-10-01', f'{y}-12-01'), (f'{y}-12-01', f'{y+1}-01-16')]:
            rows += [f['properties'] for f in daily(a, b).getInfo()['features']]
        df = pd.DataFrame(rows)
        df.to_csv(path, index=False)
        print(f'wrote {season}: {len(df)} district-days')
    except Exception as ex:
        print(f'ERR {season}: {str(ex)[:140]}')
