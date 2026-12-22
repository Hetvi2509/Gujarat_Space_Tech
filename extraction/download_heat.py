"""ERA5-Land Feb-Mar grain-filling heat per district (cropland-masked), harvest years 2006..2026.
Half-month windows so a forecast can mix observed and scenario heat: feb1, feb2, mar1, mar2.
Usage: python download_heat.py <gee-project-id>   (resumes; skips existing CSVs)
"""
import sys, os, json
import ee, geopandas as gpd, pandas as pd

ee.Initialize(project=sys.argv[1])
OUT = 'data/features_heat'
os.makedirs(OUT, exist_ok=True)
g = gpd.read_file('data/boundaries/gujarat_districts.geojson')[['shapeName', 'shapeID', 'geometry']]
g['geometry'] = g.simplify(0.002)
FC = ee.FeatureCollection(json.loads(g.to_json()))
CROP = ee.ImageCollection('ESA/WorldCover/v200').first().eq(40)


def heat(a, b):
    tx = (ee.ImageCollection('ECMWF/ERA5_LAND/DAILY_AGGR').filterDate(a, b)
          .select('temperature_2m_max').map(lambda i: i.subtract(273.15)))
    return ee.Image.cat([
        tx.mean().rename('tmax_mean'),
        tx.map(lambda i: i.subtract(30).max(0)).sum().rename('kdd30'),   # killing degree-days above 30 C
        tx.map(lambda i: i.gt(34)).sum().rename('days_gt34'),            # grain-filling heat-stress days
        tx.max().rename('tmax_max'),
    ]).updateMask(CROP)


for y in range(2006, 2027):  # harvest year; season = (y-1)-y
    for p, a, b in [('feb1', f'{y}-02-01', f'{y}-02-16'), ('feb2', f'{y}-02-16', f'{y}-03-01'),
                    ('mar1', f'{y}-03-01', f'{y}-03-16'), ('mar2', f'{y}-03-16', f'{y}-04-01')]:
        path = f'{OUT}/heat_district_{y-1}-{y}_{p}.csv'
        if os.path.exists(path):
            continue
        r = heat(a, b).reduceRegions(FC, ee.Reducer.mean(), 1000, tileScale=4).map(lambda f: f.setGeometry(None))
        rows = [f['properties'] for f in r.getInfo()['features']]
        pd.DataFrame(rows).assign(season=f'{y-1}-{y}', period=p).to_csv(path, index=False)
        print('saved', path)
print('done')
