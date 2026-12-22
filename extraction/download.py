"""Download Gujarat wheat-forecast features (district + taluka zonal stats) straight to ./data as CSV.
Usage: python download.py <gee-project-id>
Predictors only Oct 1 .. Jan 15 per season (no leakage). Re-run resumes (skips existing CSVs).
"""
import sys, os, json
import ee, geopandas as gpd, pandas as pd

ee.Initialize(project=sys.argv[1])
B = 'data/boundaries'
OUT = 'data/features'
os.makedirs(OUT, exist_ok=True)


def load(name, key):
    g = gpd.read_file(f'{B}/gujarat_{name}.geojson')[['shapeName', 'shapeID', 'geometry']]
    g['geometry'] = g.simplify(0.002)  # ponytail: ~200 m simplification keeps request payload small
    return ee.FeatureCollection(json.loads(g.to_json())), key


UNITS = [load('districts', 'district'), load('talukas', 'taluka')]
STATE = ee.Geometry(json.loads(gpd.read_file(f'{B}/gujarat_state.geojson').simplify(0.005).to_json())
                    ['features'][0]['geometry'])
CROP = ee.ImageCollection('ESA/WorldCover/v200').first().eq(40)


def s2(a, b):
    def prep(i):
        scl = i.select('SCL')
        ok = scl.remap([4, 5, 6, 7, 11], [1] * 5, 0)  # veg, bare, water, unclassified, snow; drops cloud/shadow
        r = i.select(['B2', 'B3', 'B4', 'B5', 'B6', 'B7', 'B8', 'B8A', 'B11', 'B12']).divide(1e4).updateMask(ok)
        v = lambda x: r.expression(x, {'B': r.select('B2'), 'R': r.select('B4'), 'N': r.select('B8')})
        nd = lambda a_, b_, n: r.normalizedDifference([a_, b_]).rename(n)
        return r.addBands([nd('B8', 'B4', 'NDVI'), v('2.5*(N-R)/(N+6*R-7.5*B+1)').rename('EVI'),
                           v('1.5*(N-R)/(N+R+0.5)').rename('SAVI'), nd('B3', 'B8', 'NDWI'), nd('B8', 'B11', 'NDMI'),
                           nd('B8', 'B3', 'GNDVI'), nd('B8', 'B5', 'NDRE'),
                           v('(2*N+1-sqrt((2*N+1)**2-8*(N-R)))/2').rename('MSAVI'), nd('B8', 'B12', 'NBR')])
    c = (ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED').filterBounds(STATE).filterDate(a, b)
         .filter(ee.Filter.lt('CLOUDY_PIXEL_PERCENTAGE', 60)).map(prep))
    return c.median().regexpRename('^', 's2_')


def s1(a, b, p):
    c = (ee.ImageCollection('COPERNICUS/S1_GRD').filterBounds(STATE).filterDate(a, b)
         .filter(ee.Filter.eq('instrumentMode', 'IW')).filter(ee.Filter.eq('orbitProperties_pass', p))
         .filter(ee.Filter.listContains('transmitterReceiverPolarisation', 'VH')).select(['VV', 'VH'])
         .map(lambda i: i.focalMedian(30, 'square', 'meters')))
    m = c.mean()
    return (m.addBands(m.select('VV').subtract(m.select('VH')).rename('VVmVH'))
            .addBands(c.reduce(ee.Reducer.stdDev())).regexpRename('^', f's1{p[:3].lower()}_'))


def wx(a, b):
    e = ee.ImageCollection('ECMWF/ERA5_LAND/DAILY_AGGR').filterDate(a, b)
    t = e.select(['temperature_2m', 'temperature_2m_min', 'temperature_2m_max']).mean().subtract(273.15)
    hot = e.select('temperature_2m_max').map(lambda i: i.gt(303.15)).sum().rename('days_tmax_gt30')
    cold = e.select('temperature_2m_min').map(lambda i: i.lt(278.15)).sum().rename('days_tmin_lt5')
    gdd = e.select('temperature_2m').map(lambda i: i.subtract(273.15).max(0)).sum().rename('gdd_base0')
    return (t.addBands([hot, cold, gdd])
            .addBands(e.select(['total_precipitation_sum', 'surface_solar_radiation_downwards_sum',
                                'total_evaporation_sum', 'potential_evaporation_sum']).sum())
            .addBands(e.select(['volumetric_soil_water_layer_1', 'volumetric_soil_water_layer_2',
                                'dewpoint_temperature_2m', 'u_component_of_wind_10m', 'v_component_of_wind_10m']).mean())
            .addBands(ee.ImageCollection('UCSB-CHG/CHIRPS/DAILY').filterDate(a, b).sum().rename('chirps_rain'))
            .regexpRename('^', 'wx_'))


def tc(a, b):  # TerraClimate monthly: vpd, aet, pet, pdsi, water deficit
    return (ee.ImageCollection('IDAHO_EPSCOR/TERRACLIMATE').filterDate(a, b)
            .select(['vpd', 'aet', 'pet', 'pdsi', 'def']).mean().regexpRename('^', 'tc_'))


def fetch(img, fc, reducer, scale, path):
    if os.path.exists(path):
        return
    rows = []
    n = fc.size().getInfo()
    for i in range(0, n, 25):  # chunks avoid compute timeouts
        part = ee.FeatureCollection(fc.toList(25, i))
        r = img.reduceRegions(part, reducer, scale, tileScale=4).map(lambda f: f.setGeometry(None))
        rows += [f['properties'] for f in r.getInfo()['features']]
    pd.DataFrame(rows).to_csv(path, index=False)
    print('saved', path, len(rows))


MS = ee.Reducer.mean().combine(ee.Reducer.stdDev(), '', True)
FULL = (MS.combine(ee.Reducer.median(), '', True).combine(ee.Reducer.minMax(), '', True)
        .combine(ee.Reducer.percentile([10, 90]), '', True))

# --- static: land cover fractions, terrain + soil over cropland
lc = ee.ImageCollection('ESA/WorldCover/v200').first()
lcf = ee.Image.cat([lc.eq(k).rename(f'lc_{k}') for k in (10, 20, 30, 40, 50, 60, 80, 90)])
dem = ee.ImageCollection('COPERNICUS/DEM/GLO30').select('DEM').mosaic().setDefaultProjection('EPSG:4326', None, 30)
olm = lambda id_, n: ee.Image(id_).select(['b0', 'b10', 'b30', 'b60']).regexpRename('^b', n + '_')
soil = ee.Image.cat([
    olm('OpenLandMap/SOL/SOL_ORGANIC-CARBON_USDA-6A1C_M/v02', 'soc'),
    olm('OpenLandMap/SOL/SOL_PH-H2O_USDA-4C1A2A_M/v02', 'ph'),
    olm('OpenLandMap/SOL/SOL_SAND-WFRACTION_USDA-3A1A1A_M/v02', 'sand'),
    olm('OpenLandMap/SOL/SOL_CLAY-WFRACTION_USDA-3A1A1A_M/v02', 'clay'),
    olm('OpenLandMap/SOL/SOL_WATERCONTENT-33KPA_USDA-4B1C_M/v01', 'whc33'),
    olm('OpenLandMap/SOL/SOL_BULKDENS-FINEEARTH_USDA-4A1H_M/v02', 'bd'),
    ee.Image('OpenLandMap/SOL/SOL_TEXTURE-CLASS_USDA-TT_M/v02').select('b0').rename('texture_0')])
static = ee.Terrain.products(dem).select(['DEM', 'slope', 'aspect']).addBands(soil).updateMask(CROP)
for fc, k in UNITS:
    fetch(lcf, fc, ee.Reducer.mean(), 100, f'{OUT}/{k}_landcover.csv')
    fetch(static, fc, MS, 250, f'{OUT}/{k}_soil_terrain.csv')

# --- seasonal: season Y = Oct Y .. 15 Jan Y+1. S2 SR over India reliable from late 2017.
for y in range(2017, 2026):
    P = [('oct', f'{y}-10-01', f'{y}-11-01'), ('nov', f'{y}-11-01', f'{y}-12-01'),
         ('dec', f'{y}-12-01', f'{y+1}-01-01'), ('jan15', f'{y+1}-01-01', f'{y+1}-01-16')]
    for name, a, b in P:
        sat = (s2(a, b).addBands([s1(a, b, 'ASCENDING'), s1(a, b, 'DESCENDING')])
               .addBands(ee.ImageCollection('GOOGLE/DYNAMICWORLD/V1').filterBounds(STATE).filterDate(a, b)
                         .select(['crops', 'grass', 'trees', 'bare', 'water', 'built', 'shrub_and_scrub'])
                         .mean().regexpRename('^', 'dw_'))
               .updateMask(CROP))
        for fc, k in UNITS:
            tag = f'{k}_{y}-{y+1}_{name}'
            # ponytail: 100 m stats scale for tractability; drop to 20 m if quota allows
            fetch(sat, fc, FULL, 100, f'{OUT}/sat_{tag}.csv')
            fetch(wx(a, b), fc, ee.Reducer.mean(), 5000, f'{OUT}/wx_{tag}.csv')
            if name != 'jan15' and ee.ImageCollection('IDAHO_EPSCOR/TERRACLIMATE').filterDate(a, b).size().getInfo():  # TerraClimate Jan is a full-month value -> would leak post-15 Jan data
                fetch(tc(a, b), fc, ee.Reducer.mean(), 4000, f'{OUT}/tc_{tag}.csv')
print('done')
