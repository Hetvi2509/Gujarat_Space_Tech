"""All-India ADM2 (district) boundaries from geoBoundaries - same source/schema as the Gujarat file.
Keeps only the wheat-belt states used for pretraining.
Usage: python download_india_boundaries.py
"""
import os, urllib.request, json
import geopandas as gpd

def fetch(url, path=None):
    r = urllib.request.Request(url, headers={'User-Agent': 'research-client'})
    with urllib.request.urlopen(r, timeout=120) as f:
        data = f.read()
    if path:
        open(path, 'wb').write(data)
        return path
    return json.loads(data)

OUT = 'data/boundaries'
URL = 'https://www.geoboundaries.org/api/current/gbOpen/IND/ADM2/'
RAW = f'{OUT}/india_districts.geojson'

# Wheat belt: states with large rabi wheat area and DES district records.
# ponytail: Gujarat included so the same pipeline can rebuild it identically.
STATES = ['Gujarat', 'Punjab', 'Haryana', 'Uttar Pradesh', 'Madhya Pradesh',
          'Rajasthan', 'Bihar', 'Maharashtra', 'Uttarakhand', 'Himachal Pradesh']

os.makedirs(OUT, exist_ok=True)
if not os.path.exists(RAW):
    src = fetch(URL)['gjDownloadURL']
    print('downloading', src)
    fetch(src, RAW)

g = gpd.read_file(RAW)
print('all-India ADM2 polygons:', len(g), '| columns:', g.columns.tolist())

# geoBoundaries ADM2 has no state column; attach it by spatial join with ADM1.
ADM1 = f'{OUT}/india_states.geojson'
if not os.path.exists(ADM1):
    m1 = fetch('https://www.geoboundaries.org/api/current/gbOpen/IND/ADM1/')
    fetch(m1['gjDownloadURL'], ADM1)
s = gpd.read_file(ADM1)[['shapeName', 'geometry']].rename(columns={'shapeName': 'state'})

j = gpd.sjoin(g.assign(geometry=g.geometry.representative_point()), s, how='left', predicate='within')
g['state'] = j['state'].values
keep = g[g.state.isin(STATES)].copy()
keep.geometry = gpd.read_file(RAW).loc[keep.index, 'geometry']   # restore full polygons
keep[['shapeName', 'shapeID', 'state', 'geometry']].to_file(f'{OUT}/wheatbelt_districts.geojson', driver='GeoJSON')
print('wheat-belt districts kept:', len(keep))
print(keep.state.value_counts().to_string())
