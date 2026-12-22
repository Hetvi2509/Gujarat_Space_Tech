"""All-India wheat Area/Production/Yield per district from the DES portal (data.desagri.gov.in).

Produces the pretraining labels for pretrain_finetune.py, in the SAME schema as
data/yield/gujarat_wheat_district_yield_2005_2023.csv:
    district, season, area_ha, production_t, yield_t_ha   (+ state)

How it works: the portal's on-screen report is an XHR that returns nothing useful to a
script, but the "PDF" button is a plain GET that renders the same query server-side.
We request that PDF per state and parse its text. No login needed.

Usage: python download_des_apy.py [--states Gujarat,Punjab] [--start 2005] [--end 2022]
       (resumes; skips states whose CSV already exists)
"""
import argparse, io, os, re, ssl, sys, time, urllib.parse, urllib.request
import http.cookiejar as cj
import pandas as pd, pypdf

BASE = 'https://data.desagri.gov.in'
PAGE = f'{BASE}/website/crops-apy-report-web'
PDF = f'{BASE}/report/crop/crops-printdraft-apy-report'
OUT = 'data/yield_india'
WHEAT, RABI = '2', 'R'
# States matching data/boundaries/wheatbelt_districts.geojson
WHEATBELT = ['Gujarat', 'Punjab', 'Haryana', 'Uttar Pradesh', 'Madhya Pradesh',
             'Rajasthan', 'Bihar', 'Maharashtra', 'Uttarakhand', 'Himachal Pradesh']

CTX = ssl.create_default_context()
CTX.check_hostname = False
CTX.verify_mode = ssl.CERT_NONE   # ponytail: portal's chain is incomplete; data is public and read-only


def session():
    op = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(cj.CookieJar()),
                                     urllib.request.HTTPSHandler(context=CTX))
    op.addheaders = [('User-Agent', 'research-client'), ('Referer', PAGE)]
    html = op.open(PAGE, timeout=60).read().decode('utf8', 'ignore')
    token = re.search(r'id="hdnrltoken"[^>]*value="([^"]+)"', html).group(1)
    return op, html, token


def options(html, select_id):
    block = re.search(r'<select[^>]*id="%s".*?</select>' % select_id, html, re.S).group(0)
    return [(v, n.strip()) for v, n in re.findall(r'<option[^>]*value="([^"]*)"[^>]*>([^<]*)', block) if v]


def districts_of(op, token, state_code):
    p = {'type': 'getsubBycode', 'codetype': 'fltrstates', 'code': state_code,
         'page': 'report', '_token': token}
    r = op.open(urllib.request.Request(f'{BASE}/postReq', data=urllib.parse.urlencode(p).encode()), timeout=60)
    import json
    return [str(d['districtcode']) for d in json.loads(r.read())['dtlist']]


# "2020 - 2021 Rabi 156462 407909 2.61"  — area and production may carry commas
ROW = re.compile(r'(\d{4})\s*-\s*\d{4}\s+\w+\s+([\d,]+)\s+([\d,]+(?:\.\d+)?)\s+([\d.]+)')
DIST = re.compile(r'^\s*\d+\.\s+(.+?)\s*$')


def parse(text, state):
    """Walk the PDF text: a '<n>. <Name>' line opens a district, year rows follow."""
    rows, cur = [], None
    for line in text.splitlines():
        if line.strip().lower().startswith('total'):
            cur = None
            continue
        m = ROW.search(line)
        if m and cur:
            y, a, p, yl = m.groups()
            rows.append({'state': state, 'district': cur, 'season': f'{y}-{int(y)+1}',
                         'area_ha': float(a.replace(',', '')),
                         'production_t': float(p.replace(',', '')),
                         'yield_t_ha': float(yl)})
            continue
        d = DIST.match(line)
        if d and not ROW.search(line):
            name = d.group(1).strip()
            if name.lower() != 'wheat' and not name.isdigit():
                cur = name
    return rows


def fetch(op, state_code, dist_codes, start, end):
    q = urllib.parse.urlencode({'reportformat': 'horizontal_crop_vertical_year',
                                'fltrstates': state_code, 'fltrdistricts': ','.join(dist_codes),
                                'fltrcrops': WHEAT, 'fltrseason': RABI,
                                'fltrstartyear': str(start), 'fltrendyear': str(end)})
    raw = op.open(f'{PDF}?{q}', timeout=600).read()
    if not raw.startswith(b'%PDF'):
        raise RuntimeError('not a PDF (query rejected)')
    rd = pypdf.PdfReader(io.BytesIO(raw))
    return '\n'.join(p.extract_text() or '' for p in rd.pages)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--states', default=','.join(WHEATBELT))
    ap.add_argument('--start', type=int, default=2005)
    ap.add_argument('--end', type=int, default=2022)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    op, html, token = session()
    codes = dict((n, v) for v, n in options(html, 'fltrstates'))
    want = [s.strip() for s in a.states.split(',') if s.strip()]

    for st in want:
        path = f'{OUT}/wheat_{st.replace(" ", "_").lower()}.csv'
        if os.path.exists(path):
            print('skip (exists)', path)
            continue
        if st not in codes:
            print('!! unknown state, portal spells it differently:', st)
            continue
        try:
            dc = districts_of(op, token, codes[st])
            text = fetch(op, codes[st], dc, a.start, a.end)
            rows = parse(text, st)
        except Exception as e:
            print(f'!! {st}: {type(e).__name__}: {e}')
            continue
        if not rows:
            print(f'!! {st}: no rows parsed')
            continue
        df = pd.DataFrame(rows).drop_duplicates(['district', 'season'])
        df.to_csv(path, index=False)
        print(f'saved {path}  {len(df)} rows  {df.district.nunique()} districts  '
              f'{df.season.min()}..{df.season.max()}')
        time.sleep(2)   # ponytail: be polite to a public gov portal

    files = sorted(f for f in os.listdir(OUT) if f.startswith('wheat_'))
    if files:
        allo = pd.concat([pd.read_csv(f'{OUT}/{f}') for f in files
                          if f != 'wheat_india_district_yield.csv'], ignore_index=True)
        allo = allo.drop_duplicates(['state', 'district', 'season'])
        allo.to_csv(f'{OUT}/wheat_india_district_yield.csv', index=False)
        print(f'\ncombined -> {OUT}/wheat_india_district_yield.csv  {len(allo)} rows, '
              f'{allo.district.nunique()} districts, {allo.state.nunique()} states')


def demo():
    """Self-check: the PDF-text parser must pick up districts and reject totals."""
    txt = ('Gujarat\n1. Wheat\n1. Ahmadabad\n'
           '2020 - 2021 Rabi 156462 407909 2.61\n'
           '2021 - 2022 Rabi 162,467 412,514 2.54\n'
           'Total Wheat 472203 1180593 2.5\n'
           '2. Amreli\n2020 - 2021 Rabi 1000 2500 2.5\n')
    r = parse(txt, 'Gujarat')
    assert len(r) == 3, r
    assert r[0] == {'state': 'Gujarat', 'district': 'Ahmadabad', 'season': '2020-2021',
                    'area_ha': 156462.0, 'production_t': 407909.0, 'yield_t_ha': 2.61}, r[0]
    assert r[1]['area_ha'] == 162467.0, 'comma thousands not stripped'
    assert r[2]['district'] == 'Amreli', 'district did not switch'
    assert all(x['district'] != 'Wheat' for x in r), 'crop line parsed as a district'
    assert not any(x['area_ha'] == 472203.0 for x in r), 'Total row leaked in'
    print('demo OK ->', len(r), 'rows parsed')


if __name__ == '__main__':
    if '--demo' in sys.argv:
        demo()
    else:
        main()
