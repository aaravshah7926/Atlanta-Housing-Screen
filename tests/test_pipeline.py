"""Tests. Run with `python -m tests.test_pipeline` (or `pytest` if installed).

Unit tests use small synthetic inputs. The integration test runs the real pipeline on the real
parcel file with synthetic map layers, so every optional code path executes. Synthetic layers
are written to a temporary folder and never mixed with real outputs.
"""
import json
import shutil
import struct
import subprocess
import sys
import tempfile
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pipeline import dekalb, download, redfin  # noqa: E402
from pipeline.geo import PolygonIndex, points_in_rings, sp_to_ll  # noqa: E402
from pipeline.screening import assign_tiers  # noqa: E402


def square(x0, y0, s):
    return np.array([[x0, y0], [x0 + s, y0], [x0 + s, y0 + s], [x0, y0 + s], [x0, y0]], float)


def geojson(features):
    return {'type': 'FeatureCollection', 'features': [
        {'type': 'Feature', 'properties': p, 'geometry': {'type': 'Polygon', 'coordinates': [r.tolist() for r in rings]}}
        for rings, p in features]}


def write_polygon_shp(stem, polys, field, values):
    """Minimal polygon shapefile writer (used to fake TIGER tracts)."""
    recs = []
    for rings in polys:
        pts = np.vstack(rings)
        parts, k = [], 0
        for r in rings:
            parts.append(k); k += len(r)
        body = struct.pack('<i4d2i', 5, pts[:, 0].min(), pts[:, 1].min(), pts[:, 0].max(), pts[:, 1].max(), len(rings), len(pts))
        body += struct.pack(f'<{len(parts)}i', *parts) + pts.astype('<f8').tobytes()
        recs.append(body)
    allpts = np.vstack([np.vstack(r) for r in polys])
    bbox = (allpts[:, 0].min(), allpts[:, 1].min(), allpts[:, 0].max(), allpts[:, 1].max())
    content = b''.join(struct.pack('>2i', i + 1, len(b) // 2) + b for i, b in enumerate(recs))
    hdr = struct.pack('>7i', 9994, 0, 0, 0, 0, 0, (100 + len(content)) // 2) + struct.pack('<2i4d4d', 1000, 5, *bbox, 0, 0, 0, 0)
    Path(f'{stem}.shp').write_bytes(hdr + content)
    w = max(len(v) for v in values)
    dbf = struct.pack('<4BIHH20x', 3, 126, 1, 1, len(values), 32 + 32 + 1, 1 + w)
    dbf += field.encode().ljust(11, b'\0') + b'C' + b'\0' * 4 + bytes([w, 0]) + b'\0' * 14 + b'\r'
    dbf += b''.join(b' ' + v.encode().ljust(w) for v in values) + b'\x1a'
    Path(f'{stem}.dbf').write_bytes(dbf)


# ------------------------------------------------------------------ unit tests
def test_point_in_polygon_with_hole():
    rings = [square(0, 0, 10), square(4, 4, 2)]
    got = points_in_rings([1, 5, 11], [1, 5, 5], rings)
    assert got.tolist() == [True, False, False]


def test_projection_origin():
    lat, lon = sp_to_ll([2296583.333], [0.0])
    assert abs(lat[0] - 30.0) < 1e-6 and abs(lon[0] + 84.1666667) < 1e-6


def test_polygon_index():
    feats = [{'rings': [square(0, 0, 1)], 'props': {}}, {'rings': [square(2, 0, 1)], 'props': {}}]
    assert PolygonIndex(feats).containing([0.5, 2.5, 5], [0.5, 0.5, 0.5]).tolist() == [0, 1, -1]


def test_overpass_conversion_and_stitching():
    data = {'elements': [
        {'type': 'way', 'id': 1, 'tags': {'building': 'yes'},
         'geometry': [{'lat': 0, 'lon': 0}, {'lat': 0, 'lon': 1}, {'lat': 1, 'lon': 1}, {'lat': 0, 'lon': 0}]},
        {'type': 'relation', 'id': 2, 'tags': {'leisure': 'park', 'name': 'Test Park'}, 'members': [
            {'role': 'outer', 'geometry': [{'lat': 0, 'lon': 0}, {'lat': 0, 'lon': 2}, {'lat': 2, 'lon': 2}]},
            {'role': 'outer', 'geometry': [{'lat': 2, 'lon': 2}, {'lat': 2, 'lon': 0}, {'lat': 0, 'lon': 0}]}]}]}
    feats = download.overpass_to_features(data)
    assert len(feats) == 2 and feats[1]['geometry']['type'] == 'MultiPolygon'
    assert feats[1]['properties']['name'] == 'Test Park'


def test_acs_shares():
    rows = [{'state': '13', 'county': '121', 'tract': '000100', 'NAME': 'a', 'B25003_001E': '100', 'B25003_003E': '60',
             'B25070_001E': '60', 'B25070_007E': '5', 'B25070_008E': '5', 'B25070_009E': '10', 'B25070_010E': '20',
             'B25070_011E': '0'},
            {'state': '13', 'county': '121', 'tract': '000200', 'NAME': 'b', 'B25003_001E': '100', 'B25003_003E': '20',
             'B25070_001E': '20', 'B25070_007E': '1', 'B25070_008E': '1', 'B25070_009E': '1', 'B25070_010E': '1',
             'B25070_011E': '-666666666'}]
    t = download.acs_frame(rows)
    a = t.set_index('GEOID').loc['13121000100']
    assert abs(a.renter_share - 0.6) < 1e-9 and abs(a.burden30_share - 40 / 60) < 1e-9 and abs(a.burden50_share - 20 / 60) < 1e-9
    assert a.need_pctile > t.set_index('GEOID').loc['13121000200'].need_pctile


def _row(**kw):
    base = dict(first_status='Verify first', hard_flag=False, w_eq=120.0, cl_acres=1.0, acres=1.0, homes_400ft=10,
                unplatted_id=False, owner_type='City of Atlanta', nmin=38.0, nmax=38.0, s_total=38.0)
    base.update(kw)
    return base


def test_tier_rules_with_overlays():
    tcfg = tomllib.load(open(ROOT / 'config.toml', 'rb'))['tiers']
    c = pd.DataFrame([
        _row(),                                                          # Keep
        _row(bldg_cover=0.25),                                           # Drop: built on
        _row(in_park=True, park_name='Test Park'),                       # Drop: park
        _row(zone_cat='industrial', zone_class='I-1'),                   # Keep: zoning is reported, not a land concern
        _row(first_status='Screen pass', cl_acres=40.0),                 # Review: pass inside park-like cluster
        _row(owner_type='Atlanta Housing Authority', cl_acres=40.0),     # Keep: assemblage, not park
        _row(w_eq=30.0),                                                 # Drop: sliver
    ])
    for col, fill in (('bldg_cover', np.nan), ('in_park', False), ('park_name', ''), ('zone_cat', None), ('zone_class', '')):
        if col not in c:
            c[col] = fill
        c[col] = c[col].where(c[col].notna(), fill) if fill is not None else c[col]
    c['bldg_cover'] = c['bldg_cover'].fillna(0.0)
    out = assign_tiers(c.copy(), tcfg).sort_index()
    assert out['tier'].tolist() == ['Keep', 'Drop', 'Drop', 'Keep', 'Review', 'Keep', 'Drop'], out['tier'].tolist()
    assert 'No mapped buildings' in out.loc[0, 'tier_reason']


class _NullScorer:
    def score(self, lat, lon):
        n = len(lat)
        return pd.DataFrame({'s_total': np.full(n, np.nan), 'nmin': np.full(n, np.nan), 'nmax': np.full(n, np.nan)})


def test_redfin_matching_and_dekalb(tmp=None):
    tmp = Path(tmp or tempfile.mkdtemp())
    tmp.mkdir(parents=True, exist_ok=True)
    lon0, lat0 = -84.40, 33.76
    parcels = pd.DataFrame({'PARCELID': ['P1'], 'OWNERNME1': ['CITY OF ATLANTA'], 'owner_type': ['City of Atlanta'],
                            'acres': [1.0], 'LIVUNITS': [0], 'IMPR_APPR': [0], 'CLASSCD': ['E1'],
                            'lat': [lat0 + 0.0005], 'lon': [lon0 + 0.0005],
                            'rings': [[square(lon0, lat0, 0.001)]]})
    from pipeline.geo import ll_to_ft
    parcels['x_ft'], parcels['y_ft'] = ll_to_ft(parcels['lat'], parcels['lon'])
    pd.DataFrame({'ADDRESS': ['2051 Candler Rd', '10 Somewhere St'], 'CITY': ['Decatur', 'Atlanta'],
                  'PROPERTY TYPE': ['Vacant Land', 'Single Family Residential'], 'PRICE': ['$40,000', '350000'],
                  'BEDS': [None, 3], 'LATITUDE': [lat0 + 0.0005, 33.70], 'LONGITUDE': [lon0 + 0.0005, -84.20],
                  'URL (SEE HTTPS://WWW.REDFIN.COM/...)': ['u1', 'u2']}).to_csv(tmp / 'export.csv', index=False)
    d = redfin.load_listings(tmp)
    d = redfin.enrich(d, parcels, _NullScorer(), buildings=(np.array([-84.2]), np.array([33.70]), np.array([1500.0])))
    a = d.set_index('url')
    assert a.loc['u1', 'PARCELID'] == 'P1' and a.loc['u1', 'land_signal'] == 'Listed as land'
    assert a.loc['u1', 'vacancy_evidence'] == 3 and a.loc['u2', 'bldgs_within_60ft'] == 1

    from reportlab.pdfgen import canvas
    pdf = tmp / 'list.pdf'
    cv = canvas.Canvas(str(pdf))
    cv.drawString(40, 800, '15 151 04 017   DOE JANE   2051 CANDLER RD   $1,234.56')
    cv.drawString(40, 780, 'Not a parcel line')
    cv.save()
    dk = dekalb.parse_pdfs(tmp)
    assert dk['parcel_id'].tolist() == ['15 151 04 017'] and dk['amount_due'].iloc[0] == 1234.56
    assert dk['address_guess'].iloc[0] == '2051 CANDLER RD'
    m = dekalb.cross_match(dk, d)
    assert len(m) == 1 and m['url'].iloc[0] == 'u1'



def test_redfin_scrape_parsers():
    from pipeline import redfin_scrape as rs
    gis = '{}&&' + json.dumps({'payload': {'homes': [
        {'streetLine': {'value': '0 Walthall Ct NW'}, 'city': 'Atlanta', 'state': 'GA', 'zip': '30318',
         'price': {'value': 84990}, 'propertyType': 5, 'lotSize': {'value': 11000}, 'dom': {'value': 27},
         'latLong': {'value': {'latitude': 33.79, 'longitude': -84.43}}, 'url': '/GA/Atlanta/0-Walthall-Ct/home/1',
         'mlsId': {'value': '123'}}]}})
    r = rs.parse_gis_text(gis)[0]
    assert r['ADDRESS'] == '0 Walthall Ct NW' and r['PRICE'] == 84990 and r['LATITUDE'] == 33.79
    assert r['URL'].startswith('https://www.redfin.com/GA/')
    ld = json.dumps([{'@type': 'Product', 'offers': {'price': 50000}, 'url': 'u',
                      'address': {'streetAddress': '897 Oak St NW', 'addressLocality': 'Atlanta', 'postalCode': '30318'},
                      'geo': {'latitude': 33.76, 'longitude': -84.41}}])
    r = rs.parse_jsonld([ld, 'not json'])[0]
    assert r['ADDRESS'] == '897 Oak St NW' and r['PRICE'] == 50000 and r['LONGITUDE'] == -84.41
    assert 'page_number=3' in rs._with_page('https://www.redfin.com/stingray/api/gis?al=1&page_number=1', 3)


def test_redfin_pasted_table_and_address_matching():
    tmp = Path(tempfile.mkdtemp())
    (tmp / 'redfin_land_p1.csv').write_text(',897 Oak St NW,Grove Park,"$50,000",0,—,—,—,10 days,\n'
                                             ',2319 Tiger Flowers...,DIXIE HILLS,"$59,999",0,—,—,—,13 days,\n'
                                             ',0 Oak St NW,X,"$1,000",0,—,—,—,3 days,\n')
    d = redfin.load_listings(tmp)
    assert d['address'].tolist()[0] == '897 Oak St NW' and d['price'].iloc[0] == 50000
    assert (d['property_type'].str.contains('Land')).all() and d['days_on_market'].iloc[1] == 13
    parcels = pd.DataFrame({'SITEADDRES': ['897 OAK ST NW', '2319 TIGER FLOWERS DR NW', '0 OAK ST NW', '0 OAK ST NW']})
    res = redfin.match_by_address(d['address'].tolist(), parcels)
    assert res[0] == (0, 'address (exact)') and res[1] == (1, 'address (street name)')
    assert res[2][0] == -1 and res[2][1].startswith('ambiguous')


class _Resp:
    def __init__(self, status, payload=None, text=''):
        self.status_code, self._payload, self.text = status, payload, text

    def json(self):
        if self._payload is None:
            raise ValueError('no json')
        return self._payload


def test_overpass_retries_mirrors_and_resumes(monkeypatch=None):
    tmp = Path(tempfile.mkdtemp())
    cfg = {'download': {'bbox': [0, 0, 1, 1], 'tiles': 1, 'user_agent': 'test',
                        'overpass_mirrors': ['https://a.example/api', 'https://b.example/api']},
           'paths': {'interim': str(tmp), 'buildings': str(tmp / 'b.geojson'), 'outputs': str(tmp / 'none')}}
    calls = []
    ok = {'elements': [{'type': 'way', 'id': 1, 'tags': {}, 'geometry': [
        {'lat': 0, 'lon': 0}, {'lat': 0, 'lon': 1}, {'lat': 1, 'lon': 1}, {'lat': 0, 'lon': 0}]}]}

    def fake_post(url, **kw):
        calls.append(url)
        return _Resp(502) if len(calls) == 1 else _Resp(200, ok)

    old_post, old_sleep = download.requests.post, download.time.sleep
    download.requests.post, download.time.sleep = fake_post, lambda s: None
    try:
        download.osm_buildings(cfg)
        assert calls == ['https://a.example/api', 'https://b.example/api']      # 502, then the next mirror
        n_before = len(calls)
        download.osm_buildings(cfg)                                              # rerun: tile is reused
        assert len(calls) == n_before
        gj = json.loads(Path(cfg['paths']['buildings']).read_text())
        assert len(gj['features']) == 1
    finally:
        download.requests.post, download.time.sleep = old_post, old_sleep


def test_acs_request_format_and_year_fallback():
    tmp = Path(tempfile.mkdtemp())
    cfg = {'download': {'acs_year': 2023, 'state_fips': '13', 'county_fips': ['121'], 'user_agent': 'test'},
           'paths': {'acs_csv': str(tmp / 'acs.csv')}}
    header = ['NAME', 'B25003_001E', 'B25003_003E', 'B25070_001E', 'B25070_007E', 'B25070_008E', 'B25070_009E',
              'B25070_010E', 'B25070_011E', 'state', 'county', 'tract']
    urls = []

    def fake_get(url, **kw):
        urls.append(url)
        if '/2023/' in url:
            return _Resp(200, None, '<html>error</html>')
        return _Resp(200, [header, ['t', '100', '50', '50', '5', '5', '5', '5', '0', '13', '121', '000100']])

    import os
    old_get, old_sleep = download.requests.get, download.time.sleep
    download.requests.get, download.time.sleep = fake_get, lambda s: None
    os.environ['CENSUS_API_KEY'] = 'testkey'
    try:
        download.acs_need(cfg)
    finally:
        download.requests.get, download.time.sleep = old_get, old_sleep
        del os.environ['CENSUS_API_KEY']
    assert 'in=state:13%20county:121' in urls[0] and '/2022/' in urls[1] and 'key=testkey' in urls[0]
    try:
        download.acs_need(cfg)
        raise AssertionError('should ask for a key')
    except RuntimeError as e:
        assert 'key_signup' in str(e)
    assert pd.read_csv(tmp / 'acs.csv', dtype={'GEOID': str})['GEOID'].iloc[0] == '13121000100'


def test_zoning_field_fallback():
    from pipeline import overlays
    tmp = Path(tempfile.mkdtemp())
    Path(tmp / 'z.geojson').write_text(json.dumps(geojson([([square(-84.40, 33.75, 0.01)], {'ZONING': 'I-2'})])))
    zcfg = tomllib.load(open(ROOT / 'config.toml', 'rb'))['zoning']
    c = pd.DataFrame({'lon': [-84.395], 'lat': [33.755]})
    out = overlays.zoning_join(c, tmp / 'z.geojson', zcfg)
    assert out['zone_class'].iloc[0] == 'I-2' and out['zone_cat'].iloc[0] == 'industrial'


def test_public_parks_arcgis_paging():
    tmp = Path(tempfile.mkdtemp())
    cfg = {'download': {'user_agent': 'test', 'park_services': ['https://x.example/FeatureServer']},
           'paths': {'parks': str(tmp / 'parks.geojson')}}
    poly = {'type': 'Polygon', 'coordinates': [square(0, 0, 1).tolist()]}

    def fake(url, cfg_, **kw):
        if url.endswith('FeatureServer?f=json'):
            return _Resp(200, {'layers': [{'id': 0, 'name': 'Parks'}, {'id': 1, 'name': 'Points'}]})
        if url.endswith('/0?f=json'):
            return _Resp(200, {'geometryType': 'esriGeometryPolygon'})
        if url.endswith('/1?f=json'):
            return _Resp(200, {'geometryType': 'esriGeometryPoint'})
        n = 1000 if kw['params']['resultOffset'] == 0 else 5
        return _Resp(200, {'features': [{'type': 'Feature', 'properties': {'NAME': 'P'}, 'geometry': poly}] * n})

    old = download._get
    download._get = fake
    try:
        download.parks_public(cfg)
    finally:
        download._get = old
    gj = json.loads(Path(cfg['paths']['parks']).read_text())
    assert len(gj['features']) == 1005 and gj['features'][0]['properties']['name'] == 'P'


def test_targeted_buildings_batches():
    tmp = Path(tempfile.mkdtemp())
    (tmp / 'out').mkdir()
    pd.DataFrame({'lat': [33.75 + i * 0.001 for i in range(85)], 'lon': [-84.39] * 85, 'acres': [1.0] * 85}).to_csv(
        tmp / 'out' / 'candidates_all.csv', index=False)
    cfg = {'download': {'user_agent': 'test'}, 'paths': {'outputs': str(tmp / 'out'), 'interim': str(tmp),
                                                         'buildings': str(tmp / 'b.geojson')}}
    queries = []

    def fake_query(cfg_, q):
        queries.append(q)
        return {'elements': []}

    old_q, old_sleep = download._overpass_query, download.time.sleep
    download._overpass_query, download.time.sleep = fake_query, lambda s: None
    try:
        download.osm_buildings(cfg)
        assert len(queries) == 3 and queries[0].count('way["building"]') == 40      # 85 parcels -> 40+40+5
        download.osm_buildings(cfg)
        assert len(queries) == 3                                                   # cached batches reused
    finally:
        download._overpass_query, download.time.sleep = old_q, old_sleep


def test_atlanta_zoning_lookup_and_location_guard():
    tmp = Path(tempfile.mkdtemp())
    (tmp / 'out').mkdir()
    pd.DataFrame({'lat': [33.75, 33.76], 'lon': [-84.39, -84.40]}).to_csv(tmp / 'out' / 'candidates_all.csv', index=False)
    cfg = {'download': {'user_agent': 'test'},
           'paths': {'outputs': str(tmp / 'out'), 'zoning': str(tmp / 'z.geojson')}}
    ring = [[-84.391, 33.749], [-84.389, 33.749], [-84.389, 33.751], [-84.391, 33.751], [-84.391, 33.749]]

    def fake(url, cfg_, **kw):
        if url.endswith('MapServer?f=json'):
            return _Resp(200, {'layers': [{'id': 0, 'name': 'Lots'}, {'id': 1, 'name': 'Zoning Lots'}]})
        if url.endswith('?f=json'):
            return _Resp(200, {'geometryType': 'esriGeometryPolygon'})
        return _Resp(200, {'features': [{'attributes': {'OBJECTID': 7, 'ZONECLASS': 'MRC-2-C'}, 'geometry': {'rings': [ring]}}]})

    old_get, old_sleep = download._get, download.time.sleep
    download._get, download.time.sleep = fake, lambda s: None
    try:
        download.zoning(cfg)
    finally:
        download._get, download.time.sleep = old_get, old_sleep
    gj = json.loads(Path(cfg['paths']['zoning']).read_text())
    assert len(gj['features']) == 1 and gj['features'][0]['properties']['ZONECLASS'] == 'MRC-2-C'
    from pipeline import overlays
    zcfg = tomllib.load(open(ROOT / 'config.toml', 'rb'))['zoning']
    out = overlays.zoning_join(pd.DataFrame({'lon': [-84.39], 'lat': [33.75]}), cfg['paths']['zoning'], zcfg)
    assert out['zone_class'].iloc[0] == 'MRC-2-C' and out['zone_cat'].iloc[0] == 'multifamily'
    # a layer from another city (Philadelphia coordinates) is refused
    philly = {'type': 'FeatureCollection', 'features': [{'type': 'Feature', 'properties': {'code': 'RSA5'},
              'geometry': {'type': 'Polygon', 'coordinates': [[[-75.2, 39.95], [-75.19, 39.95], [-75.19, 39.96], [-75.2, 39.95]]]}}]}
    Path(tmp / 'p.geojson').write_text(json.dumps(philly))
    out = overlays.zoning_join(pd.DataFrame({'lon': [-84.39], 'lat': [33.75]}), tmp / 'p.geojson', zcfg)
    assert out['zone_cat'].iloc[0] is None
    try:
        download.check_in_atlanta(philly['features'], 'zoning')
        raise AssertionError('should refuse')
    except RuntimeError as e:
        assert 'not in Atlanta' in str(e)


def test_atlanta_zoning_fields():
    from pipeline import overlays
    tmp = Path(tempfile.mkdtemp())
    feats = [([square(-84.40, 33.75, 0.01)], {'ZONING_CLASSIFICATION': 'R-4', 'ZONINGCODE': 'Single Family Residential'}),
             ([square(-84.38, 33.75, 0.01)], {'ZONING_CLASSIFICATION': 'SPI-16 SA1', 'ZONINGCODE': 'Special Public Interest'}),
             ([square(-84.36, 33.75, 0.01)], {'ZONING_CLASSIFICATION': 'I-2', 'ZONINGCODE': 'Industrial'})]
    Path(tmp / 'z.geojson').write_text(json.dumps(geojson(feats)))
    zcfg = tomllib.load(open(ROOT / 'config.toml', 'rb'))['zoning']
    c = pd.DataFrame({'lon': [-84.395, -84.375, -84.355, -84.2], 'lat': [33.755] * 4})
    out = overlays.zoning_join(c, tmp / 'z.geojson', zcfg)
    assert out['zone_class'].tolist() == ['R-4', 'SPI-16 SA1', 'I-2', '']
    assert out['zone_cat'].iloc[:3].tolist() == ['single_family', 'multifamily', 'industrial']
    assert pd.isna(out['zone_cat'].iloc[3]) and out['zoning_status'].iloc[3] == 'Unknown'
    assert out['zoning_status'].iloc[0] == 'Needs rezoning: single-family'


def test_development_authority_needs_building_check():
    tcfg = tomllib.load(open(ROOT / 'config.toml', 'rb'))['tiers']
    dev = 'Development authority / Invest Atlanta'
    c = pd.DataFrame([_row(owner_type=dev), _row(owner_type=dev, first_status='Screen pass'),
                      _row(owner_type=dev, bldg_cover=0.0), _row(owner_type=dev, homes_400ft=0)])
    c['bldg_cover'] = [np.nan, np.nan, 0.0, np.nan]
    c['in_park'] = False
    out = assign_tiers(c.copy(), tcfg).sort_index()
    assert out['tier'].tolist() == ['Review', 'Review', 'Review', 'Review'], out['tier'].tolist()   # footprints never clear
    assert 'tax-abatement' in out.loc[0, 'tier_reason']


def _fulton_ad_id(pid):
    """City file id -> Fulton ad style: '17 0062  LL9365' -> '17-0062-LL-936-5'; '14 013700050515' -> '14-0137-0005-051-5'."""
    s = pid.replace(' ', '')
    if 'LL' in s:
        a, b = s.split('LL')
        return f'{a[:-4]}-{a[-4:]}-LL-{b[:3]}-{b[3:]}'
    return f'{s[:-12]}-{s[-12:-8]}-{s[-8:-4]}-{s[-4:-1]}-{s[-1:]}'


def test_delinquent_fulton_parsing_and_matching():
    from pipeline import delinquent
    txt = ("TAX SALE ... PARCEL ID: 14F-0042-LL-053-5 AMOUNT DUE: $8,048.74 TAX YEARS DUE: 2019-2024 "
           "LEGAL DESCRIPTION: ALL THAT TRACT OF LAND BEING IN LAND LOT 42, 14F DISTRICT, FULTON COUNTY, GEORGIA, "
           "BEING LOCATED ON BUTNER ROAD SW. NEXT AD PARCEL ID 14 -0137-0005-051-5 AMOUNT DUE: $1,000.00 123 MAIN ST")
    rows = delinquent.parse_fulton_text(txt)
    assert [r['parcel_id'] for r in rows] == ['14F-0042-LL-053-5', '14-0137-0005-051-5']
    assert rows[0]['amount_due'] == 8048.74 and 'BUTNER' in rows[0]['address_guess'] and rows[1]['amount_due'] == 1000.0
    df = pd.DataFrame({'PARCELID': ['14F0042  LL0535', '14 013700050515', '15 203 03 122']})
    lists = pd.DataFrame({'parcel_id': ['14F-0042-LL-053-5', '14-0137-0005-051-5', '15 203 03 122', '99-9999-9999-999-9']})
    assert delinquent.match(df, lists)['parcel_row'].tolist() == [0, 1, 2, -1]


def test_delinquent_track_end_to_end():
    """Real parcel numbers in fake Fulton/DeKalb list PDFs, run through the real pipeline."""
    from pipeline.data import load_parcels, classify_owners
    from reportlab.pdfgen import canvas
    df = classify_owners(load_parcels(ROOT / 'data/raw/Tax_Parcels_2025.shp', ROOT / 'data/interim'), ROOT / 'owners.csv')
    priv = (df['owner_type'] == '') & ~df['PARCELID'].fillna('').str.match(r'^\d{2} \d{3} \d{2} \d{3}$')
    vac = df[priv & (df.LIVUNITS == 0) & (df.IMPR_APPR == 0) & (df.acres.between(0.3, 2)) & (df.compact > 0.5)].head(4)
    blt = df[priv & (df.IMPR_APPR > 50000) & (df.acres > 0.3)].head(2)
    dek = df[df['PARCELID'].fillna('').str.match(r'^\d{2} \d{3} \d{2} \d{3}$') & (df.acres > 0.3) & (df.compact > 0.5)].head(2)
    tmp = Path(tempfile.mkdtemp())
    for d in ('fulton', 'dekalb', 'redfin', 'out'):
        (tmp / d).mkdir()
    cv = canvas.Canvas(str(tmp / 'fulton' / 'sale.pdf'))
    y = 800
    for _, r in pd.concat([vac, blt]).iterrows():
        cv.drawString(30, y, f'PARCEL ID: {_fulton_ad_id(r.PARCELID)} AMOUNT DUE: $2,345.67 TAX YEARS DUE: 2022, 2023'); y -= 20
    cv.save()
    cv = canvas.Canvas(str(tmp / 'dekalb' / 'list.pdf'))
    y = 800
    for _, r in dek.iterrows():
        cv.drawString(30, y, f'{r.PARCELID}   DOE JANE   100 MAIN ST   $500.00'); y -= 20
    cv.save()
    cfg = (ROOT / 'config.toml').read_text()
    for k, v in {'"data/raw/redfin"': f'"{tmp / "redfin"}"', '"data/raw/dekalb"': f'"{tmp / "dekalb"}"',
                 'outputs       = "outputs"': f'outputs       = "{tmp / "out"}"',
                 'fulton_dir    = "data/raw/fulton"': f'fulton_dir    = "{tmp / "fulton"}"'}.items():
        assert k in cfg
        cfg = cfg.replace(k, v)
    (tmp / 'config.toml').write_text(cfg)
    r = subprocess.run([sys.executable, 'run_pipeline.py', '--config', str(tmp / 'config.toml')], cwd=ROOT,
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    L = pd.read_csv(tmp / 'out' / 'delinquent_leads.csv', dtype={'PARCELID': str})
    assert set(vac.PARCELID) <= set(L.PARCELID), 'vacant Fulton parcels should be leads'
    assert not (set(blt.PARCELID) & set(L.PARCELID)), 'parcels with buildings are excluded'
    Pz = pd.read_csv(tmp / 'out' / 'delinquent_built_preservation.csv', dtype={'PARCELID': str})
    assert set(blt.PARCELID) <= set(Pz.PARCELID), 'built delinquent parcels go to the preservation track'
    assert Pz['suggested_path'].notna().all() and 'OWNERNME1' not in Pz.columns
    assert (L[L.county == 'DeKalb']['vacancy_tax_record'].str.startswith('Unknown')).all()
    assert 'OWNERNME1' not in L.columns
    from openpyxl import load_workbook
    assert 'Delinquent leads' in load_workbook(tmp / 'out' / 'lihtc_public_land_screen.xlsx').sheetnames
    print('  ', r.stdout.split('Delinquent / tax-sale')[1][:400].replace(chr(10), ' | ') if 'Delinquent / tax-sale' in r.stdout else r.stdout[-400:])


def test_fulton_scanned_pdf_uses_ocr_and_txt():
    from pipeline import delinquent
    from reportlab.pdfgen import canvas
    tmp = Path(tempfile.mkdtemp())
    cv = canvas.Canvas(str(tmp / 'scanned.pdf')); cv.rect(50, 50, 100, 100); cv.showPage(); cv.save()   # no text, like a scan
    calls = []

    def fake_ocr(path, i):
        calls.append(i)
        return 'PARCEL ID: 14-O137-0005-051-5\nAMOUNT DUE: $1,234.56\nBEING LOCATED ON FAIRLANE DRIVE'
    d = delinquent.parse_fulton_pdfs(tmp, ocr=fake_ocr)
    assert calls == [0] and d['parcel_id'].tolist() == ['14-0137-0005-051-5'] and d['amount_due'].iloc[0] == 1234.56
    (tmp / 'copied.txt').write_text('PARCEL ID 17-0062-LL-936-5 AMOUNT DUE: $50.00')
    d = delinquent.parse_fulton_pdfs(tmp, ocr=fake_ocr)
    assert set(d['parcel_id']) == {'14-0137-0005-051-5', '17-0062-LL-936-5'}
    tmp2 = Path(tempfile.mkdtemp())
    cv = canvas.Canvas(str(tmp2 / 'scanned.pdf')); cv.rect(50, 50, 100, 100); cv.showPage(); cv.save()
    assert delinquent.parse_fulton_pdfs(tmp2, ocr=lambda p, i: None).empty      # no OCR: help printed, nothing cached
    assert not (tmp2 / '_parsed_cache.csv').exists()
    two = [(0.05, 0.9, 'L1'), (0.6, 0.95, 'R1'), (0.05, 0.5, 'L2'), (0.6, 0.4, 'R2')]
    assert delinquent.order_ocr_lines(two).split('\n') == ['L1', 'L2', 'R1', 'R2']


def test_gov_buildings_coverage_and_rules():
    tmp = Path(tempfile.mkdtemp())
    (tmp / 'out').mkdir()
    pd.DataFrame({'PARCELID': ['15 203 03 122', '14 013700050515', '17 0062  LL9365'], 'lat': [33.75, 33.75, 33.95],
                  'lon': [-84.33, -84.40, -84.40], 'acres': [0.5, 0.5, 0.5]}).to_csv(tmp / 'out' / 'candidates_all.csv', index=False)
    cfg = {'download': {'user_agent': 't', 'building_sources': [
        {'name': 'DK', 'rule': 'dekalb', 'urls': ['https://dead.example/MapServer/14', 'https://dk.example/MapServer']},
        {'name': 'CITY', 'rule': 'extent', 'urls': ['https://city.example/FeatureServer']}]},
        'paths': {'outputs': str(tmp / 'out'), 'buildings': str(tmp / 'b.geojson')}}
    ring = [[-84.4001, 33.7499], [-84.3999, 33.7499], [-84.3999, 33.7501], [-84.4001, 33.7501], [-84.4001, 33.7499]]

    def fake(url, cfg_, **kw):
        if url.startswith('https://dead.example'):
            raise RuntimeError('HTTP 502')
        if url.endswith('Server?f=json'):
            return _Resp(200, {'layers': [{'id': 0}]})
        if url.endswith('/0?f=json'):
            return _Resp(200, {'geometryType': 'esriGeometryPolygon'})
        if kw.get('params', {}).get('returnExtentOnly'):
            return _Resp(200, {'extent': {'xmin': -84.44, 'ymin': 33.69, 'xmax': -84.31, 'ymax': 33.80}})
        if url.startswith('https://city.example'):
            return _Resp(200, {'features': [{'attributes': {}, 'geometry': {'rings': [ring]}}]})
        return _Resp(200, {'features': []})

    old_get, old_sleep = download._get, download.time.sleep
    download._get, download.time.sleep = fake, lambda s: None
    try:
        download.gov_buildings(cfg)
    finally:
        download._get, download.time.sleep = old_get, old_sleep
    cov = json.loads((tmp / 'buildings_coverage.json').read_text())
    # DeKalb-format parcel checked by DK; central parcel by CITY; the parcel outside the city extent is not covered
    assert cov == {'15 203 03 122': 'DK', '14 013700050515': 'CITY'}, cov
    from pipeline import overlays
    b = overlays.load_buildings(tmp / 'b.geojson')
    c = pd.DataFrame({'PARCELID': ['14 013700050515', '17 0062  LL9365'], 'acres': [0.05, 0.05],
                      'rings': [[square(-84.4003, 33.7497, 0.0006)], [square(-84.4003, 33.9497, 0.0006)]]})
    out = overlays.building_coverage(c, b, overlays.load_coverage(tmp / 'b.geojson'))
    assert out['bldg_cover'].iloc[0] > 0 and pd.isna(out['bldg_cover'].iloc[1])
    # a rerun keeps earlier results and makes no new lookups for parcels already covered
    n_before = [0]

    def count(url, cfg_, **kw):
        if 'geometry' in kw.get('params', {}):
            n_before[0] += 1
        return fake(url, cfg_, **kw)
    download._get, download.time.sleep = count, lambda s: None
    try:
        download.gov_buildings(cfg)
    finally:
        download._get, download.time.sleep = old_get, old_sleep
    assert n_before[0] == 0 and json.loads((tmp / 'buildings_coverage.json').read_text()) == cov


def test_dekalb_lead_cleared_by_county_footprints():
    from pipeline import delinquent
    tcfg = tomllib.load(open(ROOT / 'config.toml', 'rb'))['tiers']
    base = dict(w_eq=100.0, hard_flag=False, homes_400ft=10, vacancy_tax_record='Unknown (no building data for this parcel)', in_park=False)
    L = pd.DataFrame([{**base, 'bldg_cover': 0.0}, {**base, 'bldg_cover': np.nan}, {**base, 'bldg_cover': 0.3}])
    out = delinquent.assign_lead_tiers(L, tcfg)
    assert out['lead_tier'].tolist() == ['Lead: vacant land', 'Lead: check first', 'Drop'], out['lead_tier'].tolist()
    assert 'county footprint' in out['lead_reason'].iloc[0]


def test_expired_certificate_only_allowed_for_listed_host():
    import requests as rq
    calls = []

    def fake_get(url, **kw):
        calls.append((url, kw.get('verify')))
        if kw.get('verify', True):
            raise rq.exceptions.SSLError('certificate has expired')
        return _Resp(200, {'ok': 1})

    old_get, old_sleep = download.requests.get, download.time.sleep
    download.requests.get, download.time.sleep = fake_get, lambda s: None
    download._warned.clear()
    try:
        r = download._get('https://gis.dekalbcountyga.gov/arcgis/rest/services/X?f=json', {'download': {'user_agent': 't'}})
        assert r.json() == {'ok': 1} and calls[-1][1] is False
        try:
            download._get('https://other.example/x', {'download': {'user_agent': 't'}})
            raise AssertionError('other hosts must not skip certificate checks')
        except RuntimeError as e:
            assert 'certificate' in str(e)
    finally:
        download.requests.get, download.time.sleep = old_get, old_sleep
        download._warned.clear()


def test_preservation_paths():
    from pipeline import delinquent
    built = pd.DataFrame({'PARCELID': ['a', 'b', 'c', 'd'], 'LIVUNITS': [24, 3, 1, 0], 's_total': [35, 30, 28, 31],
                          'need_pctile': [0.7, 0.5, 0.9, 0.2]})
    leads = pd.DataFrame({'PARCELID': ['e', 'f', 'g'], 'lead_tier': ['Drop', 'Drop', 'Lead: vacant land'],
                          'lead_reason': ['Mapped building footprints cover 40% of the parcel'] * 2 + [''],
                          'bldg_max_ft2': [9000.0, 1800.0, 0.0], 'bldg_count': [1, 1, 0], 'LIVUNITS': [np.nan] * 3,
                          's_total': [37, 36, 30], 'need_pctile': [0.4, 0.3, 0.8]})
    P = delinquent.preservation(built, leads, {'large_building_ft2': 5000}).set_index('PARCELID')
    assert 'g' not in P.index                                     # vacant leads are not preservation candidates
    assert P.loc['a', 'suggested_path'].startswith('LIHTC acquisition-rehab')
    assert P.loc['b', 'suggested_path'].startswith('Preservation or Land Bank')
    assert P.loc['c', 'suggested_path'].startswith('Owner retention')
    assert P.loc['d', 'suggested_path'] == 'Check current use'
    assert P.loc['e', 'building_type'].startswith('Large building') and P.loc['f', 'suggested_path'].startswith('Likely a home')


def test_fulton_list_links_and_change_detection():
    html = ('<a href="/-/media/Departments/Sheriff/Tax-Sales/2026/FCSO-November-3-2026-Sale-List--2nd-Posting.pdf">Dec</a>'
            '<a href="https://fultoncountyga.gov/-/media/Departments/Sheriff/Tax-Sales/2025/FCSO-AUGUST-5-2025.pdf?la=en">Aug</a>'
            '<a href="/-/media/Departments/Sheriff/Forms/permit.pdf">x</a><a href="/news">n</a>')
    links = download.fulton_list_links(html)
    assert links == ['https://fultoncountyga.gov/-/media/Departments/Sheriff/Tax-Sales/2026/FCSO-November-3-2026-Sale-List--2nd-Posting.pdf',
                     'https://fultoncountyga.gov/-/media/Departments/Sheriff/Tax-Sales/2025/FCSO-AUGUST-5-2025.pdf'], links
    import os
    tmp = Path(tempfile.mkdtemp())
    (tmp / 'fulton').mkdir()
    (tmp / 'fulton' / 'OLD-LIST.pdf').write_bytes(b'old')
    cfg = {'download': {'user_agent': 't', 'dekalb_pdf_url': 'https://dekalbtaxga.gov/list.pdf'},
           'paths': {'state': str(tmp / 'state'), 'fulton_dir': str(tmp / 'fulton'), 'dekalb_dir': str(tmp / 'dekalb')}}
    pages = {'page': html, 'dekalb': b'D1'}

    class R:
        def __init__(self, text=None, content=None):
            self.text, self.content = text, content

    def fake(url, cfg_, **kw):
        if url.endswith('tax-sales'):
            return R(text=pages['page'])
        if 'dekalb' in url:
            return R(content=pages['dekalb'])
        return R(content=url.encode())
    old = download._get
    download._get = fake
    out = tmp / 'gh_out'
    os.environ['GITHUB_OUTPUT'] = str(out)
    try:
        assert download.check_lists(cfg) is True                 # first run: everything is new
        assert not (tmp / 'fulton' / 'OLD-LIST.pdf').exists()     # lists no longer posted are removed
        assert download.check_lists(cfg) is False                 # same lists: nothing to do
        pages['dekalb'] = b'D2'
        assert download.check_lists(cfg) is True                  # DeKalb list updated
    finally:
        download._get = old
        del os.environ['GITHUB_OUTPUT']
    assert out.read_text().splitlines() == ['changed=true', 'changed=false', 'changed=true']


def _site_outputs(d, extra_vacant=False):
    d.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({'PARCELID': ['P1', 'P2', 'P3'], 'SITEADDRES': ['0 MC DONOUGH BLVD SE', '12 OAK ST NW', '5 ELM ST'],
                  'NEIGHBORHO': ['Custer', 'Grove Park', 'X'], 'owner_type': ['Land Bank', 'City of Atlanta', 'City of Atlanta'],
                  'acres': [5.3, 1.0, 2.0], 's_total': [30, 32, 33], 'zone_class': ['MR-2-C', 'R-4', 'R-4'],
                  'zoning_status': ['Allows multifamily (verify)', 'Needs rezoning: single-family', 'Needs rezoning: single-family'],
                  'need_pctile': [0.6, 0.7, 0.2], 'tier': ['Pass (confirmed)', 'Keep', 'Drop'], 'rank_recommended': [1, 2, None],
                  'lat': [33.70, 33.78, 33.75], 'lon': [-84.36, -84.45, -84.4]}).to_csv(d / 'candidates_all.csv', index=False)
    ids = ['V1', 'V2'] + (['V3'] if extra_vacant else [])
    pd.DataFrame({'PARCELID': ids, 'SITEADDRES': ['1 SECRET ST'] * len(ids), 'NEIGHBORHO': ['Pittsburgh'] * len(ids),
                  'county': ['Fulton'] * len(ids), 'acres': [0.3] * len(ids), 's_total': [27] * len(ids),
                  'zone_class': ['R-4'] * len(ids), 'zoning_status': ['Needs rezoning: single-family'] * len(ids),
                  'need_pctile': [0.8] * len(ids), 'lead_tier': ['Lead: vacant land'] * len(ids),
                  'lat': [33.73] * len(ids), 'lon': [-84.40] * len(ids)}).to_csv(d / 'delinquent_leads.csv', index=False)
    pd.DataFrame({'PARCELID': ['H1', 'A1'], 'SITEADDRES': ['9 HOME ST', '7 APT ST'], 'NEIGHBORHO': ['Kirkwood', 'Peoplestown'],
                  'building_type': ['Single-family home', 'Apartment building (5+ units)'],
                  'suggested_path': ['Owner retention: tax relief and legal help (not acquisition)',
                                     'LIHTC acquisition-rehab: preserve existing rental'], 's_total': [30, 33],
                  'lat': [33.75, 33.72], 'lon': [-84.33, -84.39]}).to_csv(d / 'delinquent_built_preservation.csv', index=False)


def test_site_privacy_and_change_tracking():
    from pipeline import site
    tmp = Path(tempfile.mkdtemp())
    _site_outputs(tmp / 'out')
    cfg = {'paths': {'outputs': str(tmp / 'out')}, 'site': {'docs_dir': str(tmp / 'docs')}}
    d1 = site.build(cfg, today='2026-12-01')
    html = (tmp / 'docs' / 'index.html').read_text()
    assert d1['first_run'] and d1['stats']['ready'] == 1 and d1['stats']['homes_on_lists'] == 1
    assert '1 SECRET ST' not in html and '9 HOME ST' not in html and 'H1' not in html     # no delinquent addresses, no homes
    assert '0 McDonough Blvd SE' in html                                                  # public sites keep addresses
    assert 'P3' not in html                                                               # dropped parcels are not published
    _site_outputs(tmp / 'out', extra_vacant=True)
    d2 = site.build(cfg, today='2027-01-06')
    new = [i['id'] for i in d2['public'] + d2['vacant'] + d2['preserve'] if i['new']]
    assert new == ['V3'] and d2['previous_update'] == '2026-12-01'
    assert (tmp / 'docs' / 'downloads' / 'public_sites.csv').exists()
    site.qr('https://example.github.io/site', tmp / 'docs')
    assert (tmp / 'docs' / 'qr.svg').stat().st_size > 1000


def test_zoning_batches_and_resume():
    tmp = Path(tempfile.mkdtemp())
    (tmp / 'out').mkdir()
    n = 250
    lats = [33.70 + 0.0004 * i for i in range(n)]
    pd.DataFrame({'PARCELID': [f'P{i}' for i in range(n)], 'lat': lats, 'lon': [-84.40] * n}).to_csv(
        tmp / 'out' / 'candidates_all.csv', index=False)
    cfg = {'download': {'user_agent': 't'}, 'paths': {'outputs': str(tmp / 'out'), 'zoning': str(tmp / 'z.geojson')}}
    calls = []

    def fake(url, cfg_, **kw):
        if url.endswith('MapServer?f=json'):
            return _Resp(200, {'layers': [{'id': 0, 'name': 'Zoning'}]})
        if url.endswith('?f=json'):
            return _Resp(200, {'geometryType': 'esriGeometryPolygon'})
        pts = json.loads(kw['params']['geometry'])['points']
        calls.append(len(pts))
        feats = [{'attributes': {'OBJECTID': int(round((y - 33.70) / 0.0004)), 'ZONING_CLASSIFICATION': 'R-4'},
                  'geometry': {'rings': [[[x - 1e-4, y - 1e-4], [x + 1e-4, y - 1e-4], [x + 1e-4, y + 1e-4],
                                          [x - 1e-4, y + 1e-4], [x - 1e-4, y - 1e-4]]]}} for x, y in pts]
        return _Resp(200, {'features': feats})

    old_get, old_sleep = download._get, download.time.sleep
    download._get, download.time.sleep = fake, lambda s: None
    try:
        download.zoning(cfg)
        assert calls == [100, 100, 50], calls                   # 250 parcels in 3 requests, not 250
        calls.clear()
        download.zoning(cfg)
        assert calls == [], calls                                # rerun: everything already covered
    finally:
        download._get, download.time.sleep = old_get, old_sleep
    assert len(json.loads(Path(cfg['paths']['zoning']).read_text())['features']) == n


def test_buildings_by_area_with_failures_and_resume():
    tmp = Path(tempfile.mkdtemp())
    (tmp / 'out').mkdir()
    ids = ['15 203 03 101', '15 203 03 102', '15 203 03 103']
    pd.DataFrame({'PARCELID': ids, 'lat': [33.7501, 33.7503, 33.7700], 'lon': [-84.3301, -84.3303, -84.3100],
                  'acres': [0.3, 0.3, 0.3]}).to_csv(tmp / 'out' / 'candidates_all.csv', index=False)
    cfg = {'download': {'user_agent': 't', 'building_sources': [{'name': 'DK', 'rule': 'dekalb', 'urls': ['https://dk.example/FeatureServer']}]},
           'paths': {'outputs': str(tmp / 'out'), 'buildings': str(tmp / 'b.geojson')}}
    ring = [[-84.33, 33.75], [-84.3299, 33.75], [-84.3299, 33.7501], [-84.33, 33.75]]
    state = {'fail_far': True, 'queries': 0}

    def fake(url, cfg_, **kw):
        if url.endswith('FeatureServer?f=json'):
            return _Resp(200, {'layers': [{'id': 0}]})
        if url.endswith('/0?f=json'):
            return _Resp(200, {'geometryType': 'esriGeometryPolygon'})
        state['queries'] += 1
        x0 = float(kw['params']['geometry'].split(',')[0])
        if x0 > -84.32 and state['fail_far']:
            raise RuntimeError('server hiccup')
        return _Resp(200, {'features': [{'attributes': {}, 'geometry': {'rings': [ring]}}]})

    old_get, old_sleep = download._get, download.time.sleep
    download._get, download.time.sleep = fake, lambda s: None
    try:
        download.gov_buildings(cfg)
        cov = json.loads((tmp / 'buildings_coverage.json').read_text())
        assert state['queries'] == 2                                 # two areas, not three parcels
        assert set(cov) == set(ids[:2])                              # the failed area is not marked as checked
        state.update(fail_far=False, queries=0)
        download.gov_buildings(cfg)
        assert state['queries'] == 1                                 # rerun only fetches the missing area
        assert set(json.loads((tmp / 'buildings_coverage.json').read_text())) == set(ids)
    finally:
        download._get, download.time.sleep = old_get, old_sleep


def test_parsed_list_cache_uses_contents_not_dates():
    import os, time as _t
    from reportlab.pdfgen import canvas
    tmp = Path(tempfile.mkdtemp())
    cv = canvas.Canvas(str(tmp / 'list.pdf')); cv.drawString(40, 800, '15 151 04 017  DOE  2051 CANDLER RD  $1.00'); cv.save()
    first = dekalb.parse_pdfs(tmp)
    assert (tmp / '_parsed_cache.sha').exists()
    later = _t.time() + 100
    os.utime(tmp / 'list.pdf', (later, later))                    # re-downloaded file: newer date, same contents
    (tmp / '_parsed_cache.csv').write_text('source,page,parcel_id,amount_due,address_guess\nX,1,CACHED,1,\n')
    assert dekalb.parse_pdfs(tmp)['parcel_id'].tolist() == ['CACHED']    # cache reused
    cv = canvas.Canvas(str(tmp / 'list.pdf')); cv.drawString(40, 800, '15 151 04 018  DOE  9 MAIN ST  $2.00'); cv.save()
    assert dekalb.parse_pdfs(tmp)['parcel_id'].tolist() == ['15 151 04 018']    # new contents: parsed again
    assert first['parcel_id'].tolist() == ['15 151 04 017']

# ------------------------------------------------------------------ integration test
def test_integration_with_synthetic_layers():
    real = pd.read_csv(ROOT / 'outputs' / 'candidates_all.csv', dtype={'PARCELID': str})
    keep = real[real['tier'].isin(['Keep', 'Pass (confirmed)'])].head(3)
    if len(keep) < 3:
        print('  skipped: run the base pipeline first')
        return
    tmp = Path(tempfile.mkdtemp())
    lay = tmp / 'layers'
    lay.mkdir()
    a, b, z = keep.iloc[0], keep.iloc[1], keep.iloc[2]
    # A gets a big building, B sits in a park, Z in industrial zoning; everything else residential zoning.
    Path(lay / 'buildings.geojson').write_text(json.dumps(geojson([([square(a.lon - 0.0003, a.lat - 0.0003, 0.0006)], {})])))
    Path(lay / 'parks.geojson').write_text(json.dumps(geojson([([square(b.lon - 0.0005, b.lat - 0.0005, 0.001)], {'name': 'Fake Park'})])))
    Path(lay / 'zoning.geojson').write_text(json.dumps(geojson([
        ([square(z.lon - 0.0005, z.lat - 0.0005, 0.001)], {'ZONECLASS': 'I-1'}),
        ([square(-84.6, 33.6, 0.4)], {'ZONECLASS': 'R-4'})])))
    write_polygon_shp(str(lay / 'tracts'), [[square(-84.6, 33.6, 0.4)]], 'GEOID', ['13121000100'])
    pd.DataFrame({'GEOID': ['13121000100'], 'renter_share': [0.5], 'burden30_share': [0.4],
                  'burden50_share': [0.2], 'need_pctile': [0.8]}).to_csv(lay / 'acs.csv', index=False)
    (tmp / 'redfin').mkdir()
    (tmp / 'dekalb').mkdir()
    test_redfin_matching_and_dekalb(tmp / 'scratch')
    shutil.copy(tmp / 'scratch' / 'export.csv', tmp / 'redfin' / 'export.csv')
    shutil.copy(tmp / 'scratch' / 'list.pdf', tmp / 'dekalb' / 'list.pdf')
    cfg = (ROOT / 'config.toml').read_text()
    repl = {'"data/raw/layers/atlanta_zoning.geojson"': f'"{lay / "zoning.geojson"}"',
            '"data/raw/layers/parks.geojson"': f'"{lay / "parks.geojson"}"',
            '"data/raw/layers/buildings.geojson"': f'"{lay / "buildings.geojson"}"',
            '"data/raw/layers/tracts.shp"': f'"{lay / "tracts.shp"}"',
            '"data/raw/layers/acs_tract_need.csv"': f'"{lay / "acs.csv"}"',
            '"data/raw/redfin"': f'"{tmp / "redfin"}"', '"data/raw/dekalb"': f'"{tmp / "dekalb"}"',
            'outputs       = "outputs"': f'outputs       = "{tmp / "out"}"'}
    for k, v in repl.items():
        assert k in cfg, k
        cfg = cfg.replace(k, v)
    (tmp / 'config.toml').write_text(cfg)
    r = subprocess.run([sys.executable, 'run_pipeline.py', '--config', str(tmp / 'config.toml')], cwd=ROOT,
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    out = pd.read_csv(tmp / 'out' / 'candidates_all.csv', dtype={'PARCELID': str}).set_index('PARCELID')
    assert out.loc[a.PARCELID, 'tier'] == 'Drop' and 'building' in out.loc[a.PARCELID, 'tier_reason']
    assert out.loc[b.PARCELID, 'tier'] == 'Drop' and 'Fake Park' in out.loc[b.PARCELID, 'tier_reason']
    assert out.loc[z.PARCELID, 'zone_cat'] == 'industrial'
    assert (out['need_pctile'] == 0.8).all()
    from openpyxl import load_workbook
    wb = load_workbook(tmp / 'out' / 'lihtc_public_land_screen.xlsx')
    assert {'Redfin listings', 'DeKalb delinquent', 'DeKalb x Redfin'} <= set(wb.sheetnames), wb.sheetnames
    print('  integration outputs in', tmp / 'out')


if __name__ == '__main__':
    failed = 0
    for name, fn in list(globals().items()):
        if name.startswith('test_') and callable(fn):
            try:
                fn()
                print('PASS', name)
            except Exception as e:
                failed += 1
                print('FAIL', name, '->', repr(e)[:2000])
    sys.exit(1 if failed else 0)
