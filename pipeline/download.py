"""Download every open data source the pipeline uses. Run on a machine with internet access.

    python -m pipeline.download            # everything
    python -m pipeline.download acs osm    # only some sources

Sources: SiteLine grid (GitHub Pages), OpenStreetMap buildings and parks (Overpass API),
Census ACS 5-year (Census API), TIGER/Line tracts (census.gov), City of Atlanta zoning and
parks (GeoJSON links you paste into config.toml), DeKalb delinquent-tax PDF.
"""
import hashlib
import io
import json
import os
import re
import sys
import time
import tomllib
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import requests


# City of Atlanta's official zoning service (Department of City Planning GIS). Coordinates are checked
# against Atlanta's bounding box after download so a layer from another city is caught.
ATLANTA_ZONING_SERVICE = 'https://gis.atlantaga.gov/dpcd/rest/services/LandUsePlanning/LotsWithZoning/MapServer'
ATLANTA_BBOX = (33.60, -84.60, 33.95, -84.25)     # south, west, north, east
# Public ArcGIS services with parks/greenspace polygons (used instead of busy OpenStreetMap servers)
DEFAULT_PARK_SERVICES = [
    'https://services3.arcgis.com/FWC2S7IFSuSHD4PZ/ArcGIS/rest/services/Greenspace_CityofAtlanta/FeatureServer',
    'https://services.arcgis.com/cJ9YHowT8TU7DUyn/ArcGIS/rest/services/ParksGardenConsvAreas/FeatureServer',
]


# Public, read-only map servers whose HTTPS certificate has expired on the owner's side. For these hosts
# only, the download continues without certificate checking (with a printed warning). Nothing is sent.
EXPIRED_CERT_OK = {'gis.dekalbcountyga.gov'}
_warned = set()


def _get(url, cfg, **kw):
    from urllib.parse import urlparse
    headers = {'User-Agent': cfg['download']['user_agent']}
    host = urlparse(url).hostname or ''
    verify = host not in _warned
    for attempt in range(4):
        try:
            r = requests.get(url, headers=headers, timeout=300, verify=verify, **kw)
            if r.status_code == 200:
                return r
            print(f'  HTTP {r.status_code} from {url}; retrying')
        except requests.exceptions.SSLError as e:
            if host in EXPIRED_CERT_OK and verify:
                import urllib3
                urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
                print(f'  note: {host} has an expired security certificate; reading its public map data anyway')
                _warned.add(host)
                verify = False
                continue
            raise RuntimeError(f'security certificate problem at {host}: {e}')
        except requests.RequestException as e:
            print(f'  {e}; retrying')
        time.sleep(10 * (attempt + 1))
    raise RuntimeError(f'Could not download {url}')


def siteline_grid(cfg):
    out = Path(cfg['paths']['siteline_grid'])
    out.write_bytes(_get(cfg['download']['siteline_grid_url'], cfg).content)
    print('SiteLine grid ->', out)


# ---------------------------------------------------------------- OpenStreetMap (Overpass)
def _stitch(segments):
    """Join open way segments that share endpoints into closed rings (for multipolygon relations)."""
    segs = [list(s) for s in segments if len(s) >= 2]
    rings = []
    while segs:
        ring = segs.pop(0)
        changed = True
        while ring[0] != ring[-1] and changed:
            changed = False
            for i, s in enumerate(segs):
                if s[0] == ring[-1]:
                    ring += s[1:]
                elif s[-1] == ring[-1]:
                    ring += s[::-1][1:]
                elif s[-1] == ring[0]:
                    ring = s[:-1] + ring
                elif s[0] == ring[0]:
                    ring = s[::-1][:-1] + ring
                else:
                    continue
                segs.pop(i); changed = True
                break
        if len(ring) >= 4 and ring[0] == ring[-1]:
            rings.append(ring)
    return rings


def overpass_to_features(data):
    """Convert Overpass `out geom` JSON (ways and multipolygon relations) into GeoJSON features."""
    feats = []
    for el in data.get('elements', []):
        tags = el.get('tags', {})
        if el['type'] == 'way' and 'geometry' in el:
            coords = [[p['lon'], p['lat']] for p in el['geometry']]
            if len(coords) >= 4 and coords[0] == coords[-1]:
                feats.append({'type': 'Feature', 'id': f'w{el["id"]}', 'properties': {'name': tags.get('name', ''), **tags},
                              'geometry': {'type': 'Polygon', 'coordinates': [coords]}})
        elif el['type'] == 'relation':
            outers = [[(p['lon'], p['lat']) for p in m['geometry']] for m in el.get('members', [])
                      if m.get('role', 'outer') in ('outer', '') and 'geometry' in m]
            rings = [[list(p) for p in r] for r in _stitch(outers)]
            if rings:
                feats.append({'type': 'Feature', 'id': f'r{el["id"]}', 'properties': {'name': tags.get('name', ''), **tags},
                              'geometry': {'type': 'MultiPolygon', 'coordinates': [[r] for r in rings]}})
    return feats


MIRRORS = ['https://overpass-api.de/api/interpreter',
           'https://overpass.kumi.systems/api/interpreter',
           'https://overpass.private.coffee/api/interpreter']


def _overpass_query(cfg, q):
    """POST one Overpass query, rotating mirrors with growing waits when servers are busy (502/504/429)."""
    mirrors = cfg['download'].get('overpass_mirrors') or [cfg['download'].get('overpass_url', MIRRORS[0])] + MIRRORS
    mirrors = list(dict.fromkeys(mirrors))
    last = None
    for attempt in range(8):
        url = mirrors[attempt % len(mirrors)]
        try:
            r = requests.post(url, data={'data': q}, headers={'User-Agent': cfg['download']['user_agent']}, timeout=400)
            if r.status_code == 200:
                try:
                    return r.json()
                except ValueError:
                    last = f'non-data answer from {url}: {r.text[:80]!r}'
            else:
                last = f'HTTP {r.status_code} from {url}'
        except requests.RequestException as e:
            last = f'{type(e).__name__} from {url}'
        wait = min(20 * (attempt + 1), 120)
        print(f'    {last}; trying again in {wait} s', flush=True)
        time.sleep(wait)
    raise RuntimeError(f'Overpass kept failing ({last}). Run `python3 -m pipeline.download osm` later; finished tiles are kept.')


def _overpass(cfg, body_fn, out_path, name):
    s, w, n, e = cfg['download']['bbox']
    k = cfg['download']['tiles']
    lats, lons = np.linspace(s, n, k + 1), np.linspace(w, e, k + 1)
    cache = Path(cfg['paths']['interim']) / 'osm_tiles'
    cache.mkdir(parents=True, exist_ok=True)
    feats = {}
    for i in range(k):
        for j in range(k):
            tile = cache / f'{name}_{k}x{k}_{i}_{j}.json'
            if tile.exists():
                data = json.loads(tile.read_text())
                note = 'saved earlier'
            else:
                bb = f'{lats[i]},{lons[j]},{lats[i + 1]},{lons[j + 1]}'
                data = _overpass_query(cfg, f'[out:json][timeout:240];({body_fn(bb)});out geom;')
                tile.write_text(json.dumps(data))
                note = 'downloaded'
                time.sleep(3)    # be polite to the shared server
            for f in overpass_to_features(data):
                feats[f['id']] = f
            print(f'  {name} tile {i * k + j + 1}/{k * k} ({note}): {len(feats)} features so far', flush=True)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps({'type': 'FeatureCollection', 'features': list(feats.values())}))
    print(f'{len(feats)} {name} features ->', out_path)


def _target_boxes(cfg):
    """Small boxes around candidate parcels and matched listings from the last pipeline run."""
    out = Path(cfg['paths'].get('outputs', 'outputs'))
    pts = []
    cand = out / 'candidates_all.csv'
    if cand.exists():
        c = pd.read_csv(cand, usecols=['lat', 'lon', 'acres'])
        pts += list(zip(c['lat'], c['lon'], c['acres']))
    lst = out / 'redfin_listings_matched.csv'
    if lst.exists():
        d = pd.read_csv(lst, usecols=['lat', 'lon']).dropna()
        pts += [(a, b, 0.3) for a, b in zip(d['lat'], d['lon'])]
    boxes = []
    for lat, lon, acres in pts:
        if pd.isna(lat) or pd.isna(lon):
            continue
        r_ft = np.sqrt(max(acres, 0.05) * 43560 / np.pi) * 1.6 + 120
        dlat, dlon = r_ft / 364000, r_ft / (364000 * np.cos(np.radians(lat)))
        boxes.append((round(lat - dlat, 6), round(lon - dlon, 6), round(lat + dlat, 6), round(lon + dlon, 6)))
    return boxes


def osm_buildings(cfg):
    """Building footprints. With a previous run's candidates, only small areas around them are requested."""
    boxes = _target_boxes(cfg)
    if not boxes:
        _overpass(cfg, lambda bb: f'way["building"]({bb});relation["building"]["type"="multipolygon"]({bb});',
                  cfg['paths']['buildings'], 'buildings')
        return
    cache = Path(cfg['paths']['interim']) / 'osm_tiles'
    cache.mkdir(parents=True, exist_ok=True)
    feats, size = {}, 40
    batches = [boxes[i:i + size] for i in range(0, len(boxes), size)]
    for k, batch in enumerate(batches, 1):
        tag = hashlib.md5(json.dumps(batch).encode()).hexdigest()[:10]
        f = cache / f'buildings_near_{tag}.json'
        if f.exists():
            data, note = json.loads(f.read_text()), 'saved earlier'
        else:
            body = ''.join(f'way["building"]({s},{w},{n},{e});' for s, w, n, e in batch)
            data = _overpass_query(cfg, f'[out:json][timeout:120];({body});out geom;')
            f.write_text(json.dumps(data))
            note = 'downloaded'
            time.sleep(2)
        for ft in overpass_to_features(data):
            feats[ft['id']] = ft
        print(f'  buildings batch {k}/{len(batches)} ({note}): {len(feats)} buildings so far', flush=True)
    Path(cfg['paths']['buildings']).write_text(json.dumps({'type': 'FeatureCollection', 'features': list(feats.values())}))
    print(f'{len(feats)} buildings near candidate parcels ->', cfg['paths']['buildings'])


def _arcgis_polygons(service, cfg):
    """All polygon features of an ArcGIS FeatureServer as GeoJSON features (WGS84), page by page."""
    info = _get(f'{service}?f=json', cfg).json()
    feats = []
    for layer in info.get('layers', []):
        lurl = f'{service}/{layer["id"]}'
        meta = _get(f'{lurl}?f=json', cfg).json()
        if meta.get('geometryType') != 'esriGeometryPolygon':
            continue
        offset, step = 0, 1000
        while True:
            params = {'where': '1=1', 'outFields': '*', 'outSR': '4326', 'f': 'geojson',
                      'resultOffset': offset, 'resultRecordCount': step}
            page = _get(f'{lurl}/query', cfg, params=params).json()
            got = page.get('features', [])
            for f in got:
                p = f.get('properties') or {}
                p.setdefault('name', next((p[k] for k in ('NAME', 'Name', 'PARK_NAME', 'PARKNAME', 'ParkName', 'name')
                                           if p.get(k)), ''))
                f['properties'] = p
            feats += got
            if len(got) < step:
                break
            offset += step
        print(f'  {layer.get("name", layer["id"])}: {len(feats)} polygons so far', flush=True)
    return feats


def parks_public(cfg):
    """Parks and greenspace from public ArcGIS services, merged with OSM parks if those exist."""
    services = cfg['download'].get('park_services') or DEFAULT_PARK_SERVICES
    feats = []
    for svc in services:
        try:
            got = _arcgis_polygons(svc, cfg)
            feats += got
            print(f'  {svc.split("/services/")[-1].split("/")[0]}: {len(got)} areas')
        except Exception as e:
            print(f'  {svc} failed: {e}')
    if not feats:
        raise RuntimeError('no parks layer could be downloaded')
    out = Path(cfg['paths']['parks'])
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        try:
            old = json.loads(out.read_text())
            feats += [f for f in old.get('features', []) if str(f.get('id', '')).startswith(('w', 'r'))]
        except ValueError:
            pass
    out.write_text(json.dumps({'type': 'FeatureCollection', 'features': feats}))
    print(f'{len(feats)} parks/greenspace areas ->', out)


def osm_parks(cfg):
    sel = ('["leisure"~"^(park|garden|nature_reserve|playground|recreation_ground|pitch|golf_course|dog_park)$"]',
           '["landuse"~"^(cemetery|recreation_ground)$"]', '["amenity"="grave_yard"]')
    _overpass(cfg, lambda bb: ''.join(f'way{s}({bb});relation{s}({bb});' for s in sel), cfg['paths']['parks'], 'parks')
    url = cfg['download'].get('parks_geojson_url')
    if url:   # merge the City's own parks layer
        city = _get(url, cfg).json()
        osm = json.loads(Path(cfg['paths']['parks']).read_text())
        osm['features'] += city.get('features', [])
        Path(cfg['paths']['parks']).write_text(json.dumps(osm))
        print('  merged City parks layer:', len(city.get('features', [])), 'features')


# ---------------------------------------------------------------- Census
def _census_json(url, cfg):
    r = requests.get(url, headers={'User-Agent': cfg['download']['user_agent']}, timeout=120)
    try:
        return r.json()
    except ValueError:
        raise RuntimeError(f'Census API answered HTTP {r.status_code} with: {r.text[:200]!r}')


def acs_need(cfg):
    """Renter share and rent burden by tract from ACS 5-year tables B25003 and B25070."""
    d = cfg['download']
    v = ['B25003_001E', 'B25003_003E', 'B25070_001E', 'B25070_007E', 'B25070_008E', 'B25070_009E',
         'B25070_010E', 'B25070_011E']
    api_key = os.environ.get('CENSUS_API_KEY') or d.get('census_api_key') or ''
    if not api_key:
        raise RuntimeError('the Census API needs a free key. Get one at https://api.census.gov/data/key_signup.html, '
                           'then run:  CENSUS_API_KEY=your_key python3 -m pipeline.download acs')
    key = f'&key={api_key}'
    last = None
    for year in (d['acs_year'], d['acs_year'] - 1, d['acs_year'] - 2):
        try:
            rows = []
            for county in d['county_fips']:
                url = (f'https://api.census.gov/data/{year}/acs/acs5?get=NAME,{",".join(v)}'
                       f'&for=tract:*&in=state:{d["state_fips"]}%20county:{county}{key}')
                js = _census_json(url, cfg)
                rows += [dict(zip(js[0], r)) for r in js[1:]]
                time.sleep(1)
            t = acs_frame(rows)
            Path(cfg['paths']['acs_csv']).parent.mkdir(parents=True, exist_ok=True)
            t.to_csv(cfg['paths']['acs_csv'], index=False)
            print(f'{len(t)} tracts (ACS {year} 5-year) ->', cfg['paths']['acs_csv'])
            return
        except Exception as e:
            last = e
            print(f'  ACS {year} did not work: {e}')
            if 'Missing Key' in str(e) or 'Invalid Key' in str(e):
                break
    raise RuntimeError(f'Census download failed: {last}')


def acs_frame(rows):
    t = pd.DataFrame(rows)
    num = [c for c in t.columns if c.startswith('B25')]
    t[num] = t[num].apply(pd.to_numeric, errors='coerce')
    t[num] = t[num].where(t[num] >= 0)            # Census uses large negatives for missing values
    t['GEOID'] = t['state'] + t['county'] + t['tract']
    t['renter_share'] = t['B25003_003E'] / t['B25003_001E']
    computed = t['B25070_001E'] - t['B25070_011E']
    t['burden30_share'] = t[['B25070_007E', 'B25070_008E', 'B25070_009E', 'B25070_010E']].sum(axis=1) / computed
    t['burden50_share'] = t['B25070_010E'] / computed
    parts = t[['renter_share', 'burden30_share', 'burden50_share']].rank(pct=True)
    t['need_pctile'] = parts.mean(axis=1)
    return t[['GEOID', 'NAME', 'renter_share', 'burden30_share', 'burden50_share', 'need_pctile']]


def tiger_tracts(cfg):
    d = cfg['download']
    url = f'https://www2.census.gov/geo/tiger/TIGER{d["tiger_year"]}/TRACT/tl_{d["tiger_year"]}_{d["state_fips"]}_tract.zip'
    z = zipfile.ZipFile(io.BytesIO(_get(url, cfg).content))
    stem = Path(cfg['paths']['tracts_shp']).with_suffix('')
    for name in z.namelist():
        ext = Path(name).suffix
        if ext in ('.shp', '.dbf', '.shx', '.prj', '.cpg'):
            Path(str(stem) + ext).write_bytes(z.read(name))
    print('TIGER tracts ->', cfg['paths']['tracts_shp'])


# ---------------------------------------------------------------- City / County files
def _esri_to_geojson(feat):
    g = feat.get('geometry') or {}
    rings = g.get('rings')
    if not rings:
        return None
    return {'type': 'Feature', 'properties': feat.get('attributes') or {},
            'geometry': {'type': 'Polygon', 'coordinates': rings}}


def _zoning_layer(cfg, service):
    """Pick the polygon layer of the service whose name mentions zoning (else the first polygon layer)."""
    info = _get(f'{service}?f=json', cfg).json()
    polys = []
    for layer in info.get('layers', []):
        meta = _get(f'{service}/{layer["id"]}?f=json', cfg).json()
        if meta.get('geometryType') == 'esriGeometryPolygon':
            polys.append((layer['id'], str(layer.get('name', ''))))
    if not polys:
        raise RuntimeError(f'no polygon layer found in {service}')
    zoned = [p for p in polys if 'zon' in p[1].lower()]
    lid, name = (zoned or polys)[0]
    print(f'  using layer {lid}: {name}')
    return f'{service}/{lid}'


def check_in_atlanta(features, what):
    """Raise if a downloaded layer is not in Atlanta (guards against a mislabeled source)."""
    s, w, n, e = ATLANTA_BBOX
    pts = [pt for f in features[:200] for ring in f['geometry']['coordinates'][:1] for pt in ring[:1]]
    inside = [w <= x <= e and s <= y <= n for x, y in pts]
    if not pts or sum(inside) < 0.8 * len(pts):
        raise RuntimeError(f'{what}: the downloaded shapes are not in Atlanta (first point {pts[:1]}); not saved')


def _lookup_points(cfg):
    """(key, lat, lon) for every parcel or listing that needs zoning / building checks."""
    out = Path(cfg['paths'].get('outputs', 'outputs'))
    rows = []
    for f in ('candidates_all.csv', 'delinquent_leads.csv', 'redfin_listings_matched.csv'):
        if (out / f).exists():
            d = pd.read_csv(out / f, low_memory=False, dtype={'PARCELID': str})
            if 'lat' not in d or 'lon' not in d:
                continue
            d = d.dropna(subset=['lat', 'lon'])
            keys = d['PARCELID'] if 'PARCELID' in d else pd.Series([None] * len(d), index=d.index)
            rows += [(k if isinstance(k, str) and k else f'{a:.6f},{b:.6f}', a, b) for k, a, b in zip(keys, d['lat'], d['lon'])]
    seen, uniq = set(), []
    for r in rows:
        if r[0] not in seen:
            seen.add(r[0]); uniq.append(r)
    return uniq


def _write_fc(path, feats):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(str(path) + '.tmp')
    tmp.write_text(json.dumps({'type': 'FeatureCollection', 'features': list(feats)}))
    tmp.replace(path)                                   # never leave a half-written file behind


def zoning(cfg, batch=100):
    """Zoning for candidate parcels, delinquent leads and listings from the City of Atlanta's zoning service.

    Points are sent 100 at a time. Shapes already downloaded are kept, and points that already fall inside
    one are skipped, so an interrupted run resumes where it stopped. Progress is saved every 20 batches.
    """
    from .geo import PolygonIndex, load_geojson
    service = cfg['download'].get('atlanta_zoning_service') or ATLANTA_ZONING_SERVICE
    pts = _lookup_points(cfg)
    if not pts:
        raise RuntimeError('run `python3 run_pipeline.py` once first, so the candidate parcels are known')
    out = Path(cfg['paths']['zoning'])
    feats = {}
    if out.exists():
        try:
            old = json.loads(out.read_text()).get('features', [])
            if old:
                check_in_atlanta(old, 'zoning')
                for f in old:
                    a = f.get('properties') or {}
                    feats[a.get('OBJECTID') or a.get('objectid') or json.dumps(f['geometry']['coordinates'][0][:3])] = f
        except (ValueError, RuntimeError, KeyError):
            feats = {}
    todo = pts
    if feats:
        tmpf = out.with_name('_zoning_existing.geojson')
        _write_fc(tmpf, feats.values())
        idx = PolygonIndex(load_geojson(tmpf)).containing([p[2] for p in pts], [p[1] for p in pts])
        tmpf.unlink()
        todo = [p for p, k in zip(pts, idx) if k < 0]
        print(f'  keeping {len(feats)} zoning shapes; {len(pts) - len(todo)} of {len(pts)} parcels already covered')
    if not todo:
        print('  nothing new to look up')
        return
    layer = _zoning_layer(cfg, service)
    batches = [todo[i:i + batch] for i in range(0, len(todo), batch)]
    failed = 0
    for n, b in enumerate(batches, 1):
        geom = json.dumps({'points': [[round(p[2], 7), round(p[1], 7)] for p in b], 'spatialReference': {'wkid': 4326}})
        params = {'geometry': geom, 'geometryType': 'esriGeometryMultipoint', 'inSR': '4326',
                  'spatialRel': 'esriSpatialRelIntersects', 'outFields': '*', 'returnGeometry': 'true',
                  'outSR': '4326', 'f': 'json'}
        try:
            js = _get(f'{layer}/query', cfg, params=params).json()
            if 'error' in js:
                raise RuntimeError(js['error'])
            for ft in js.get('features', []):
                gj = _esri_to_geojson(ft)
                if gj:
                    a = gj['properties']
                    feats[a.get('OBJECTID') or a.get('objectid') or json.dumps(gj['geometry']['coordinates'][0][:3])] = gj
        except Exception as e:       # one bad batch should not stop the run; it is retried next time
            failed += 1
            print(f'    batch {n} skipped ({str(e)[:100]})')
        if n % 20 == 0 or n == len(batches):
            print(f'  {min(n * batch, len(todo))}/{len(todo)} parcels looked up, {len(feats)} zoning shapes', flush=True)
            fl = list(feats.values())
            if fl:
                check_in_atlanta(fl, 'zoning')
                _write_fc(out, fl)
        time.sleep(0.2)
    print(f'{len(feats)} zoning shapes -> {out}' + (f' ({failed} batches to retry next run)' if failed else ''))


def parcels(cfg):
    """Optional: download zipped tax parcels (needed for GitHub Actions; files are too big for a repo)."""
    url = cfg['download'].get('parcels_zip_url')
    if not url:
        print('parcels: keep the shapefile in data/raw, or paste a zip link into config.toml parcels_zip_url')
        return
    z = zipfile.ZipFile(io.BytesIO(_get(url, cfg).content))
    stem = Path(cfg['paths']['parcels_shp']).with_suffix('')
    for name in z.namelist():
        ext = Path(name).suffix.lower()
        if ext in ('.shp', '.dbf', '.shx', '.prj', '.cpg'):
            Path(str(stem) + ext).write_bytes(z.read(name))
    print('parcels ->', cfg['paths']['parcels_shp'])


def dekalb_pdf(cfg):
    out = Path(cfg['paths']['dekalb_dir']) / 'delinquent-property-tax-list.pdf'
    out.write_bytes(_get(cfg['download']['dekalb_pdf_url'], cfg).content)
    print('DeKalb list ->', out)


GOV_BUILDING_SOURCES = [
    # Each source lists copies of the same official layer, tried in order.
    # DeKalb: the County GIS Department's open-data layer on ArcGIS Online (same dataset and extent as the
    # County's own server, which has an expired certificate and returns errors). The County server is kept
    # only as a last fallback.
    {'name': 'DeKalb County building footprints', 'rule': 'dekalb',
     'urls': ['https://services2.arcgis.com/IxVN2oUE9EYLSnPE/ArcGIS/rest/services/Building_Footprints/FeatureServer',
              'https://gis.dekalbcountyga.gov/arcgis/rest/services/BuildingFootprint/MapServer']},
    {'name': 'City of Atlanta building footprints (central Atlanta)', 'rule': 'extent',
     'urls': ['https://services3.arcgis.com/FWC2S7IFSuSHD4PZ/ArcGIS/rest/services/Building_Footprints/FeatureServer']},
]
DEKALB_PID = re.compile(r'^\d{2} \d{3} \d{2} \d{3}$')


def _polygon_layer(cfg, service):
    if re.search(r'/(MapServer|FeatureServer)/\d+/?$', service):      # already a layer URL
        meta = _get(f'{service.rstrip("/")}?f=json', cfg).json()
        if meta.get('geometryType') != 'esriGeometryPolygon':
            raise RuntimeError(f'{service} is not a polygon layer')
        return service.rstrip('/')
    info = _get(f'{service}?f=json', cfg).json()
    for layer in info.get('layers', []):
        meta = _get(f'{service}/{layer["id"]}?f=json', cfg).json()
        if meta.get('geometryType') == 'esriGeometryPolygon':
            return f'{service}/{layer["id"]}'
    raise RuntimeError(f'no polygon layer in {service}')


def _targets(cfg):
    out = Path(cfg['paths'].get('outputs', 'outputs'))
    frames = []
    for f in ('candidates_all.csv', 'delinquent_leads.csv'):
        if (out / f).exists():
            frames.append(pd.read_csv(out / f, usecols=['PARCELID', 'lat', 'lon', 'acres'], dtype={'PARCELID': str}))
    if not frames:
        raise RuntimeError('run `python3 run_pipeline.py` once first, so the parcels to check are known')
    return pd.concat(frames).dropna(subset=['lat', 'lon']).drop_duplicates('PARCELID')


def _query_all(cfg, layer, params, page=1000):
    """All features for one query, following the server's paging."""
    out, offset, paged = [], 0, True
    while True:
        p = dict(params)
        if paged:
            p.update({'resultOffset': offset, 'resultRecordCount': page})
        js = _get(f'{layer}/query', cfg, params=p).json()
        if 'error' in js:
            if paged and offset == 0:          # server without paging: ask once without it
                paged = False
                continue
            raise RuntimeError(js['error'])
        got = js.get('features', [])
        out += got
        if not paged or not got or not (js.get('exceededTransferLimit') or len(got) >= page):
            return out
        offset += len(got)


def gov_buildings(cfg, cell_deg=0.006):
    """Building footprints from official County/City layers around candidate parcels and leads.

    Parcels are grouped into small areas (about 0.4 mile across) and each area is fetched once, with paging.
    Footprints and the list of parcels each layer covers (buildings_coverage.json) are saved every 20 areas,
    so an interrupted run resumes where it stopped. Parcels outside every layer stay 'unknown'.
    """
    t = _targets(cfg)
    out = Path(cfg['paths']['buildings'])
    cov_file = out.with_name('buildings_coverage.json')
    feats, covered = {}, {}
    if cov_file.exists() and out.exists():
        covered = json.loads(cov_file.read_text())
        for f in json.loads(out.read_text()).get('features', []):
            feats[json.dumps(f['geometry']['coordinates'][0][:3])] = f
        print(f'  keeping {len(covered)} parcels already checked')
    t = t[~t['PARCELID'].isin(covered)].copy()

    def save():
        gj = list(feats.values())
        if gj:
            check_in_atlanta(gj, 'buildings')
        _write_fc(out, gj)
        cov_file.write_text(json.dumps(covered))

    for src in cfg['download'].get('building_sources') or GOV_BUILDING_SOURCES:
        try:
            layer, last = None, None
            for u in src.get('urls') or [src['service']]:
                try:
                    layer = _polygon_layer(cfg, u)
                    break
                except Exception as e:
                    last = e
                    print(f'  {u} not available ({str(e)[:80]}); trying the next copy')
            if layer is None:
                raise RuntimeError(last)
            if src['rule'] == 'dekalb':
                sel = t[t['PARCELID'].fillna('').str.match(DEKALB_PID) & ~t['PARCELID'].isin(covered)]
            else:
                ext = _get(f'{layer}/query', cfg, params={'where': '1=1', 'returnExtentOnly': 'true', 'outSR': '4326',
                                                          'f': 'json'}).json().get('extent', {})
                sel = t[t['lon'].between(ext['xmin'], ext['xmax']) & t['lat'].between(ext['ymin'], ext['ymax'])
                        & ~t['PARCELID'].isin(covered)]
            if sel.empty:
                print(f'  {src["name"]}: nothing new to check')
                continue
            rad = np.sqrt(np.clip(sel['acres'].to_numpy(), 0.05, None) * 43560 / np.pi) * 1.6 + 60
            dlat = rad / 364000
            dlon = rad / (364000 * np.cos(np.radians(sel['lat'].to_numpy())))
            sel = sel.assign(x0=sel['lon'] - dlon, x1=sel['lon'] + dlon, y0=sel['lat'] - dlat, y1=sel['lat'] + dlat,
                             cell=list(zip(np.floor(sel['lat'] / cell_deg).astype(int), np.floor(sel['lon'] / cell_deg).astype(int))))
            cells = list(sel.groupby('cell'))
            print(f'  {src["name"]}: checking {len(sel)} parcels in {len(cells)} areas', flush=True)
            failed = 0
            for n, (_, g) in enumerate(cells, 1):
                env = f'{g.x0.min()},{g.y0.min()},{g.x1.max()},{g.y1.max()}'
                try:
                    got = _query_all(cfg, layer, {'geometry': env, 'geometryType': 'esriGeometryEnvelope', 'inSR': '4326',
                                                  'spatialRel': 'esriSpatialRelIntersects', 'outFields': 'OBJECTID',
                                                  'returnGeometry': 'true', 'outSR': '4326', 'f': 'json'})
                    for ft in got:
                        gj = _esri_to_geojson(ft)
                        if gj:
                            feats[json.dumps(gj['geometry']['coordinates'][0][:3])] = gj
                    for pid in g['PARCELID']:
                        covered.setdefault(pid, src['name'])
                except Exception as e:          # this area is retried next run
                    failed += 1
                    print(f'    area {n} skipped ({str(e)[:100]})')
                if n % 20 == 0 or n == len(cells):
                    print(f'    {n}/{len(cells)} areas, {len(feats)} buildings so far', flush=True)
                    save()
                time.sleep(0.15)
            if failed:
                print(f'  {failed} areas to retry next run')
        except Exception as e:
            print(f'  {src["name"]} failed: {e}')
    if not covered:
        raise RuntimeError('no building layer could be read')
    save()
    print(f'{len(feats)} buildings around {len(covered)} parcels -> {out}')


FULTON_TAX_SALES_PAGE = 'https://fultoncountyga.gov/inside-fulton-county/fulton-county-departments/sheriff/tax-sales'


def fulton_list_links(html, page_url=FULTON_TAX_SALES_PAGE):
    """PDF links to Sheriff tax-sale lists on the Fulton County Tax Sales page."""
    from urllib.parse import urljoin
    links = []
    for h in re.findall(r'href="([^"]+?\.pdf)(?:[?#][^"]*)?"', html, flags=re.I):
        if 'tax-sale' in h.lower() or 'levy' in h.lower() or 'sale-list' in h.lower():
            u = urljoin(page_url, h)
            if u not in links:
                links.append(u)
    return links


def check_lists(cfg):
    """Download the current Fulton tax-sale lists and DeKalb delinquent list; report whether anything changed.

    Keeps only the lists currently posted (older Fulton lists are removed so results reflect current sales).
    Writes data/state/lists.json and, inside GitHub Actions, sets the step output changed=true/false.
    """
    import hashlib
    from urllib.parse import urlparse
    state_f = Path(cfg['paths'].get('state', 'data/state')) / 'lists.json'
    old = json.loads(state_f.read_text()) if state_f.exists() else {}
    new = {}
    fdir = Path(cfg['paths'].get('fulton_dir', 'data/raw/fulton'))
    fdir.mkdir(parents=True, exist_ok=True)
    page = cfg['download'].get('fulton_tax_sales_page', FULTON_TAX_SALES_PAGE)
    links = fulton_list_links(_get(page, cfg).text, page)
    if not links:
        raise RuntimeError('no tax-sale PDF links found on the Fulton Tax Sales page (page layout may have changed)')
    keep = set()
    for u in links:
        name = Path(urlparse(u).path).name
        body = _get(u, cfg).content
        (fdir / name).write_bytes(body)
        keep.add(name)
        new[f'fulton/{name}'] = hashlib.sha256(body).hexdigest()
    for p in fdir.glob('*.pdf'):
        if p.name not in keep:
            p.unlink()
    ddir = Path(cfg['paths']['dekalb_dir'])
    ddir.mkdir(parents=True, exist_ok=True)
    body = _get(cfg['download']['dekalb_pdf_url'], cfg).content
    (ddir / 'delinquent-property-tax-list.pdf').write_bytes(body)
    new['dekalb/delinquent-property-tax-list.pdf'] = hashlib.sha256(body).hexdigest()
    changed = new != old
    state_f.parent.mkdir(parents=True, exist_ok=True)
    state_f.write_text(json.dumps(new, indent=1, sort_keys=True))
    added = sorted(set(new) - set(old)); removed = sorted(set(old) - set(new))
    updated = sorted(k for k in set(new) & set(old) if new[k] != old[k])
    print(f'  {len(links)} Fulton lists, 1 DeKalb list. Changed: {changed}'
          + (f'. New: {added}' if added else '') + (f'. Updated: {updated}' if updated else '')
          + (f'. No longer posted: {removed}' if removed else ''))
    if os.environ.get('GITHUB_OUTPUT'):
        with open(os.environ['GITHUB_OUTPUT'], 'a') as fh:
            fh.write(f'changed={"true" if changed else "false"}\n')
    return changed


SOURCES = {'lists': check_lists, 'parcels': parcels, 'siteline': siteline_grid, 'parks': parks_public, 'buildings': gov_buildings, 'osm': osm_buildings,
           'osmparks': osm_parks, 'acs': acs_need, 'tracts': tiger_tracts, 'zoning': zoning, 'dekalb': dekalb_pdf}
DEFAULT_ORDER = ['parcels', 'siteline', 'parks', 'zoning', 'tracts', 'acs', 'osm', 'dekalb']


def run(cfg, which=None):
    for name in which or DEFAULT_ORDER:
        print(f'== {name}')
        try:
            SOURCES[name](cfg)
        except Exception as e:     # keep going so one failed source doesn't block the rest
            print(f'  {name} failed: {e}')


if __name__ == '__main__':
    with open('config.toml', 'rb') as fh:
        run(tomllib.load(fh), sys.argv[1:] or None)
