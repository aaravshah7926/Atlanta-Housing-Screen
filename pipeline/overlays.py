"""Evidence from open map layers: building footprints, parks, zoning, and tract housing need.

Each function is skipped by the runner when its input file is missing, so the pipeline
still works with only the parcel file and the SiteLine grid.
"""
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from .geo import (PolygonIndex, ll_to_ft, load_geojson, points_in_rings, read_dbf,
                  read_shp_polygons, ring_area_ft2, ring_centroid)


def load_coverage(buildings_path):
    """Parcel IDs covered by an official footprint layer, or None if footprints cover the whole area."""
    f = Path(buildings_path).with_name('buildings_coverage.json')
    if not f.exists():
        return None
    import json
    return set(json.loads(f.read_text()))


def load_buildings(path):
    """Building centroids (lon, lat) and footprint areas (sq ft) from a GeoJSON of footprints."""
    feats = load_geojson(path)
    lon, lat, area = np.empty(len(feats)), np.empty(len(feats)), np.empty(len(feats))
    for i, f in enumerate(feats):
        outer = f['rings'][0]
        lon[i], lat[i] = ring_centroid(outer)
        area[i] = ring_area_ft2(outer)
    return lon, lat, area


def building_coverage(c, buildings, covered=None):
    """Share of each parcel covered by mapped buildings (building centroid inside parcel).

    covered: optional set of parcel IDs that a footprint layer actually covers; other parcels get NaN.
    """
    blon, blat, barea = buildings
    bx, by = ll_to_ft(blat, blon)
    tree = cKDTree(np.c_[bx, by])
    cover, count, biggest = [], [], []
    for rings, acres in zip(c['rings'], c['acres']):
        if not rings:
            cover.append(np.nan); count.append(np.nan); biggest.append(np.nan); continue
        pts = np.vstack(rings)
        fx, fy = ll_to_ft(pts[:, 1], pts[:, 0])
        rad = np.hypot(fx.max() - fx.min(), fy.max() - fy.min()) / 2 + 1
        cand = np.array(tree.query_ball_point([(fx.min() + fx.max()) / 2, (fy.min() + fy.max()) / 2], rad), int)
        if len(cand) == 0:
            cover.append(0.0); count.append(0); biggest.append(0.0); continue
        inside = points_in_rings(blon[cand], blat[cand], rings)
        cover.append(float(barea[cand][inside].sum() / (acres * 43560)))
        biggest.append(float(barea[cand][inside].max()) if inside.any() else 0.0)
        count.append(int(inside.sum()))
    c['bldg_cover'] = np.clip(cover, 0, None)
    c['bldg_count'] = count
    c['bldg_max_ft2'] = biggest
    if covered is not None:
        out = ~c['PARCELID'].isin(covered)
        c.loc[out, 'bldg_cover'] = np.nan
        c.loc[out, 'bldg_count'] = np.nan
        c.loc[out, 'bldg_max_ft2'] = np.nan
    return c


def buildings_near_points(lat, lon, buildings, radius_ft=60):
    """Number of mapped buildings within radius_ft of each point (used when no parcel polygon is known)."""
    blon, blat, _ = buildings
    tree = cKDTree(np.c_[ll_to_ft(blat, blon)])
    qx, qy = ll_to_ft(np.asarray(lat, float), np.asarray(lon, float))
    ok = np.isfinite(qx) & np.isfinite(qy)
    out = np.full(len(qx), np.nan)
    if ok.any():
        out[ok] = [len(n) for n in tree.query_ball_point(np.c_[qx[ok], qy[ok]], radius_ft)]
    return out


def park_overlap(c, parks_path):
    feats = load_geojson(parks_path)
    idx = PolygonIndex(feats).containing(c['lon'].to_numpy(), c['lat'].to_numpy())
    c['in_park'] = idx >= 0
    c['park_name'] = [(feats[k]['props'].get('name') or feats[k]['props'].get('NAME') or '') if k >= 0 else ''
                      for k in idx]
    return c


ZONE_CODE = re.compile(r'^(R-|RG|MR|MRC|RLC|C-|I-|SPI|PD|LW|NC|O-I|HC|LD|BL|MU|NT|FCR)', re.I)
SINGLE_FAMILY_CODE = re.compile(r'^(R-\d|R\d|FCR)', re.I)
# Category names used in the City of Atlanta's ZONINGCODE field -> what they mean for apartments.
GROUPS = {
    'INDUSTRIAL': 'industrial',
    'SINGLE FAMILY RESIDENTIAL': 'single_family', 'FULTON COUNTY RESIDENTIAL': 'single_family',
    'RESIDENTIAL - SINGLE FAMILY': 'single_family', 'RESIDENTIAL - DUPLEX': 'single_family',
    'MULTI-FAMILY RESIDENTIAL': 'multifamily', 'SPECIAL PUBLIC INTEREST': 'multifamily',
    'PLANNED DEVELOPMENT': 'multifamily', 'COMMERCIAL': 'multifamily', 'NEIGHBORHOOD COMMERCIAL DISTRICT': 'multifamily',
    'LIVE WORK': 'multifamily', 'QOL MULTI-FAMILY': 'multifamily', 'QOL MIXED USE': 'multifamily',
    'RESIDENTIAL - LIMITED COMMERCIAL': 'multifamily',
}
STATUS = {'multifamily': 'Allows multifamily (verify)', 'single_family': 'Needs rezoning: single-family',
          'industrial': 'Needs rezoning: industrial', 'other': 'Other district: check ordinance', None: 'Unknown'}


def _zone_field(feats, preferred):
    """The attribute holding district codes such as 'R-4' or 'MRC-2-C'."""
    sample = [f['props'] for f in feats[:300]]
    keys = set().union(*(p.keys() for p in sample)) if sample else set()
    for k in [preferred, 'ZONING_CLASSIFICATION', 'ZONECLASS', 'ZONING', 'ZONE_CLASS', 'ZONINGCLASS', 'ZONING_CLASS']:
        for real in keys:
            if real.upper() == k.upper():
                return real
    score = {k: sum(bool(ZONE_CODE.match(str(p.get(k) or ''))) for p in sample) for k in keys}
    return max(score, key=score.get) if score else preferred


def _group_field(feats):
    """A field of category names (Atlanta's ZONINGCODE), if the layer has one."""
    sample = [f['props'] for f in feats[:300]]
    keys = set().union(*(p.keys() for p in sample)) if sample else set()
    score = {k: sum(str(p.get(k) or '').upper() in GROUPS for p in sample) for k in keys}
    best = max(score, key=score.get) if score else None
    return best if best and score[best] >= 0.5 * len(sample) else None


def zone_category(code, group, zcfg):
    g = GROUPS.get(str(group or '').upper().strip())
    if g:
        return g
    code = str(code or '').upper().strip()
    if not code:
        return None
    if any(code.startswith(p.upper()) for p in zcfg['industrial_prefixes']):
        return 'industrial'
    if SINGLE_FAMILY_CODE.match(code):
        return 'single_family'
    if any(code.startswith(p.upper()) for p in zcfg['residential_prefixes']):
        return 'multifamily'
    return 'other'


def zoning_join(c, zoning_path, zcfg):
    feats = load_geojson(zoning_path)
    if feats:
        x0 = np.median([f['rings'][0][0][0] for f in feats[:200]])
        y0 = np.median([f['rings'][0][0][1] for f in feats[:200]])
        if not (-84.7 < x0 < -84.1 and 33.5 < y0 < 34.1):
            print(f'  WARNING: zoning layer is not in Atlanta (around {y0:.2f}, {x0:.2f}); zoning skipped')
            c['zone_class'], c['zone_cat'], c['zoning_status'] = '', None, STATUS[None]
            return c
    idx = PolygonIndex(feats).containing(c['lon'].to_numpy(), c['lat'].to_numpy())
    field, gfield = _zone_field(feats, zcfg['field']), _group_field(feats)
    codes = [str(feats[k]['props'].get(field, '') or '').strip() if k >= 0 else '' for k in idx]
    groups = [str(feats[k]['props'].get(gfield, '') or '') if (k >= 0 and gfield) else '' for k in idx]
    c['zone_class'] = codes
    c['zone_group'] = groups
    cats = [zone_category(z, g, zcfg) for z, g in zip(codes, groups)]
    c['zone_cat'] = cats
    c['zoning_status'] = [STATUS[z] for z in cats]
    print(f'  zoning field "{field}"' + (f' (categories from "{gfield}")' if gfield else '')
          + f': matched {sum(1 for z in codes if z)} of {len(codes)} parcels')
    return c


def tract_need(c, tracts_shp, acs_csv):
    """Attach tract GEOID and the renter cost-burden need percentile computed by download.acs_need()."""
    attrs = read_dbf(Path(tracts_shp).with_suffix('.dbf'))
    rings = read_shp_polygons(tracts_shp)          # TIGER files are already lon/lat
    feats = [{'rings': r, 'props': {'GEOID': g}} for r, g in zip(rings, attrs['GEOID']) if r]
    idx = PolygonIndex(feats).containing(c['lon'].to_numpy(), c['lat'].to_numpy())
    c['tract'] = [feats[k]['props']['GEOID'] if k >= 0 else None for k in idx]
    need = pd.read_csv(acs_csv, dtype={'GEOID': str})
    keep = ['GEOID', 'renter_share', 'burden30_share', 'burden50_share', 'need_pctile']
    c = c.merge(need[keep], left_on='tract', right_on='GEOID', how='left').drop(columns=['GEOID'])
    return c
