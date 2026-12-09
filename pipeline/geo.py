"""Spatial core with no GIS dependencies (numpy/scipy only).

Reads shapefiles (.shp/.dbf), converts Georgia West State Plane feet to lat/lon,
loads GeoJSON, and does point-in-polygon lookups. Keeping this dependency-free
means the pipeline runs anywhere Python + numpy + pandas + scipy run.
"""
import json
import struct

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

FT_LAT = 364000.0                                # feet per degree latitude (approx.)
FT_LON = 364000.0 * np.cos(np.radians(33.77))    # feet per degree longitude at Atlanta


def read_dbf(path):
    """Read a dBASE (.dbf) attribute table into a DataFrame."""
    with open(path, 'rb') as f:
        h = f.read(32)
        n = struct.unpack('<I', h[4:8])[0]
        hl, rl = struct.unpack('<HH', h[8:12])
        fields = []
        while True:
            d = f.read(32)
            if not d or d[0] == 0x0D:
                break
            fields.append((d[:11].split(b'\0')[0].decode('latin-1'), chr(d[11]), d[16]))
        f.seek(hl)
        raw = f.read(n * rl)
    mat = np.frombuffer(raw, dtype=np.uint8)[: n * rl].reshape(n, rl)
    cols, pos = {}, 1
    for name, typ, length in fields:
        block = np.ascontiguousarray(mat[:, pos:pos + length]).view(f'S{length}').ravel()
        s = pd.Series([b.decode('utf-8', 'replace') for b in block]).str.strip()
        if typ in 'NF':
            s = pd.to_numeric(s, errors='coerce')
        cols[name] = s
        pos += length
    return pd.DataFrame(cols)


def read_shp_polygons(path):
    """Return a list (one per record) of rings; each ring is an (N, 2) float array."""
    buf = open(path, 'rb').read()
    pos, out = 100, []
    while pos < len(buf):
        _, cl = struct.unpack('>ii', buf[pos:pos + 8])
        pos += 8
        c = buf[pos:pos + cl * 2]
        pos += cl * 2
        st = struct.unpack('<i', c[:4])[0]
        if st == 0:
            out.append([])
            continue
        nparts, npts = struct.unpack('<ii', c[36:44])
        parts = np.frombuffer(c, dtype='<i4', count=nparts, offset=44)
        pts = np.frombuffer(c, dtype='<f8', count=npts * 2, offset=44 + 4 * nparts).reshape(-1, 2)
        bounds = list(parts) + [npts]
        out.append([pts[bounds[k]:bounds[k + 1]].copy() for k in range(nparts)])
    return out


def ring_centroid(r):
    """Area-weighted centroid of a ring (falls back to vertex mean for degenerate rings)."""
    x, y = r[:, 0], r[:, 1]
    x0, y0 = x - x[0], y - y[0]
    cr = x0[:-1] * y0[1:] - x0[1:] * y0[:-1]
    a = cr.sum() / 2
    if abs(a) < 1e-9:
        return x.mean(), y.mean()
    return ((x0[:-1] + x0[1:]) * cr).sum() / (6 * a) + x[0], ((y0[:-1] + y0[1:]) * cr).sum() / (6 * a) + y[0]


def sp_to_ll(E, N):
    """NAD83(2011) Georgia West State Plane (US survey feet) -> (lat, lon) in degrees."""
    E, N = np.asarray(E, float), np.asarray(N, float)
    a = 6378137.0
    f = 1 / 298.257222101
    e2 = 2 * f - f * f
    ep2 = e2 / (1 - e2)
    k0 = 0.9999
    lon0, lat0 = np.radians(-84.1666666666667), np.radians(30.0)
    ft = 0.304800609601219
    x, y = (E - 2296583.333) * ft, N * ft

    def M(p):
        return a * ((1 - e2 / 4 - 3 * e2**2 / 64 - 5 * e2**3 / 256) * p
                    - (3 * e2 / 8 + 3 * e2**2 / 32 + 45 * e2**3 / 1024) * np.sin(2 * p)
                    + (15 * e2**2 / 256 + 45 * e2**3 / 1024) * np.sin(4 * p)
                    - (35 * e2**3 / 3072) * np.sin(6 * p))

    mu = (M(lat0) + y / k0) / (a * (1 - e2 / 4 - 3 * e2**2 / 64 - 5 * e2**3 / 256))
    e1 = (1 - np.sqrt(1 - e2)) / (1 + np.sqrt(1 - e2))
    p1 = (mu + (3 * e1 / 2 - 27 * e1**3 / 32) * np.sin(2 * mu) + (21 * e1**2 / 16 - 55 * e1**4 / 32) * np.sin(4 * mu)
          + (151 * e1**3 / 96) * np.sin(6 * mu) + (1097 * e1**4 / 512) * np.sin(8 * mu))
    C1, T1 = ep2 * np.cos(p1)**2, np.tan(p1)**2
    N1 = a / np.sqrt(1 - e2 * np.sin(p1)**2)
    R1 = a * (1 - e2) / (1 - e2 * np.sin(p1)**2)**1.5
    D = x / (N1 * k0)
    lat = p1 - (N1 * np.tan(p1) / R1) * (D**2 / 2 - (5 + 3 * T1 + 10 * C1 - 4 * C1**2 - 9 * ep2) * D**4 / 24
                                        + (61 + 90 * T1 + 298 * C1 + 45 * T1**2 - 252 * ep2 - 3 * C1**2) * D**6 / 720)
    lon = lon0 + (D - (1 + 2 * T1 + C1) * D**3 / 6
                  + (5 - 2 * C1 + 28 * T1 - 3 * C1**2 + 8 * ep2 + 24 * T1**2) * D**5 / 120) / np.cos(p1)
    return np.degrees(lat), np.degrees(lon)


def ll_to_ft(lat, lon):
    """Local planar feet around Atlanta (fine for distances and areas inside the city)."""
    return (np.asarray(lon) + 84.4) * FT_LON, (np.asarray(lat) - 33.77) * FT_LAT


def ring_area_ft2(ring_lonlat):
    x, y = ll_to_ft(ring_lonlat[:, 1], ring_lonlat[:, 0])
    return abs(np.sum(x[:-1] * y[1:] - x[1:] * y[:-1]) / 2)


def points_in_rings(px, py, rings, chunk=4000):
    """Even-odd point-in-polygon test (handles holes and multipart polygons)."""
    px, py = np.asarray(px, float), np.asarray(py, float)
    inside = np.zeros(len(px), bool)
    for r in rings:
        if len(r) < 3:
            continue
        if not np.array_equal(r[0], r[-1]):
            r = np.vstack([r, r[:1]])
        x1, y1, x2, y2 = r[:-1, 0], r[:-1, 1], r[1:, 0], r[1:, 1]
        dy = np.where(y2 - y1 == 0, 1e-300, y2 - y1)
        for s in range(0, len(px), chunk):
            qx, qy = px[s:s + chunk, None], py[s:s + chunk, None]
            cond = (y1 > qy) != (y2 > qy)
            xint = (x2 - x1) * (qy - y1) / dy + x1
            inside[s:s + chunk] ^= ((cond & (qx < xint)).sum(axis=1) % 2 == 1)
    return inside


def load_geojson(path):
    """Return [{'rings': [(N,2) lon/lat arrays], 'props': dict}] for Polygon/MultiPolygon features."""
    with open(path) as fh:
        gj = json.load(fh)
    feats = gj['features'] if gj.get('type') == 'FeatureCollection' else [gj]
    out = []
    for ft in feats:
        g = ft.get('geometry') or {}
        t, co = g.get('type'), g.get('coordinates')
        if t == 'Polygon':
            rings = [np.asarray(r, float)[:, :2] for r in co]
        elif t == 'MultiPolygon':
            rings = [np.asarray(r, float)[:, :2] for poly in co for r in poly]
        else:
            continue
        rings = [r for r in rings if len(r) >= 3]
        if rings:
            out.append({'rings': rings, 'props': ft.get('properties') or {}})
    return out


class PolygonIndex:
    """Find which polygon (if any) contains each point. Polygons and points are lon/lat."""

    def __init__(self, features):
        self.features = features
        self.bbox = np.array([[min(r[:, 0].min() for r in f['rings']), min(r[:, 1].min() for r in f['rings']),
                               max(r[:, 0].max() for r in f['rings']), max(r[:, 1].max() for r in f['rings'])]
                              for f in features]) if features else np.zeros((0, 4))

    def containing(self, lon, lat):
        lon, lat = np.asarray(lon, float), np.asarray(lat, float)
        res = np.full(len(lon), -1)
        if len(lon) == 0 or len(self.features) == 0:
            return res
        tree = cKDTree(np.c_[lon, lat])
        for k, f in enumerate(self.features):
            x0, y0, x1, y1 = self.bbox[k]
            cand = np.array(tree.query_ball_point([(x0 + x1) / 2, (y0 + y1) / 2],
                                                  r=np.hypot(x1 - x0, y1 - y0) / 2 + 1e-9), int)
            if len(cand) == 0:
                continue
            cand = cand[(res[cand] == -1) & (lon[cand] >= x0) & (lon[cand] <= x1)
                        & (lat[cand] >= y0) & (lat[cand] <= y1)]
            if len(cand):
                hit = points_in_rings(lon[cand], lat[cand], f['rings'])
                res[cand[hit]] = k
        return res
