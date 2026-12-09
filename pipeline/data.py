"""Load parcels, classify owners, and attach SiteLine grid scores."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .geo import read_dbf, read_shp_polygons, ring_centroid, sp_to_ll


def load_parcels(shp_path, cache_dir):
    """Parcels with attributes, acreage, compactness, centroid lat/lon and lon/lat rings.

    Cached as a pickle because parsing 171k polygons takes a minute.
    """
    shp_path = Path(shp_path)
    cache = Path(cache_dir) / 'parcels.pkl'
    if cache.exists() and cache.stat().st_mtime > shp_path.stat().st_mtime:
        return pd.read_pickle(cache)
    df = read_dbf(shp_path.with_suffix('.dbf'))
    rings = read_shp_polygons(shp_path)
    if len(rings) != len(df):
        raise ValueError(f'{len(rings)} shapes but {len(df)} attribute rows')

    # Centroid of the first ring in State Plane feet, then to lat/lon.
    cx, cy = np.full(len(rings), np.nan), np.full(len(rings), np.nan)
    for i, rs in enumerate(rings):
        if rs:
            cx[i], cy[i] = ring_centroid(rs[0])
    df['lat'], df['lon'] = sp_to_ll(cx, cy)

    # Area and perimeter: use the layer's fields when present, otherwise compute from geometry.
    if 'SHAPE_Area' in df and 'SHAPE_Leng' in df:
        area, perim = df['SHAPE_Area'].to_numpy(float), df['SHAPE_Leng'].to_numpy(float)
    else:
        area = np.array([sum(abs(np.sum(r[:-1, 0] * r[1:, 1] - r[1:, 0] * r[:-1, 1]) / 2) for r in rs) for rs in rings])
        perim = np.array([sum(np.hypot(*np.diff(r, axis=0).T).sum() for r in rs) for rs in rings])
    df['acres'] = area / 43560
    df['compact'] = 4 * np.pi * area / np.where(perim > 0, perim**2, np.nan)

    # Convert every vertex to lon/lat once, keeping the ring structure.
    flat = [r for rs in rings for r in rs]
    if flat:
        allpts = np.vstack(flat)
        lat, lon = sp_to_ll(allpts[:, 0], allpts[:, 1])
        ll = np.c_[lon, lat]
        cuts = np.cumsum([len(r) for r in flat])[:-1]
        flat_ll = np.split(ll, cuts)
    else:
        flat_ll = []
    out, k = [], 0
    for rs in rings:
        out.append(flat_ll[k:k + len(rs)])
        k += len(rs)
    df['rings'] = out

    Path(cache_dir).mkdir(parents=True, exist_ok=True)
    df.to_pickle(cache)
    return df


def classify_owners(df, owners_csv):
    """Add owner_type and owner_role ('candidate' or 'exclude') from the pattern table (first match wins)."""
    table = pd.read_csv(owners_csv)
    names = df['OWNERNME1'].fillna('').str.upper()
    df['owner_type'], df['owner_role'] = '', ''
    for _, row in table.iterrows():
        hit = names.str.contains(row['pattern'], regex=True) & (df['owner_type'] == '')
        df.loc[hit, 'owner_type'] = row['owner_type']
        df.loc[hit, 'owner_role'] = row['role']
    return df


class GridScorer:
    """Look up SiteLine scores from the 0.05-mile grid in explore.json."""

    def __init__(self, path):
        with open(path) as fh:
            d = json.load(fh)
        self.south, self.west, self.north, self.east = d['bbox']
        self.nx, self.ny = d['nx'], d['ny']
        mid = (self.south + self.north) / 2
        self.dlat = d['cell_mi'] / 69
        self.dlon = d['cell_mi'] / (69 * np.cos(np.radians(mid)))
        self.sections = {k: np.array([np.nan if v is None else v for v in arr], float) for k, arr in d['score'].items()}
        total = self.sections['total'].reshape(self.ny, self.nx)
        pad = np.pad(total, 1, constant_values=np.nan)
        stack = np.stack([pad[1 + dr:1 + dr + self.ny, 1 + dc:1 + dc + self.nx] for dr in (-1, 0, 1) for dc in (-1, 0, 1)])
        with np.errstate(all='ignore'):
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                self.nmin = np.nanmin(stack, axis=0).ravel()
                self.nmax = np.nanmax(stack, axis=0).ravel()

    def cell(self, lat, lon):
        lat, lon = np.asarray(lat, float), np.asarray(lon, float)
        with np.errstate(invalid='ignore'):
            r = np.floor((lat - self.south) / self.dlat)
            c = np.floor((lon - self.west) / self.dlon)
        ok = np.isfinite(r) & np.isfinite(c) & (r >= 0) & (r < self.ny) & (c >= 0) & (c < self.nx)
        return np.where(ok, r * self.nx + c, -1).astype(int)

    def score(self, lat, lon):
        """DataFrame of section scores, total, and 3x3 neighborhood min/max for each point."""
        idx = self.cell(lat, lon)
        safe = np.where(idx >= 0, idx, 0)
        out = {'cell': idx}
        for k, arr in self.sections.items():
            out['s_' + k] = np.where(idx >= 0, arr[safe], np.nan)
        out['nmin'] = np.where(idx >= 0, self.nmin[safe], np.nan)
        out['nmax'] = np.where(idx >= 0, self.nmax[safe], np.nan)
        return pd.DataFrame(out)
