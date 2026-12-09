"""Redfin listings: load CSVs, match each listing to a parcel, and add vacancy and score evidence.

Any CSV dropped in data/raw/redfin/ is read. Three kinds of file work:
  * Redfin's "Download All" export (where the local MLS allows it; Atlanta does not),
  * the template in templates/redfin_listings_template.csv, filled in by hand,
  * rows copied from Redfin's Table view and pasted into a spreadsheet, with or without a header.
Listings with latitude/longitude are matched to the parcel polygon containing them; listings with
only an address are matched to the parcel with the same street address.
If a file has no property-type column and its name contains "land" (e.g. redfin_land_p1.csv),
every row in it is treated as a land listing, since it came from a Land-filtered search.
"""
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from .geo import ll_to_ft, points_in_rings

ALIASES = {
    'address': ['ADDRESS', 'STREET ADDRESS', 'STREETLINE'],
    'city': ['CITY'],
    'zip': ['ZIP OR POSTAL CODE', 'ZIP', 'ZIPCODE', 'POSTAL CODE'],
    'price': ['PRICE', 'LIST PRICE'],
    'property_type': ['PROPERTY TYPE', 'PROPERTYTYPE', 'HOME TYPE'],
    'status': ['STATUS', 'SALE TYPE', 'LISTING STATUS'],
    'sold_date': ['SOLD DATE'],
    'lot_sqft': ['LOT SIZE', 'LOT SQFT', 'LOTSIZE'],
    'beds': ['BEDS'],
    'sqft': ['SQUARE FEET', 'SQFT'],
    'year_built': ['YEAR BUILT'],
    'days_on_market': ['DAYS ON MARKET'],
    'lat': ['LATITUDE', 'LAT'],
    'lon': ['LONGITUDE', 'LON', 'LNG'],
    'url': ['URL', 'LINK', 'LISTING URL'],
    'location': ['LOCATION', 'NEIGHBORHOOD'],
}


def _norm_cols(df):
    up = {c: c.strip().upper() for c in df.columns}
    out = pd.DataFrame(index=df.index)
    for key, names in ALIASES.items():
        hit = next((c for c, u in up.items() if u in names or (key == 'url' and u.startswith('URL'))), None)
        out[key] = df[hit] if hit else np.nan
    return out


def _headerless(raw):
    """Guess columns in rows pasted from Redfin's Table view (address, location, price, ..., days)."""
    t = raw.astype(str).replace({'nan': ''})
    frac = lambda col, pat: t[col].str.match(pat).mean()
    addr = max(t.columns, key=lambda c: frac(c, r'^\s*\d+\s+(?!days?\s*$)[A-Za-z]'))
    price = max(t.columns, key=lambda c: frac(c, r'^\s*\$'))
    days = max(t.columns, key=lambda c: frac(c, r'^\s*\d+\s*days?\s*$'))
    out = pd.DataFrame({key: np.nan for key in ALIASES}, index=t.index)
    out['address'] = t[addr]
    out['price'] = t[price]
    nxt = list(t.columns).index(addr) + 1
    if nxt < len(t.columns) and t.columns[nxt] != price:
        out['location'] = t[t.columns[nxt]]
    if frac(days, r'^\s*\d+\s*days?\s*$') > 0.5:
        out['days_on_market'] = t[days].str.extract(r'(\d+)')[0]
    return out


def load_listings(folder):
    files = sorted(Path(folder).glob('*.csv'))
    frames = []
    for f in files:
        raw = pd.read_csv(f, low_memory=False, header=None, dtype=str, skip_blank_lines=True).dropna(how='all')
        if raw.empty:
            continue
        first = ' '.join(raw.iloc[0].fillna('').astype(str)).upper()
        if 'ADDRESS' in first:
            raw.columns = [str(c) for c in raw.iloc[0].fillna('')]
            t = _norm_cols(raw.iloc[1:].reset_index(drop=True))
            loc = next((c for c in raw.columns if c.strip().upper() in ('LOCATION', 'NEIGHBORHOOD')), None)
            t['location'] = raw.iloc[1:][loc].to_numpy() if loc else np.nan
        else:
            t = _headerless(raw)
        if t['property_type'].isna().all() and 'land' in f.name.lower():
            t['property_type'] = 'Land (from a Land-filtered search)'
        t['source_file'] = f.name
        frames.append(t)
    if not frames:
        return pd.DataFrame()
    d = pd.concat(frames, ignore_index=True)
    for k in ('price', 'lot_sqft', 'beds', 'sqft', 'year_built', 'lat', 'lon', 'days_on_market'):
        d[k] = pd.to_numeric(d[k].astype(str).str.replace(r'[$,]', '', regex=True), errors='coerce')
    d['address'] = d['address'].astype(str).str.strip().replace({'nan': np.nan, '': np.nan})
    d = d[d['address'].notna() | (d['lat'].notna() & d['lon'].notna())]
    key = pd.Series([u if isinstance(u, str) and u.strip() else f'{str(a).upper()}|{z}'
                     for u, a, z in zip(d['url'], d['address'], d['zip'])], index=d.index)
    return d.loc[~key.duplicated().to_numpy()].reset_index(drop=True)


# ---------------------------------------------------------------- address matching
SUFFIX_MAP = {'STREET': 'ST', 'AVENUE': 'AVE', 'AV': 'AVE', 'DRIVE': 'DR', 'ROAD': 'RD', 'CIRCLE': 'CIR',
              'COURT': 'CT', 'PLACE': 'PL', 'TRAIL': 'TRL', 'LANE': 'LN', 'BOULEVARD': 'BLVD', 'PARKWAY': 'PKWY',
              'TERRACE': 'TER', 'HIGHWAY': 'HWY', 'POINT': 'PT', 'SQUARE': 'SQ', 'CROSSING': 'XING',
              'NORTHWEST': 'NW', 'NORTHEAST': 'NE', 'SOUTHWEST': 'SW', 'SOUTHEAST': 'SE',
              'NORTH': 'N', 'SOUTH': 'S', 'EAST': 'E', 'WEST': 'W', 'MOUNT': 'MT', 'SAINT': 'ST'}
DIRS = {'NW', 'NE', 'SW', 'SE', 'N', 'S', 'E', 'W'}
SUFFIXES = {'ST', 'AVE', 'DR', 'RD', 'CIR', 'CT', 'PL', 'TRL', 'LN', 'BLVD', 'PKWY', 'TER', 'HWY', 'WAY',
            'PT', 'SQ', 'XING', 'RUN', 'PATH', 'ALY', 'LOOP', 'CV', 'BND', 'WALK', 'ROW'}


def norm_address(a):
    s = str(a).upper().split(',')[0]
    s = re.sub(r'\.\.\.|\u2026', ' ', s)
    s = re.sub(r'\b(UNIT|APT|STE|LOT)\b.*$|#.*$', ' ', s)
    toks = [SUFFIX_MAP.get(t, t) for t in re.sub(r'[^A-Z0-9 ]', ' ', s).split()]
    return ' '.join(toks)


def street_key(a):
    """House number + street name without suffix or direction: '1510 W Wesley Rd NW' -> '1510 WESLEY'."""
    toks = norm_address(a).split()
    if not toks or not toks[0].isdigit():
        return ''
    core = [t for t in toks[1:] if t not in DIRS and t not in SUFFIXES]
    return ' '.join([toks[0]] + core)


def match_by_address(addresses, parcels):
    """Return (parcel_row or -1, method) for each address."""
    full, short = {}, {}
    for i, a in enumerate(parcels['SITEADDRES'].fillna('').to_numpy()):
        if a:
            full.setdefault(norm_address(a), []).append(i)
            short.setdefault(street_key(a), []).append(i)
    out = []
    for a in addresses:
        fa, sk = norm_address(a), street_key(a)
        hit = full.get(fa, [])
        if len(hit) == 1:
            out.append((hit[0], 'address (exact)')); continue
        cand = short.get(sk, []) if sk else []
        if len(cand) == 1:
            out.append((cand[0], 'address (street name)')); continue
        if len(hit) > 1 or len(cand) > 1:
            n = max(len(hit), len(cand))
            why = 'no street number' if fa.startswith('0 ') else 'same address'
            out.append((-1, f'ambiguous: {n} parcels share this address ({why})')); continue
        out.append((-1, 'no parcel with this address in the City file'))
    return out


def land_signal(d):
    ptype = d['property_type'].fillna('').astype(str).str.upper()
    explicit = ptype.str.contains('LAND') | ptype.str.contains('LOT')
    no_house = d['beds'].isna() & d['sqft'].isna() & d['year_built'].isna()
    return np.where(explicit, 'Listed as land', np.where(no_house, 'No house details', ''))


def match_parcels(d, parcels, k=30):
    """Parcel containing each listing point (exact polygon test among the k nearest parcel centers)."""
    ok = parcels['x_ft'].notna().to_numpy()
    pidx = np.where(ok)[0]
    tree = cKDTree(np.c_[parcels['x_ft'].to_numpy()[ok], parcels['y_ft'].to_numpy()[ok]])
    qx, qy = ll_to_ft(d['lat'].to_numpy(), d['lon'].to_numpy())
    dist, nn = tree.query(np.c_[qx, qy], k=min(k, len(pidx)))
    rings = parcels['rings'].to_numpy()
    match, how = [], []
    for i in range(len(d)):
        found = -1
        for j in np.atleast_1d(nn[i]):
            pi = pidx[j]
            if rings[pi] and points_in_rings([d['lon'].iat[i]], [d['lat'].iat[i]], rings[pi])[0]:
                found = pi
                break
        if found >= 0:
            match.append(found); how.append('inside parcel')
        elif np.atleast_1d(dist[i])[0] <= 150:
            match.append(pidx[np.atleast_1d(nn[i])[0]]); how.append('nearest parcel (within 150 ft)')
        else:
            match.append(-1); how.append('outside parcel file (e.g. outside the City)')
    d['parcel_row'] = match
    d['match_method'] = how
    return d


def enrich(d, parcels, scorer, buildings=None):
    d = d.copy()
    d['parcel_row'], d['match_method'] = -1, ''
    has_ll = (d['lat'].notna() & d['lon'].notna()).to_numpy()
    if has_ll.any():
        sub = match_parcels(d.loc[has_ll].copy(), parcels)
        d.loc[has_ll, 'parcel_row'] = sub['parcel_row'].to_numpy()
        d.loc[has_ll, 'match_method'] = sub['match_method'].to_numpy()
    if (~has_ll).any():
        res = match_by_address(d.loc[~has_ll, 'address'].tolist(), parcels)
        rows = np.array([r for r, _ in res], int)
        d.loc[~has_ll, 'parcel_row'] = rows
        d.loc[~has_ll, 'match_method'] = [m for _, m in res]
        got = rows >= 0
        idx = d.index[~has_ll][got]
        d.loc[idx, 'lat'] = parcels['lat'].to_numpy()[rows[got]]
        d.loc[idx, 'lon'] = parcels['lon'].to_numpy()[rows[got]]
    cols = ['PARCELID', 'OWNERNME1', 'owner_type', 'acres', 'LIVUNITS', 'IMPR_APPR', 'CLASSCD']
    rows = d['parcel_row'].to_numpy()
    for col in cols:
        vals = parcels[col].to_numpy(dtype=object)
        d[col] = pd.Series([vals[i] if i >= 0 else None for i in rows], index=d.index, dtype=object)
    for col in ('acres', 'LIVUNITS', 'IMPR_APPR'):
        d[col] = pd.to_numeric(d[col], errors='coerce')
    sc = scorer.score(d['lat'], d['lon'])
    for col in ('s_total', 'nmin', 'nmax'):
        d[col] = sc[col].to_numpy()
    d['land_signal'] = land_signal(d)
    d['assessor_vacant'] = (pd.to_numeric(d['LIVUNITS'], errors='coerce') == 0) & (pd.to_numeric(d['IMPR_APPR'], errors='coerce') == 0)
    if buildings is not None:
        from .overlays import buildings_near_points
        d['bldgs_within_60ft'] = buildings_near_points(d['lat'], d['lon'], buildings, 60)
    else:
        d['bldgs_within_60ft'] = np.nan
    ev = (d['land_signal'] == 'Listed as land').astype(int) + d['assessor_vacant'].astype(int) \
        + (d['bldgs_within_60ft'] == 0).astype(int)
    d['vacancy_evidence'] = ev       # 0-3: listing, assessor and building-footprint signals that agree
    return d.sort_values(['vacancy_evidence', 'nmin'], ascending=[False, False]).reset_index(drop=True)
