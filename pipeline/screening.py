"""Candidate selection, first-stage flags, second-stage features, and Keep/Review/Drop tiers."""
import re

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from .geo import ll_to_ft


def select_candidates(df, scfg):
    """Public, underused parcels big enough to matter and scored by SiteLine."""
    zero = (df['LIVUNITS'] == 0) & (df['IMPR_APPR'] == 0)
    m = ((df['owner_role'] == 'candidate') & ~df['owner_type'].isin(scfg['excluded_owner_types']) & zero
         & (df['acres'] >= scfg['min_acres']) & (df['compact'] >= scfg['min_compactness']) & df['s_total'].notna())
    return m


def first_stage_flags(c, scfg):
    kw = re.compile(r'\b(' + '|'.join(re.escape(k) for k in scfg['address_keywords']) + r')\b')
    flags = []
    for addr, acres, comp in zip(c['SITEADDRES'].fillna(''), c['acres'], c['compact']):
        a, f = addr.strip().upper(), []
        if acres > scfg['very_large_acres']:
            f.append(f'Very large (>{scfg["very_large_acres"]} ac): possible park, reservoir or institutional land')
        if a.startswith('0 ') or a == '':
            f.append('No street number: possible right-of-way, park or rear lot')
        hit = kw.search(a)
        if hit:
            f.append(f'Address contains "{hit.group(1)}": possible park, water, rail or right-of-way')
        if 'REAR' in a:
            f.append('Rear lot')
        if comp < scfg['narrow_compactness']:
            f.append('Narrow or irregular shape')
        flags.append('; '.join(f))
    c['first_flags'] = flags
    c['first_status'] = np.where(c['first_flags'] == '', 'Screen pass', 'Verify first')
    c['hard_flag'] = c['first_flags'].str.contains('Rear lot') | c['first_flags'].str.contains('Address contains')
    return c


def add_features(df, cand_idx, scfg):
    """Width, contiguous public land, homes nearby, unplatted ID. Written onto df for candidate rows."""
    A = df['acres'].to_numpy() * 43560
    P = np.sqrt(4 * np.pi * A / np.clip(df['compact'].to_numpy(), 1e-6, None))
    disc = P**2 - 16 * A
    df['w_eq'] = np.where(disc >= 0, (P - np.sqrt(np.clip(disc, 0, None))) / 4, np.sqrt(A))
    x, y = ll_to_ft(df['lat'].to_numpy(), df['lon'].to_numpy())
    df['x_ft'], df['y_ft'] = x, y

    # Chains of touching public, zero-improvement parcels (approximated from centers and sizes).
    pz = np.where((df['owner_type'] != '') & (df['LIVUNITS'] == 0) & (df['IMPR_APPR'] == 0) & np.isfinite(x))[0]
    r = np.sqrt(A[pz] / np.pi)
    tree = cKDTree(np.c_[x[pz], y[pz]])
    pairs = np.array(sorted(tree.query_pairs(r=1500)), int).reshape(-1, 2)
    if len(pairs):
        d = np.hypot(x[pz][pairs[:, 0]] - x[pz][pairs[:, 1]], y[pz][pairs[:, 0]] - y[pz][pairs[:, 1]])
        pairs = pairs[d <= 1.25 * (r[pairs[:, 0]] + r[pairs[:, 1]]) + 30]
    g = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(len(pz), len(pz)))
    _, lab = connected_components(g, directed=False)
    cl_acres = pd.Series(df['acres'].to_numpy()[pz]).groupby(lab).transform('sum').to_numpy()
    df['cl_acres'] = np.nan
    df.loc[df.index[pz], 'cl_acres'] = cl_acres

    # Homes within 400 ft of each candidate.
    ok = np.isfinite(x)
    all_tree = cKDTree(np.c_[x[ok], y[ok]])
    units = (df['LIVUNITS'].fillna(0).to_numpy() > 0)[ok]
    ci = np.asarray(cand_idx)
    nb = all_tree.query_ball_point(np.c_[x[ci], y[ci]], r=400)
    self_units = (df['LIVUNITS'].fillna(0).to_numpy() > 0)[ci].astype(int)
    df['homes_400ft'] = np.nan
    df.loc[df.index[ci], 'homes_400ft'] = [int(units[n].sum()) - s for n, s in zip(nb, self_units)]
    df['unplatted_id'] = df['PARCELID'].fillna('').str.contains('LL')
    return df


def assign_tiers(c, tcfg, stable_range=3):
    """Second-stage tiers from land evidence. Overlay columns (bldg_cover, in_park) are used only when present."""
    devo = c['owner_type'].isin(tcfg['development_owners']).to_numpy()
    gov = c['owner_type'].isin(tcfg['government_owners']).to_numpy()
    has_bldg = 'bldg_cover' in c and c['bldg_cover'].notna().any()
    has_park = 'in_park' in c and c['in_park'].notna().any()
    tiers, reasons = [], []
    for i, (_, r) in enumerate(c.iterrows()):
        drop, soft, pos = [], [], []
        flagged = r['first_status'] != 'Screen pass'
        if r['hard_flag']:
            drop.append('Rear lot or park/water/rail/right-of-way keyword in address')
        if r['w_eq'] < tcfg['min_width_ft']:
            drop.append(f'Too narrow to build (about {r["w_eq"]:.0f} ft wide)')
        park_like = gov[i] and r['cl_acres'] >= tcfg['park_cluster_acres']
        if park_like and flagged:
            drop.append(f'City/County parcel inside a {r["cl_acres"]:.0f}-acre block of contiguous public land (park-like)')
        if park_like and not flagged:
            soft.append(f'City/County parcel inside a {r["cl_acres"]:.0f}-acre block of contiguous public land (possible park)')
        if r['acres'] > 8 and gov[i]:
            drop.append(f'Very large ({r["acres"]:.0f} ac) City/County tract with no improvements (likely park, utility or greenspace)')
        if gov[i] and tcfg['soft_cluster_acres'] < r['cl_acres'] < tcfg['park_cluster_acres']:
            soft.append(f'Contiguous public land of {r["cl_acres"]:.0f} ac nearby')
        if devo[i] and r['cl_acres'] >= tcfg['soft_cluster_acres']:
            pos.append(f'Part of a {r["cl_acres"]:.0f}-acre contiguous holding by a housing/development owner (assemblage potential)')
        if r['homes_400ft'] < tcfg['min_homes_400ft']:
            soft.append(f'Few homes nearby ({int(r["homes_400ft"])} within 400 ft)')
        if tcfg['min_width_ft'] <= r['w_eq'] < tcfg['narrow_width_ft']:
            soft.append(f'Narrow (about {r["w_eq"]:.0f} ft wide)')
        if r['unplatted_id']:
            soft.append('Unplatted land-lot parcel ID')
        if r['acres'] > 8 and devo[i]:
            soft.append(f'Large site ({r["acres"]:.0f} ac): would need a master-plan approach')
        # ---- evidence from open map layers (only when downloaded)
        if has_park and r.get('in_park') == True:  # noqa: E712 (numpy bools)
            drop.append(f'Inside a mapped park or greenspace ({r.get("park_name") or "unnamed"})')
        if has_bldg and pd.notna(r.get('bldg_cover')):
            if r['bldg_cover'] >= tcfg['max_building_cover']:
                drop.append(f'Mapped building footprints cover {r["bldg_cover"]:.0%} of the parcel')
            elif r['bldg_cover'] >= tcfg['soft_building_cover']:
                soft.append(f'Mapped building footprints cover {r["bldg_cover"]:.0%} of the parcel')
            else:
                pos.append('No mapped buildings on the parcel')
        # Zoning is reported in its own column (zoning_status) and in the ranking, not in the land tiers:
        # rezoning is a policy step, while the tiers describe whether the land itself looks usable.
        # Development authorities often hold title to finished private projects under tax-abatement
        # (bond-for-title) leases, and the building may not appear on the authority's tax record.
        # Such parcels need a check unless mapped building footprints show the parcel is empty.
        checks = []
        # Footprint layers can lag new construction (the case this rule exists for), so they may confirm
        # a building on development-authority land (handled by the drop rule above) but never clear it.
        if r['owner_type'] in tcfg.get('verify_owners', ['Development authority / Invest Atlanta']):
            checks.append('Development-authority title: may be a finished project under a tax-abatement lease '
                          '(check for a building)')
        posn = '; '.join(pos)
        why = '; '.join(soft + checks) + ('; ' + posn if posn else '')
        if drop:
            tiers.append('Drop'); reasons.append('; '.join(drop))
        elif not flagged:
            if not soft and not checks:
                tiers.append('Pass (confirmed)'); reasons.append(posn)
            else:
                tiers.append('Review'); reasons.append(why)
        elif not soft and not checks:
            tiers.append('Keep'); reasons.append(posn)
        elif len(soft) <= 1:
            tiers.append('Review'); reasons.append(why)
        else:
            tiers.append('Drop'); reasons.append('Multiple concerns: ' + '; '.join(soft))
    c['tier'], c['tier_reason'] = tiers, reasons
    c['score_conf'] = np.where((c['nmax'] - c['nmin']) <= stable_range, 'Stable', 'Boundary-sensitive')
    order = {'Pass (confirmed)': 0, 'Keep': 1, 'Review': 2, 'Drop': 3}
    c['tier_order'] = c['tier'].map(order)
    return c.sort_values(['tier_order', 'nmin', 's_total', 'acres'], ascending=[True, False, False, False])
