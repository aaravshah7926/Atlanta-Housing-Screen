"""Composite ranking with a weight-sensitivity test."""
import numpy as np
import pandas as pd

RECOMMENDED = ('Pass (confirmed)', 'Keep')


def components(c):
    comp = pd.DataFrame(index=c.index)
    comp['conservative_score'] = (c['nmin'] / 46).clip(0, 1)
    comp['acreage'] = (np.log1p(c['acres']) / np.log1p(8)).clip(0, 1)
    comp['need'] = c['need_pctile'] if 'need_pctile' in c else np.nan
    if 'bldg_cover' in c and c['bldg_cover'].notna().any():
        comp['vacancy_evidence'] = np.where(c['bldg_cover'].isna(), 0.5, np.where(c['bldg_cover'] < 0.03, 1.0, 0.0))
    else:
        comp['vacancy_evidence'] = np.nan
    comp['confidence'] = np.where(c['score_conf'] == 'Stable', 1.0, 0.5)
    if 'zone_cat' in c and c['zone_cat'].notna().any():
        comp['zoning'] = c['zone_cat'].map({'multifamily': 1.0, 'other': 0.5, 'single_family': 0.25,
                                           'industrial': 0.0}).fillna(0.5)
    else:
        comp['zoning'] = np.nan
    return comp


def composite(comp, weights):
    use = {k: w for k, w in weights.items() if k in comp and comp[k].notna().any()}
    tot = sum(use.values())
    score = sum(comp[k].fillna(comp[k].median()) * w / tot for k, w in use.items())
    return score, sorted(use)


DEFAULT_WEIGHTS = {'zoning': 0.15}


def rank(c, rcfg):
    rcfg = {**rcfg, 'weights': {**DEFAULT_WEIGHTS, **rcfg['weights']}}
    comp = components(c)
    c['composite'], used = composite(comp, rcfg['weights'])
    rec = c['tier'].isin(RECOMMENDED)
    c['rank_recommended'] = np.nan
    c.loc[rec, 'rank_recommended'] = c.loc[rec, 'composite'].rank(ascending=False, method='first')
    # Sensitivity: perturb each weight by x0.5-1.5 and count how often a parcel stays in the top N.
    rng = np.random.default_rng(rcfg['seed'])
    hits = pd.Series(0, index=c.index[rec])
    sub = comp.loc[rec]
    for _ in range(rcfg['draws']):
        w = {k: v * rng.uniform(0.5, 1.5) for k, v in rcfg['weights'].items()}
        s, _ = composite(sub, w)
        hits[s.nlargest(rcfg['top_n']).index] += 1
    c['top_n_share'] = np.nan
    c.loc[rec, 'top_n_share'] = hits / rcfg['draws']
    return c, used
