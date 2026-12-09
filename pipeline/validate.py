"""Hand-label a sample of parcels on aerial imagery, then measure how often the pipeline agrees.

1. The pipeline writes outputs/validation_sample.csv (stratified by tier).
2. Open each map link, switch to satellite view, and fill the `label` column with one of:
   vacant_buildable, park_greenspace, built, row_or_sliver, unsure
3. Save it as data/validation_labels.csv and rerun: outputs/validation_report.csv appears.
"""
from pathlib import Path

import numpy as np
import pandas as pd

LABELS = ['vacant_buildable', 'park_greenspace', 'built', 'row_or_sliver', 'unsure']
SHARES = {'Pass (confirmed)': 0.25, 'Keep': 0.35, 'Review': 0.2, 'Drop': 0.2}


def make_sample(c, n, seed, out_csv):
    out_csv = Path(out_csv)
    rng = np.random.default_rng(seed)
    parts = []
    for tier, share in SHARES.items():
        pool = c[c['tier'] == tier]
        k = min(len(pool), int(round(n * share)))
        if k:
            parts.append(pool.iloc[rng.choice(len(pool), k, replace=False)])
    s = pd.concat(parts)
    t = pd.DataFrame({'PARCELID': s['PARCELID'], 'address': s['SITEADDRES'], 'tier': s['tier'],
                      'lat': s['lat'].round(6), 'lon': s['lon'].round(6),
                      'satellite_link': [f'https://www.google.com/maps/@{a:.6f},{b:.6f},19z/data=!3m1!1e3'
                                         for a, b in zip(s['lat'], s['lon'])],
                      'label': '', 'notes': ''})
    t.sample(frac=1, random_state=seed).to_csv(out_csv, index=False)   # shuffled so tiers are not obvious
    return t


def report(labels_csv, out_csv):
    lab = pd.read_csv(labels_csv)
    lab = lab[lab['label'].isin(LABELS) & (lab['label'] != 'unsure')]
    if lab.empty:
        return None
    lab['recommended'] = lab['tier'].isin(['Pass (confirmed)', 'Keep'])
    lab['good'] = lab['label'] == 'vacant_buildable'
    rows = [{'metric': 'Labeled parcels', 'value': len(lab)},
            {'metric': 'Precision of recommended tiers (share truly vacant and buildable)',
             'value': round(lab.loc[lab.recommended, 'good'].mean(), 3) if lab.recommended.any() else np.nan},
            {'metric': 'Share of Drop parcels that really were not buildable',
             'value': round(1 - lab.loc[lab.tier == 'Drop', 'good'].mean(), 3) if (lab.tier == 'Drop').any() else np.nan},
            {'metric': 'Share of truly buildable parcels the pipeline recommended (recall)',
             'value': round(lab.loc[lab.good, 'recommended'].mean(), 3) if lab.good.any() else np.nan}]
    conf = pd.crosstab(lab['tier'], lab['label'])
    rep = pd.DataFrame(rows)
    rep.to_csv(out_csv, index=False)
    conf.to_csv(Path(out_csv).with_name('validation_confusion.csv'))
    return rep, conf
