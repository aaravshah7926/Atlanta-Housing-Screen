"""Run the whole screening pipeline.

    python run_pipeline.py              # use whatever data is already in data/raw
    python run_pipeline.py --download   # download open data first (needs internet)

Steps: load parcels -> classify owners -> SiteLine scores -> select candidates -> first-stage flags
-> second-stage features -> map-layer evidence (buildings, parks, zoning, need) -> tiers -> ranking
-> Redfin listings -> DeKalb delinquent list -> outputs -> validation sample/report.
"""
import argparse
import json
import time
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd

from pipeline import dekalb, delinquent, overlays, rank, redfin, validate
from pipeline.data import GridScorer, classify_owners, load_parcels
from pipeline.outputs import write_map, write_workbook
from pipeline.screening import add_features, assign_tiers, first_stage_flags, select_candidates


def log(msg):
    print(time.strftime('%H:%M:%S'), msg, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default='config.toml')
    ap.add_argument('--download', action='store_true', help='download open data before running')
    args = ap.parse_args()
    with open(args.config, 'rb') as fh:
        cfg = tomllib.load(fh)
    P = {k: Path(v) for k, v in cfg['paths'].items()}
    P['outputs'].mkdir(parents=True, exist_ok=True)
    P['interim'].mkdir(parents=True, exist_ok=True)

    if args.download:
        from pipeline import download
        download.run(cfg)

    funnel, status = [], []

    # 1. Parcels, owners, scores
    log('Loading parcels')
    df = load_parcels(P['parcels_shp'], P['interim'])
    df = classify_owners(df, P['owners'])
    scorer = GridScorer(P['siteline_grid'])
    sc = scorer.score(df['lat'], df['lon'])
    for col in sc:
        df[col] = sc[col].to_numpy()
    check = scorer.score([33.7664], [-84.3491])['s_total'].iloc[0]
    log(f'SiteLine grid check at the SiteLine example point: {check} (web tool shows 39)')
    funnel += [('Parcels in file', len(df)), ('Public-owned (any public owner type)', int((df['owner_type'] != '').sum()))]

    # 2. Candidates and first-stage flags
    m = select_candidates(df, cfg['screen'])
    idx = np.where(m)[0]
    funnel.append(('Candidates: public, 0 units, $0 improvements, size and shape OK', len(idx)))
    df = add_features(df, idx, cfg['screen'])
    c = first_stage_flags(df.iloc[idx].copy(), cfg['screen'])
    funnel.append(('First-stage pass (no flags)', int((c['first_status'] == 'Screen pass').sum())))

    # 3. Map-layer evidence (each layer optional)
    buildings, covered = None, None
    if P['buildings'].exists():
        log('Building footprints')
        buildings = overlays.load_buildings(P['buildings'])
        covered = overlays.load_coverage(P['buildings'])
        c = overlays.building_coverage(c, buildings, covered)
    status.append(('Building footprints (OpenStreetMap)', buildings is not None, str(P['buildings'])))
    if P['parks'].exists():
        log('Parks')
        c = overlays.park_overlap(c, P['parks'])
    status.append(('Parks and greenspace', P['parks'].exists(), str(P['parks'])))
    if P['zoning'].exists():
        log('Zoning')
        c = overlays.zoning_join(c, P['zoning'], cfg['zoning'])
    status.append(('City of Atlanta zoning', P['zoning'].exists(), str(P['zoning'])))
    need_ok = P['tracts_shp'].exists() and P['acs_csv'].exists()
    if need_ok:
        log('Housing need (ACS)')
        c = overlays.tract_need(c, P['tracts_shp'], P['acs_csv'])
    status.append(('Housing need (Census ACS + TIGER tracts)', need_ok, str(P['acs_csv'])))

    # 4. Tiers and ranking
    c = assign_tiers(c, cfg['tiers'], cfg['screen']['stable_score_range'])
    c, used = rank.rank(c, cfg['rank'])
    for t in ('Pass (confirmed)', 'Keep', 'Review', 'Drop'):
        funnel.append((f'Tier: {t}', int((c['tier'] == t).sum())))
    log('Tiers: ' + json.dumps(c['tier'].value_counts().to_dict()))

    # 5. Redfin listings
    listings = pd.DataFrame()
    if any(P['redfin_dir'].glob('*.csv')):
        log('Redfin listings')
        listings = redfin.load_listings(P['redfin_dir'])
        if len(listings):
            listings = redfin.enrich(listings, df, scorer, buildings)
            funnel.append(('Redfin listings loaded', len(listings)))
            funnel.append(('Redfin listings with a land signal', int((listings['land_signal'] != '').sum())))
            listed = set(listings['PARCELID'].dropna())
            c['redfin_listed'] = c['PARCELID'].isin(listed)
    status.append(('Redfin listings', len(listings) > 0, str(P['redfin_dir'])))

    # 6. DeKalb delinquent list
    dk, dkm = pd.DataFrame(), pd.DataFrame()
    if any(P['dekalb_dir'].glob('*.pdf')):
        log('DeKalb delinquent-tax PDFs')
        dk = dekalb.parse_pdfs(P['dekalb_dir'])
        dkm = dekalb.cross_match(dk, listings)
        funnel += [('DeKalb delinquent parcels parsed', len(dk)), ('DeKalb delinquent parcels matched to a listing', len(dkm))]
    status.append(('DeKalb delinquent-tax list', len(dk) > 0, str(P['dekalb_dir'])))

    # 6b. Tax-delinquent land: Fulton Sheriff tax-sale lists + DeKalb delinquent list, matched to City parcels
    fulton_dir = Path(cfg['paths'].get('fulton_dir', 'data/raw/fulton'))
    fulton_dir.mkdir(parents=True, exist_ok=True)
    fl = delinquent.parse_fulton_pdfs(fulton_dir) if any(fulton_dir.glob('*.pdf')) else pd.DataFrame()
    status.append(('Fulton Sheriff tax-sale lists', len(fl) > 0, str(fulton_dir)))
    parts = [x for x in (dk.assign(county='DeKalb') if len(dk) else None, fl if len(fl) else None) if x is not None]
    leads, pres = pd.DataFrame(), pd.DataFrame()
    if parts:
        log('Tax-delinquent land')
        lists = pd.concat(parts, ignore_index=True)
        dcfg = {'min_acres': 0.15, 'min_compactness': 0.25, **cfg.get('delinquent', {})}
        L, counts, built_tax = delinquent.build_leads(df, lists, dcfg)
        funnel += [('Delinquent / tax-sale parcels listed (Fulton + DeKalb)', len(lists)),
                   ('  of which inside the City of Atlanta parcel file', counts['matched']),
                   ('  excluded: building on the tax record', counts['with_building']),
                   (f'  size ({dcfg["min_acres"]}+ ac), shape and score OK', counts['size_and_score_ok'])]
        if len(L):
            df = add_features(df, np.asarray(L.index), cfg['screen'])
            L['homes_400ft'] = df.loc[L.index, 'homes_400ft'].to_numpy()
            L = first_stage_flags(L, cfg['screen'])
            if buildings is not None:
                L = overlays.building_coverage(L, buildings, covered)
            if P['parks'].exists():
                L = overlays.park_overlap(L, P['parks'])
            if P['zoning'].exists():
                L = overlays.zoning_join(L, P['zoning'], cfg['zoning'])
            if need_ok:
                L = overlays.tract_need(L, P['tracts_shp'], P['acs_csv'])
            L['score_conf'] = np.where((L['nmax'] - L['nmin']) <= cfg['screen']['stable_score_range'], 'Stable', 'Boundary-sensitive')
            L = delinquent.assign_lead_tiers(L, cfg['tiers'])
            L['composite'], _ = rank.composite(rank.components(L), {**rank.DEFAULT_WEIGHTS, **cfg['rank']['weights']})
            L['lead_order'] = L['lead_tier'].map({'Lead: vacant land': 0, 'Lead: check first': 1, 'Drop': 2})
            leads = L.sort_values(['lead_order', 'composite'], ascending=[True, False]).reset_index(drop=True)
            for t in ('Lead: vacant land', 'Lead: check first', 'Drop'):
                funnel.append((f'  delinquent {t}', int((leads['lead_tier'] == t).sum())))
        # Preservation track: delinquent parcels that already have buildings
        pcfg = {'large_building_ft2': 5000, **cfg.get('preservation', {})}
        pres = delinquent.preservation(built_tax, leads, pcfg)
        if len(pres):
            if need_ok:
                pres = overlays.tract_need(pres.drop(columns=[x for x in ('tract', 'renter_share', 'burden30_share',
                                                                         'burden50_share', 'need_pctile') if x in pres]),
                                           P['tracts_shp'], P['acs_csv'])
            funnel.append(('Delinquent parcels that already have a building (preservation track)', len(pres)))
            for path, n in pres['suggested_path'].value_counts().items():
                funnel.append((f'  {path}', int(n)))

    # 7. Outputs
    log('Writing outputs')
    out_cols = [col for col in c.columns if col not in ('rings',)]
    c[out_cols].to_csv(P['outputs'] / 'candidates_all.csv', index=False)
    if len(listings):
        listings.drop(columns=['parcel_row']).to_csv(P['outputs'] / 'redfin_listings_matched.csv', index=False)
    private = ('OWNERNME1', 'OWNERNME2', 'PSTLADDRES', 'PSTLADDR_1', 'PSTLCITY', 'PSTLSTATE', 'PSTLZIP5', 'PSTLZIP4',
               'CNVYNAME', 'rings', 'x_ft', 'y_ft')
    if len(leads):
        leads[[col for col in leads.columns if col not in private]].to_csv(P['outputs'] / 'delinquent_leads.csv', index=False)
    if len(pres):
        pres[[col for col in pres.columns if col not in private]].to_csv(P['outputs'] / 'delinquent_built_preservation.csv', index=False)
    write_workbook(P['outputs'] / 'lihtc_public_land_screen.xlsx', c, funnel, status,
                   listings if len(listings) else None, dk if len(dk) else None, dkm if len(dkm) else None, used,
                   leads=leads if len(leads) else None, preservation=pres if len(pres) else None)
    rec = int(c['tier'].isin(['Pass (confirmed)', 'Keep']).sum())
    write_map(P['outputs'] / 'map.html', c, listings if len(listings) else None, leads=leads if len(leads) else None,
              preservation=pres if len(pres) else None,
              subtitle=
              f'{rec} recommended parcels from {len(df):,} City of Atlanta tax parcels, scored with SiteLine.')
    (P['outputs'] / 'funnel.json').write_text(json.dumps(dict(funnel), indent=2))

    # 8. Validation
    labels = Path('data/validation_labels.csv')
    if labels.exists():
        rep = validate.report(labels, P['outputs'] / 'validation_report.csv')
        log('Validation report written' if rep is not None else 'Validation labels found but none filled in yet')
    else:
        validate.make_sample(c, cfg['validation']['sample_size'], cfg['validation']['seed'],
                             P['outputs'] / 'validation_sample.csv')
        log('Wrote outputs/validation_sample.csv: label it, save as data/validation_labels.csv, rerun')
    for label, val in funnel:
        print(f'  {label}: {val}')
    log('Done')


if __name__ == '__main__':
    main()
