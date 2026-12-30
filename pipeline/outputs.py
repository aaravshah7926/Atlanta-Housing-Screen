"""Write the ranked workbook, CSVs, and an interactive Leaflet map (static HTML for GitHub Pages)."""
import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

F = 'Arial'
HF = Font(name=F, bold=True, color='FFFFFF', size=10)
HFILL = PatternFill('solid', start_color='1F3864')
NF = Font(name=F, size=10)
BF = Font(name=F, size=10, bold=True)
LINK = Font(name=F, size=10, color='0563C1', underline='single')
TIER_FILL = {'Pass (confirmed)': 'C6E0B4', 'Keep': 'E2EFDA', 'Review': 'FFF2CC', 'Drop': 'F8CBAD'}

CAND_SPEC = [  # header, column, width, number format
    ('Parcel ID', 'PARCELID', 18, None), ('Owner type', 'owner_type', 22, None), ('Owner (as recorded)', 'OWNERNME1', 30, None),
    ('Site address', 'SITEADDRES', 28, None), ('Neighborhood', 'NEIGHBORHO', 18, None), ('NPU', 'NPU', 6, None),
    ('Tax class', 'CLASSCD', 8, None), ('Acres', 'acres', 8, '0.00'), ('Est. width (ft)', 'w_eq', 9, '0'),
    ('Contiguous public acres', 'cl_acres', 11, '0.0'), ('Homes within 400 ft', 'homes_400ft', 10, '0'),
    ('SiteLine total (cell)', 's_total', 10, '0.0'), ('Lowest nearby cell', 'nmin', 10, '0.0'),
    ('Highest nearby cell', 'nmax', 10, '0.0'), ('Score confidence', 'score_conf', 14, None),
    ('Building cover (mapped)', 'bldg_cover', 10, '0%'), ('Buildings on parcel', 'bldg_count', 9, '0'),
    ('In mapped park', 'in_park', 9, None), ('Zoning', 'zone_class', 10, None), ('Zoning readiness', 'zoning_status', 24, None),
    ('Tract need percentile', 'need_pctile', 10, '0%'), ('Composite score', 'composite', 10, '0.000'),
    ('Rank (recommended)', 'rank_recommended', 10, '0'), ('Share of weight draws in top N', 'top_n_share', 11, '0%'),
    ('Tier', 'tier', 15, None), ('Why this tier', 'tier_reason', 60, None), ('First-screen flags', 'first_flags', 46, None),
    ('Latitude', 'lat', 10, '0.000000'), ('Longitude', 'lon', 11, '0.000000'),
]


def _clean(v):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return None
    if isinstance(v, (np.bool_, bool)):
        return 'Yes' if v else 'No'
    if isinstance(v, np.generic):
        return v.item()
    return v


def write_table(ws, df, spec, link_cols=True):
    headers = ['Row'] + [h for h, *_ in spec] + (['SiteLine coordinates (paste into tool)', 'Map link'] if link_cols else [])
    widths = [6] + [w for _, _, w, _ in spec] + ([24, 20] if link_cols else [])
    for j, (h, w) in enumerate(zip(headers, widths), 1):
        cell = ws.cell(row=1, column=j, value=h)
        cell.font, cell.fill = HF, HFILL
        cell.alignment = Alignment(wrap_text=True, vertical='center', horizontal='center')
        ws.column_dimensions[get_column_letter(j)].width = w
    ws.row_dimensions[1].height = 44
    cols = {col: j + 2 for j, (_, col, _, _) in enumerate(spec)}
    lat_l = get_column_letter(cols['lat']) if 'lat' in cols else None
    lon_l = get_column_letter(cols['lon']) if 'lon' in cols else None
    for i, (_, r) in enumerate(df.iterrows()):
        x = i + 2
        ws.cell(row=x, column=1, value='=ROW()-1').font = NF
        for j, (_, col, _, fmt) in enumerate(spec, 2):
            cell = ws.cell(row=x, column=j, value=_clean(r[col]) if col in r else None)
            cell.font = NF
            if fmt:
                cell.number_format = fmt
            if col == 'tier' and r[col] in TIER_FILL:
                cell.fill = PatternFill('solid', start_color=TIER_FILL[r[col]])
        if link_cols and lat_l and not pd.isna(r.get('lat')):
            n = len(spec) + 2
            ws.cell(row=x, column=n, value=f'=ROUND({lat_l}{x},5)&", "&ROUND({lon_l}{x},5)').font = NF
            ws.cell(row=x, column=n + 1,
                    value=f'=HYPERLINK("https://www.google.com/maps/@"&{lat_l}{x}&","&{lon_l}{x}&",19z/data=!3m1!1e3","Satellite view")').font = LINK
    ws.freeze_panes = 'C2'
    ws.auto_filter.ref = f'A1:{get_column_letter(len(headers))}{len(df) + 1}'
    return len(df) + 1


def write_workbook(path, c, funnel, status, listings=None, dekalb=None, dekalb_matches=None, used_weights=(), leads=None,
                   preservation=None):
    wb = Workbook()
    rec = c[c['tier'].isin(['Pass (confirmed)', 'Keep'])].sort_values('rank_recommended')
    ws = wb.active
    ws.title = 'Ranked'
    write_table(ws, rec, CAND_SPEC)
    write_table(wb.create_sheet('Review'), c[c['tier'] == 'Review'], CAND_SPEC)
    write_table(wb.create_sheet('Dropped'), c[c['tier'] == 'Drop'], CAND_SPEC)
    n_all = write_table(wb.create_sheet('All candidates'), c, CAND_SPEC)
    tier_col = get_column_letter([h for h, *_ in CAND_SPEC].index('Tier') + 2)
    score_col = get_column_letter([h for h, *_ in CAND_SPEC].index('SiteLine total (cell)') + 2)

    if listings is not None and len(listings):
        spec = [('Address', 'address', 28, None), ('Location (listing)', 'location', 16, None), ('ZIP', 'zip', 8, None),
                ('Price', 'price', 12, '$#,##0'), ('Property type', 'property_type', 16, None), ('Status', 'status', 14, None),
                ('Lot size (sq ft)', 'lot_sqft', 12, '#,##0'), ('Land signal', 'land_signal', 16, None),
                ('Matched parcel', 'PARCELID', 18, None), ('Match method', 'match_method', 22, None),
                ('Owner type', 'owner_type', 18, None), ('Assessor: 0 units and $0 improvements', 'assessor_vacant', 12, None),
                ('Buildings within 60 ft (OSM)', 'bldgs_within_60ft', 10, '0'), ('Vacancy evidence (0-3)', 'vacancy_evidence', 10, '0'),
                ('SiteLine total (cell)', 's_total', 10, '0.0'), ('Lowest nearby cell', 'nmin', 10, '0.0'),
                ('Listing URL', 'url', 40, None), ('Latitude', 'lat', 10, '0.000000'), ('Longitude', 'lon', 11, '0.000000')]
        write_table(wb.create_sheet('Redfin listings'), listings, spec)
    n_leads = 0
    if leads is not None and len(leads):
        lspec = [('County', 'county', 8, None), ('Parcel ID', 'PARCELID', 18, None), ('Site address', 'SITEADDRES', 28, None),
                 ('Neighborhood', 'NEIGHBORHO', 18, None), ('NPU', 'NPU', 6, None), ('Acres', 'acres', 8, '0.00'),
                 ('Est. width (ft)', 'w_eq', 9, '0'), ('Building on tax record?', 'vacancy_tax_record', 26, None),
                 ('Amount due on list', 'amount_due', 12, '$#,##0.00'), ('List file', 'source', 22, None),
                 ('SiteLine total (cell)', 's_total', 10, '0.0'), ('Lowest nearby cell', 'nmin', 10, '0.0'),
                 ('Score confidence', 'score_conf', 14, None), ('In mapped park', 'in_park', 9, None),
                 ('Zoning', 'zone_class', 10, None), ('Zoning readiness', 'zoning_status', 24, None),
                 ('Tract need percentile', 'need_pctile', 10, '0%'), ('Composite score', 'composite', 10, '0.000'),
                 ('Lead tier', 'lead_tier', 18, None), ('Why', 'lead_reason', 50, None),
                 ('Latitude', 'lat', 10, '0.000000'), ('Longitude', 'lon', 11, '0.000000')]
        n_leads = write_table(wb.create_sheet('Delinquent leads'), leads, lspec)
    n_pres = 0
    if preservation is not None and len(preservation):
        pspec = [('County', 'county', 8, None), ('Parcel ID', 'PARCELID', 18, None), ('Site address', 'SITEADDRES', 28, None),
                 ('Neighborhood', 'NEIGHBORHO', 18, None), ('NPU', 'NPU', 6, None), ('Acres', 'acres', 8, '0.00'),
                 ('Housing units (tax record)', 'LIVUNITS', 10, '0'), ('Building value (tax record)', 'IMPR_APPR', 12, '$#,##0'),
                 ('Buildings mapped', 'bldg_count', 9, '0'), ('Largest building (sq ft)', 'bldg_max_ft2', 11, '#,##0'),
                 ('Building evidence', 'built_evidence', 20, None), ('Building type', 'building_type', 30, None),
                 ('Suggested path', 'suggested_path', 44, None), ('SiteLine total (cell)', 's_total', 10, '0.0'),
                 ('Tract need percentile', 'need_pctile', 10, '0%'), ('List file', 'source', 22, None),
                 ('Latitude', 'lat', 10, '0.000000'), ('Longitude', 'lon', 11, '0.000000')]
        n_pres = write_table(wb.create_sheet('Delinquent built (preserve)'), preservation, pspec)
    if dekalb is not None and len(dekalb):
        spec = [('Parcel ID', 'parcel_id', 16, None), ('Address (parsed)', 'address_guess', 30, None),
                ('Amount due', 'amount_due', 12, '$#,##0.00'), ('Source file', 'source', 26, None), ('Page', 'page', 6, '0')]
        write_table(wb.create_sheet('DeKalb delinquent'), dekalb, spec, link_cols=False)
    if dekalb_matches is not None and len(dekalb_matches):
        spec = [('Parcel ID', 'parcel_id', 16, None), ('Delinquent-list address', 'address_guess', 28, None),
                ('Amount due', 'amount_due', 12, '$#,##0.00'), ('Listing address', 'address', 28, None),
                ('Land signal', 'land_signal', 16, None), ('Buildings within 60 ft (OSM)', 'bldgs_within_60ft', 10, '0'),
                ('SiteLine total (cell)', 's_total', 10, '0.0'), ('Listing URL', 'url', 40, None),
                ('Latitude', 'lat', 10, '0.000000'), ('Longitude', 'lon', 11, '0.000000')]
        write_table(wb.create_sheet('DeKalb x Redfin'), dekalb_matches, spec)

    s = wb.create_sheet('Summary', 0)
    for col, w in zip('ABCD', (60, 14, 14, 64)):
        s.column_dimensions[col].width = w
    s['A1'] = 'Atlanta public-land LIHTC screen: automated pipeline output'
    s['A1'].font = Font(name=F, bold=True, size=14)
    s['A2'] = f'Run date {date.today().isoformat()}. Tier counts are formulas over the All candidates sheet; the funnel comes from the pipeline log.'
    s['A2'].font = Font(name=F, italic=True, size=9, color='595959')
    for j, h in enumerate(['Tier', 'Parcels', 'Score 36+'], 1):
        cell = s.cell(row=4, column=j, value=h)
        cell.font, cell.fill = HF, HFILL
    for k, t in enumerate(TIER_FILL):
        r = 5 + k
        s.cell(row=r, column=1, value=t).fill = PatternFill('solid', start_color=TIER_FILL[t])
        s.cell(row=r, column=2, value=f"=COUNTIF('All candidates'!{tier_col}2:{tier_col}{n_all},A{r})").font = BF
        s.cell(row=r, column=3, value=f"=COUNTIFS('All candidates'!{tier_col}2:{tier_col}{n_all},A{r},"
                                      f"'All candidates'!{score_col}2:{score_col}{n_all},\">=36\")").font = NF
    s.cell(row=9, column=1, value='Total').font = BF
    s.cell(row=9, column=2, value='=SUM(B5:B8)').font = BF
    s.cell(row=9, column=3, value='=SUM(C5:C8)').font = BF
    zs_col = get_column_letter([h for h, *_ in CAND_SPEC].index('Zoning readiness') + 2)
    rz = 11
    for j, h in enumerate(['Recommended parcels (Pass + Keep) by zoning', 'Parcels', 'Score 36+'], 1):
        cell = s.cell(row=rz, column=j, value=h)
        cell.font, cell.fill = HF, HFILL
    statuses = ['Allows multifamily (verify)', 'Needs rezoning: single-family', 'Needs rezoning: industrial',
                'Other district: check ordinance', 'Unknown']
    rng = lambda col: f"'All candidates'!{col}2:{col}{n_all}"
    for k, st in enumerate(statuses):
        r = rz + 1 + k
        s.cell(row=r, column=1, value=st).font = NF
        s.cell(row=r, column=2, value=f'=COUNTIFS({rng(tier_col)},"Pass (confirmed)",{rng(zs_col)},A{r})'
                                      f'+COUNTIFS({rng(tier_col)},"Keep",{rng(zs_col)},A{r})').font = BF
        s.cell(row=r, column=3, value=f'=COUNTIFS({rng(tier_col)},"Pass (confirmed)",{rng(zs_col)},A{r},{rng(score_col)},">=36")'
                                      f'+COUNTIFS({rng(tier_col)},"Keep",{rng(zs_col)},A{r},{rng(score_col)},">=36")').font = NF
    rf = rz + len(statuses) + 2
    if n_leads:
        for j, h in enumerate(['Tax-delinquent leads (inside Atlanta)', 'Parcels', 'Zoned for apartments'], 1):
            cell = s.cell(row=rf, column=j, value=h)
            cell.font, cell.fill = HF, HFILL
        lt = get_column_letter(20)   # 'Lead tier' column in the Delinquent leads sheet
        lz = get_column_letter(17)   # 'Zoning readiness'
        L = lambda col: f"'Delinquent leads'!{col}2:{col}{n_leads}"
        for k, t in enumerate(['Lead: vacant land', 'Lead: check first', 'Drop']):
            r = rf + 1 + k
            s.cell(row=r, column=1, value=t).font = NF
            s.cell(row=r, column=2, value=f'=COUNTIF({L(lt)},A{r})').font = BF
            s.cell(row=r, column=3, value=f'=COUNTIFS({L(lt)},A{r},{L(lz)},"Allows multifamily (verify)")').font = NF
        rf += 5
    if n_pres:
        for j, h in enumerate(['Delinquent parcels with buildings: suggested path', 'Parcels', 'High-need tracts'], 1):
            cell = s.cell(row=rf, column=j, value=h)
            cell.font, cell.fill = HF, HFILL
        pc, nc = get_column_letter(14), get_column_letter(16)   # 'Suggested path', 'Tract need percentile'
        PR = lambda col: f"'Delinquent built (preserve)'!{col}2:{col}{n_pres}"
        paths = ['LIHTC acquisition-rehab: preserve existing rental', 'Preservation or Land Bank rehab',
                 'Check: possible LIHTC preservation', 'Owner retention: tax relief and legal help (not acquisition)',
                 'Likely a home: owner retention (not acquisition)', 'Check current use']
        for k, t in enumerate(paths):
            r = rf + 1 + k
            s.cell(row=r, column=1, value=t).font = NF
            s.cell(row=r, column=2, value=f'=COUNTIF({PR(pc)},A{r})').font = BF
            s.cell(row=r, column=3, value=f'=COUNTIFS({PR(pc)},A{r},{PR(nc)},">=0.6")').font = NF
        rf += len(paths) + 2
    s.cell(row=rf, column=1, value='Pipeline funnel').font = BF
    for k, (label, val) in enumerate(funnel):
        s.cell(row=rf + 1 + k, column=1, value=label).font = NF
        s.cell(row=rf + 1 + k, column=2, value=val).font = BF
    r0 = rf + 2 + len(funnel)
    s.cell(row=r0, column=1, value='Data layers used in this run').font = BF
    for k, (label, ok, note) in enumerate(status):
        s.cell(row=r0 + 1 + k, column=1, value=label).font = NF
        s.cell(row=r0 + 1 + k, column=2, value='Used' if ok else 'Missing').font = BF
        s.cell(row=r0 + 1 + k, column=4, value=note).font = Font(name=F, size=9, color='595959')
    r1 = r0 + 2 + len(status)
    s.cell(row=r1, column=1, value='Ranking components used: ' + ', '.join(used_weights)).font = NF
    s.cell(row=r1 + 1, column=1, value='Nothing here confirms a parcel is vacant, buildable or available. Verify ownership, '
                                       'zoning and aerial imagery, and confirm finalists in the SiteLine web tool.').font = Font(name=F, size=9, italic=True)
    wb.save(path)


MAP_HTML = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Atlanta public land for LIHTC: screening map</title>
<link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/leaflet/1.9.4/leaflet.min.css">
<script src="https://cdnjs.cloudflare.com/ajax/libs/leaflet/1.9.4/leaflet.min.js"></script>
<style>
 :root{--bg:#ffffff;--fg:#1b2a28;--muted:#5d6c66;--panel:#ffffffee}
 @media (prefers-color-scheme: dark){:root{--bg:#121816;--fg:#e8efec;--muted:#a9b7b2;--panel:#1b2321ee}}
 html,body{height:100%;margin:0;background:var(--bg);color:var(--fg);font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif}
 #map{position:absolute;inset:0}
 .panel{position:absolute;z-index:1000;top:12px;left:56px;max-width:340px;background:var(--panel);color:var(--fg);
        padding:10px 14px;border-radius:10px;box-shadow:0 1px 6px #0003;font-size:14px}
 .panel h1{font-size:16px;margin:0 0 4px}.panel p{margin:4px 0;color:var(--muted)}
 .dot{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:6px}
</style></head><body>
<div id="map"></div>
<div class="panel"><h1>Public land for LIHTC housing</h1>
<p>__SUBTITLE__</p>
<div><span class="dot" style="background:#1f7a4d"></span>Recommended (Pass or Keep)</div>
<div><span class="dot" style="background:#d99a1e"></span>Review</div>
<div><span class="dot" style="background:#b8463b"></span>Drop (hidden by default)</div>
<div><span class="dot" style="background:#6a3d9a"></span>Tax-delinquent land leads</div>
<div><span class="dot" style="background:#0b7285"></span>Delinquent apartment buildings to preserve</div>
<div><span class="dot" style="background:#2f6fb5"></span>Redfin land listings (when CSVs are added)</div>
<p>Screening leads only, not verified sites.</p></div>
<script>
const DATA = __DATA__;
const map = L.map('map').setView([33.765, -84.40], 12);
// Background maps that need no account key. OpenStreetMap's servers refuse pages opened from a local
// file, so a local preview starts on the USGS map instead.
const usgs = 'https://basemap.nationalmap.gov/arcgis/rest/services/';
const bases = {
  'Streets': L.tileLayer('https://tile.openstreetmap.org/{z}/{x}/{y}.png',
    {maxZoom: 19, className: 'streets-tiles', attribution: '&copy; OpenStreetMap contributors'}),
  'Topographic': L.tileLayer(usgs + 'USGSTopo/MapServer/tile/{z}/{y}/{x}',
    {maxZoom: 19, maxNativeZoom: 16, attribution: 'USGS The National Map'}),
  'Satellite': L.tileLayer(usgs + 'USGSImageryOnly/MapServer/tile/{z}/{y}/{x}',
    {maxZoom: 19, maxNativeZoom: 16, attribution: 'USGS The National Map'}),
};
(location.protocol === 'file:' ? bases['Topographic'] : bases['Streets']).addTo(map);

const colors = {'Pass (confirmed)':'#1f7a4d','Keep':'#1f7a4d','Review':'#d99a1e','Drop':'#b8463b','listing':'#2f6fb5'};
const groups = {Recommended: L.layerGroup(), Review: L.layerGroup(), Drop: L.layerGroup(), 'Redfin land listings': L.layerGroup()};
function esc(s){return String(s ?? '').replace(/[&<>"]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));}
for (const d of DATA.parcels) {
  const g = (d.tier === 'Pass (confirmed)' || d.tier === 'Keep') ? groups.Recommended : groups[d.tier];
  const sat = `https://www.google.com/maps/@${d.lat},${d.lon},19z/data=!3m1!1e3`;
  L.circleMarker([d.lat, d.lon], {radius: 4 + Math.min(d.acres, 8), color: colors[d.tier], weight: 1, fillOpacity: 0.7})
   .bindPopup(`<b>${esc(d.addr)}</b><br>${esc(d.owner)} &middot; ${d.acres.toFixed(2)} ac<br>` +
              `SiteLine ${d.score} (lowest nearby ${d.nmin}) &middot; ${esc(d.conf)}<br>` +
              `Tier: <b>${esc(d.tier)}</b>${d.rank ? ' &middot; rank ' + d.rank : ''}<br>` +
              (d.zoning ? `Zoning: ${esc(d.zoning)}<br>` : '') + `<i>${esc(d.why)}</i><br>` +
              `<a href="${sat}" target="_blank" rel="noopener">Satellite view</a>`).addTo(g);
}
for (const d of DATA.listings) {
  L.circleMarker([d.lat, d.lon], {radius: 5, color: colors.listing, weight: 1, fillOpacity: 0.8})
   .bindPopup(`<b>${esc(d.addr)}</b><br>${esc(d.ptype)} &middot; ${d.price ? '$' + d.price.toLocaleString() : ''}<br>` +
              `Vacancy evidence ${d.ev}/3 &middot; SiteLine ${d.score ?? 'n/a'}` + (d.url ? `<br><a href="${esc(d.url)}" target="_blank" rel="noopener">Listing</a>` : ''))
   .addTo(groups['Redfin land listings']);
}
groups['Tax-delinquent leads'] = L.layerGroup();
for (const d of DATA.leads) {
  const sat = `https://www.google.com/maps/@${d.lat},${d.lon},19z/data=!3m1!1e3`;
  L.circleMarker([d.lat, d.lon], {radius: 4 + Math.min(d.acres, 6), color: '#6a3d9a', weight: 1, fillOpacity: 0.75})
   .bindPopup(`<b>${esc(d.addr)}</b> (tax-delinquent, ${esc(d.county)})<br>${d.acres.toFixed(2)} ac &middot; SiteLine ${d.score ?? 'n/a'}<br>` +
              `<b>${esc(d.tier)}</b><br>` + (d.zoning ? `Zoning: ${esc(d.zoning)}<br>` : '') + `<i>${esc(d.why)}</i><br>` +
              `<a href="${sat}" target="_blank" rel="noopener">Satellite view</a>`).addTo(groups['Tax-delinquent leads']);
}
if (!DATA.leads.length) { delete groups['Tax-delinquent leads']; } else { groups['Tax-delinquent leads'].addTo(map); }
groups['Delinquent buildings to preserve'] = L.layerGroup();
for (const d of DATA.preserve) {
  L.circleMarker([d.lat, d.lon], {radius: 6, color: '#0b7285', weight: 2, fillOpacity: 0.5})
   .bindPopup(`<b>${esc(d.addr)}</b><br>${esc(d.type)}<br><b>${esc(d.path)}</b><br>SiteLine ${d.score ?? 'n/a'}`)
   .addTo(groups['Delinquent buildings to preserve']);
}
if (!DATA.preserve.length) { delete groups['Delinquent buildings to preserve']; } else { groups['Delinquent buildings to preserve'].addTo(map); }
groups.Recommended.addTo(map); groups.Review.addTo(map);
if (DATA.listings.length) { groups['Redfin land listings'].addTo(map); } else { delete groups['Redfin land listings']; }
L.control.layers(bases, groups, {collapsed: false, position: 'topright'}).addTo(map);
</script></body></html>
"""


def write_map(path, c, listings=None, subtitle='', leads=None, preservation=None):
    def num(v, nd=1):
        return None if pd.isna(v) else round(float(v), nd)
    parcels = [{'lat': round(r.lat, 6), 'lon': round(r.lon, 6), 'addr': r.SITEADDRES, 'owner': r.owner_type,
                'acres': round(float(r.acres), 2), 'score': num(r.s_total), 'nmin': num(r.nmin), 'conf': r.score_conf,
                'tier': r.tier, 'why': r.tier_reason, 'rank': None if pd.isna(r.rank_recommended) else int(r.rank_recommended),
                'zoning': (f'{getattr(r, "zone_class", "") or ""} ({getattr(r, "zoning_status", "")})'
                           if getattr(r, 'zone_class', '') else '')}
               for r in c.itertuples()]
    ls = []
    if listings is not None and len(listings):
        land = listings[(listings['land_signal'] != '') & listings['lat'].notna() & listings['lon'].notna()]
        ls = [{'lat': round(r.lat, 6), 'lon': round(r.lon, 6), 'addr': r.address, 'ptype': r.property_type,
               'price': None if pd.isna(r.price) else int(r.price), 'ev': int(r.vacancy_evidence),
               'score': num(r.s_total), 'url': r.url if isinstance(r.url, str) else ''} for r in land.itertuples()]
    dl = []
    if leads is not None and len(leads):
        for r in leads[leads['lead_tier'] != 'Drop'].itertuples():
            dl.append({'lat': round(r.lat, 6), 'lon': round(r.lon, 6), 'addr': r.SITEADDRES, 'county': r.county,
                       'acres': round(float(r.acres), 2), 'score': num(r.s_total), 'tier': r.lead_tier, 'why': r.lead_reason,
                       'zoning': (f'{getattr(r, "zone_class", "") or ""} ({getattr(r, "zoning_status", "")})'
                                  if getattr(r, 'zone_class', '') else '')})
    pr = []   # only apartment / large buildings are mapped; individual homes are not
    if preservation is not None and len(preservation):
        keep = preservation['suggested_path'].isin(['LIHTC acquisition-rehab: preserve existing rental',
                                                    'Preservation or Land Bank rehab', 'Check: possible LIHTC preservation'])
        for r in preservation[keep].itertuples():
            pr.append({'lat': round(r.lat, 6), 'lon': round(r.lon, 6), 'addr': r.SITEADDRES, 'type': r.building_type,
                       'path': r.suggested_path, 'score': num(r.s_total)})
    html = MAP_HTML.replace('__DATA__', json.dumps({'parcels': parcels, 'listings': ls, 'leads': dl, 'preserve': pr}))
    html = html.replace('__SUBTITLE__', subtitle)
    Path(path).write_text(html, encoding='utf-8')
