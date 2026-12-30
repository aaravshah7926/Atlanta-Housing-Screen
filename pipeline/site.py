"""Build the public website (docs/index.html) from the latest pipeline outputs.

    python -m pipeline.site                 # build docs/ from outputs/
    python -m pipeline.site --qr URL        # also write a QR code for URL (docs/qr.svg and docs/qr.pdf)
    python -m pipeline.site --page-only     # re-render docs/index.html from docs/data/site.json (no data changes)

What is published: recommended public sites (with addresses), vacant tax-delinquent lots and
rental/large buildings to preserve (locations and neighborhood, no addresses unless
[site] show_delinquent_addresses = true), and counts. Never published: owner names, parcel
numbers of private property, or individual homes on delinquent lists (counted only).

Change tracking: docs/data/history.json remembers when each site or lot first appeared, so the
page can show what is new since the previous update and what dropped off the lists.
"""
import argparse
import json
import math
import tomllib
from datetime import date
from pathlib import Path

import pandas as pd

READY = 'Allows multifamily (verify)'
PRESERVE = ('LIHTC acquisition-rehab: preserve existing rental', 'Preservation or Land Bank rehab',
            'Check: possible LIHTC preservation')


def _num(v, nd=1):
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(f) else round(f, nd)


def _title(s):
    s = str(s or '').strip()
    if not s or s.lower() == 'nan':
        return ''
    t = s.title()
    for a, b in ((' Ne', ' NE'), (' Nw', ' NW'), (' Se', ' SE'), (' Sw', ' SW'), ('Mc Donough', 'McDonough')):
        t = t.replace(a, b)
    return t


def _read(path):
    return pd.read_csv(path, dtype={'PARCELID': str}, low_memory=False) if Path(path).exists() else pd.DataFrame()


def collect(out_dir, show_addresses=False):
    out_dir = Path(out_dir)
    c = _read(out_dir / 'candidates_all.csv')
    L = _read(out_dir / 'delinquent_leads.csv')
    P = _read(out_dir / 'delinquent_built_preservation.csv')
    rec = c[c['tier'].isin(['Pass (confirmed)', 'Keep'])].sort_values('rank_recommended') if len(c) else c
    public = [{'id': r.PARCELID, 'kind': 'public', 'addr': _title(r.SITEADDRES), 'nb': str(r.NEIGHBORHO),
               'owner': str(r.owner_type), 'acres': _num(r.acres, 2), 'score': _num(r.s_total),
               'zoning': str(getattr(r, 'zone_class', '') or ''), 'ready': getattr(r, 'zoning_status', '') == READY,
               'need': _num(getattr(r, 'need_pctile', None), 2), 'rank': int(r.rank_recommended),
               'lat': round(r.lat, 6), 'lon': round(r.lon, 6)} for r in rec.itertuples()]
    vac = L[L['lead_tier'] == 'Lead: vacant land'] if len(L) else L
    vacant = [{'id': r.PARCELID, 'kind': 'vacant', 'addr': _title(r.SITEADDRES) if show_addresses else '',
               'nb': str(r.NEIGHBORHO), 'county': str(r.county), 'acres': _num(r.acres, 2), 'score': _num(r.s_total),
               'zoning': str(getattr(r, 'zone_class', '') or ''), 'ready': getattr(r, 'zoning_status', '') == READY,
               'need': _num(getattr(r, 'need_pctile', None), 2), 'lat': round(r.lat, 6), 'lon': round(r.lon, 6)}
              for r in vac.itertuples()]
    pres = P[P['suggested_path'].isin(PRESERVE)] if len(P) else P
    preserve = [{'id': r.PARCELID, 'kind': 'preserve', 'addr': _title(r.SITEADDRES) if show_addresses else '',
                 'nb': str(r.NEIGHBORHO), 'type': str(r.building_type), 'path': str(r.suggested_path),
                 'score': _num(r.s_total), 'lat': round(r.lat, 6), 'lon': round(r.lon, 6)} for r in pres.itertuples()]
    homes = int(P['suggested_path'].str.contains('owner retention', case=False).sum()) if len(P) else 0
    ready = [p for p in public if p['ready']]
    acres_ready = sum(p['acres'] or 0 for p in ready)
    stats = {'public': len(public), 'ready': len(ready), 'ready_acres': round(acres_ready),
             'homes_low': int(round(acres_ready * 20, -2)), 'homes_high': int(round(acres_ready * 40, -2)),
             'vacant': len(vacant), 'vacant_ready': sum(v['ready'] for v in vacant),
             'vacant_acres': round(sum(v['acres'] or 0 for v in vacant)), 'preserve': len(preserve), 'homes_on_lists': homes,
             'single_family_share': round(100 * sum('single-family' in str(s) for s in rec.get('zoning_status', [])) / max(len(rec), 1))}
    return public, vacant, preserve, stats


def track_changes(items, hist_path, today):
    """Record first-seen dates; mark items new since the previous update; list items that dropped off."""
    hist = json.loads(Path(hist_path).read_text()) if Path(hist_path).exists() else {'updates': [], 'first_seen': {}, 'current': {}}
    first_run = not hist['updates']
    prev = {k: set(v) for k, v in hist.get('current', {}).items()}
    for it in items:
        key = f"{it['kind']}:{it['id']}"
        hist['first_seen'].setdefault(key, today)
        it['first_seen'] = hist['first_seen'][key]
        it['new'] = (not first_run) and it['id'] not in prev.get(it['kind'], set())
    gone = {k: len(prev.get(k, set()) - {i['id'] for i in items if i['kind'] == k}) for k in ('public', 'vacant', 'preserve')}
    hist['current'] = {k: sorted({i['id'] for i in items if i['kind'] == k}) for k in ('public', 'vacant', 'preserve')}
    if not hist['updates'] or hist['updates'][-1] != today:
        hist['updates'].append(today)
    Path(hist_path).parent.mkdir(parents=True, exist_ok=True)
    Path(hist_path).write_text(json.dumps(hist, indent=1))
    return first_run, gone, (hist['updates'][-2] if len(hist['updates']) > 1 else None)


def write_downloads(public, vacant, docs):
    d = Path(docs) / 'downloads'
    d.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([{'Rank': p['rank'], 'Address': p['addr'], 'Neighborhood': p['nb'], 'Owner': p['owner'],
                   'Acres': p['acres'], 'SiteLine score': p['score'], 'Zoning': p['zoning'],
                   'Zoned for apartments': 'Yes' if p['ready'] else 'Needs rezoning',
                   'First listed': p['first_seen'], 'Latitude': p['lat'], 'Longitude': p['lon']} for p in public]
                 ).to_csv(d / 'public_sites.csv', index=False)
    v = pd.DataFrame(vacant)
    if len(v):
        g = v.groupby('nb').agg(lots=('id', 'size'), acres=('acres', 'sum'), zoned_for_apartments=('ready', 'sum'))
        g.reset_index().rename(columns={'nb': 'Neighborhood', 'lots': 'Vacant delinquent lots', 'acres': 'Acres',
                                        'zoned_for_apartments': 'Zoned for apartments'}).sort_values(
            'Vacant delinquent lots', ascending=False).round(2).to_csv(d / 'vacant_lots_by_neighborhood.csv', index=False)


def qr(url, docs):
    from reportlab.graphics import renderPDF, renderSVG
    from reportlab.graphics.barcode.qr import QrCodeWidget
    from reportlab.graphics.shapes import Drawing
    w = QrCodeWidget(url)
    x0, y0, x1, y1 = w.getBounds()
    size = 300
    dr = Drawing(size, size, transform=[size / (x1 - x0), 0, 0, size / (y1 - y0), 0, 0])
    dr.add(w)
    renderSVG.drawToFile(dr, str(Path(docs) / 'qr.svg'))
    renderPDF.drawToFile(dr, str(Path(docs) / 'qr.pdf'))


def render(data, sc):
    html = TEMPLATE.replace('__DATA__', json.dumps(data)).replace('__TITLE__', sc['title'])
    html = html.replace('__TEAM__', sc['team'] or 'Department of Data and Decision Sciences, Emory University')
    return html.replace('__REPO__', sc['repo_url'] or '#how')


def _site_cfg(cfg):
    return {'title': 'Where can Atlanta build affordable housing?', 'team': '', 'repo_url': '',
            'show_delinquent_addresses': False, **cfg.get('site', {})}


def page_only(cfg):
    """Re-render the page from the data already published, e.g. after a design fix."""
    sc = _site_cfg(cfg)
    docs = Path(sc.get('docs_dir', 'docs'))
    data = json.loads((docs / 'data' / 'site.json').read_text())
    (docs / 'index.html').write_text(render(data, sc), encoding='utf-8')
    print(f'Re-rendered {docs / "index.html"} (data from {data["updated"]})')


def build(cfg, today=None):
    sc = _site_cfg(cfg)
    docs = Path(sc.get('docs_dir', 'docs'))
    docs.mkdir(parents=True, exist_ok=True)
    today = today or date.today().isoformat()
    public, vacant, preserve, stats = collect(cfg['paths']['outputs'], sc['show_delinquent_addresses'])
    first_run, gone, prev_update = track_changes(public + vacant + preserve, docs / 'data' / 'history.json', today)
    write_downloads(public, vacant, docs)
    data = {'updated': today, 'previous_update': prev_update, 'first_run': first_run, 'gone': gone, 'stats': stats,
            'public': public, 'vacant': vacant, 'preserve': preserve,
            'show_addresses': bool(sc['show_delinquent_addresses'])}
    (docs / 'data').mkdir(exist_ok=True)
    (docs / 'data' / 'site.json').write_text(json.dumps(data))
    (docs / 'index.html').write_text(render(data, sc), encoding='utf-8')
    (docs / '.nojekyll').write_text('')
    n_new = sum(i['new'] for i in public + vacant + preserve)
    print(f'Website -> {docs / "index.html"}: {stats["public"]} public sites, {stats["vacant"]} vacant lots, '
          f'{stats["preserve"]} buildings to preserve, {n_new} new since the last update')
    return data


TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<title>__TITLE__</title>
<meta name="description" content="A monthly-updated screen of public land and tax-delinquent lots in Atlanta for affordable housing.">
<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Public+Sans:wght@400;500;600;800&display=swap" rel="stylesheet">
<link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/leaflet/1.9.4/leaflet.min.css">
<script src="https://cdnjs.cloudflare.com/ajax/libs/leaflet/1.9.4/leaflet.min.js"></script>
<style>
:root{--paper:#F6F8F7;--ink:#17283A;--muted:#55636F;--rule:#D3DBDF;--panel:#FFFFFF;--focus:#2563EB;
  --green:#2E7D4F;--amber:#C98B1A;--purple:#6A3D9A;--teal:#0B7285;--new:#C2185B;color-scheme:light}
@media (prefers-color-scheme:dark){:root{--paper:#10191F;--ink:#E6EDF0;--muted:#9BAAB3;--rule:#2A3A44;--panel:#16232B;
  --green:#4CAF78;--amber:#E0A93A;--purple:#A47FD3;--teal:#3FB0C2;--new:#F06292;color-scheme:dark}}
*{box-sizing:border-box}
html{font-family:'Public Sans',system-ui,-apple-system,'Segoe UI',Roboto,sans-serif;background:var(--paper);color:var(--ink)}
body{margin:0;padding:env(safe-area-inset-top) 0 env(safe-area-inset-bottom);line-height:1.5;font-size:17px}
a{color:inherit;text-underline-offset:3px}
:focus-visible{outline:3px solid var(--focus);outline-offset:2px}
header{padding:28px clamp(16px,4vw,48px) 18px;max-width:1440px;margin:0 auto}
h1{font-size:clamp(30px,4.2vw,52px);line-height:1.05;font-weight:800;letter-spacing:-0.02em;margin:0 0 14px;max-width:20ch}
.status{font-size:clamp(17px,1.6vw,21px);max-width:62ch;margin:0;color:var(--ink)}
.status b{font-weight:800}
.updated{color:var(--muted);font-size:15px;margin-top:8px}
main{max-width:1440px;margin:0 auto;padding:0 clamp(16px,4vw,48px) 48px}
.stage{display:grid;grid-template-columns:minmax(0,1fr) 340px;gap:0;border:1px solid var(--rule);border-radius:6px;overflow:hidden;background:var(--panel)}
#map{height:min(72vh,720px);min-height:420px}
aside{border-left:1px solid var(--rule);display:flex;flex-direction:column;max-height:min(72vh,720px);min-height:420px}
.key{padding:16px 18px;border-bottom:1px solid var(--rule)}
.key label{display:flex;align-items:center;gap:10px;font-size:15px;padding:3px 0;cursor:pointer}
.key input{accent-color:var(--ink);width:16px;height:16px}
.sw{width:12px;height:12px;border-radius:50%;flex:none}
.sw.sq{border-radius:2px}
.count{margin-left:auto;color:var(--muted);font-variant-numeric:tabular-nums}
.changes{padding:16px 18px;overflow:auto;flex:1}
.changes h2{font-size:17px;margin:0 0 4px}
.changes p{margin:0 0 10px;color:var(--muted);font-size:15px}
.changes ol{list-style:none;margin:0;padding:0}
.changes li button{all:unset;display:block;width:100%;padding:8px 0;border-top:1px solid var(--rule);cursor:pointer;font-size:15px}
.changes li button:focus-visible{outline:3px solid var(--focus)}
.changes li small{display:block;color:var(--muted)}
.tag{display:inline-block;font-size:12px;font-weight:600;color:var(--new);border:1px solid var(--new);border-radius:3px;padding:0 5px;margin-left:6px}
section{max-width:72ch;margin:44px 0 0}
section h2{font-size:24px;line-height:1.2;margin:0 0 10px;font-weight:800}
section p{margin:0 0 12px}
.figs{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:28px;max-width:1100px;margin-top:44px}
.figs div{border-top:4px solid var(--c);padding-top:10px}
.figs strong{display:block;font-size:34px;line-height:1.1;font-weight:800;font-variant-numeric:tabular-nums}
.figs span{color:var(--muted);font-size:15px}
footer{max-width:1440px;margin:0 auto;padding:24px clamp(16px,4vw,48px) 40px;color:var(--muted);font-size:14px;border-top:1px solid var(--rule)}
.leaflet-popup-content{font-family:'Public Sans',system-ui,sans-serif;font-size:14px;line-height:1.45}
@media (prefers-color-scheme:dark){.streets-tiles{filter:invert(1) hue-rotate(180deg) brightness(.85) contrast(.9)}}
@media (max-width:900px){.stage{grid-template-columns:1fr}aside{border-left:0;border-top:1px solid var(--rule);max-height:none}
  #map{height:60vh}.figs{grid-template-columns:1fr}}
@media (prefers-reduced-motion:reduce){*{scroll-behavior:auto!important}}
</style>
</head>
<body>
<header>
  <h1>__TITLE__</h1>
  <p class="status" id="status"></p>
  <p class="updated" id="updated"></p>
</header>
<main>
  <div class="stage">
    <div id="map" role="region" aria-label="Map of sites"></div>
    <aside>
      <div class="key" id="key"></div>
      <div class="changes" id="changes"></div>
    </aside>
  </div>

  <div class="figs" id="figs"></div>

  <section id="findings">
    <h2>What the data shows</h2>
    <div id="findings-text"></div>
  </section>

  <section id="downloads">
    <h2>Download the lists</h2>
    <p><a href="downloads/public_sites.csv" download>Public sites (spreadsheet)</a>: every recommended public site with its address, owner, size, zoning and score.</p>
    <p><a href="downloads/vacant_lots_by_neighborhood.csv" download>Vacant delinquent lots by neighborhood (spreadsheet)</a>: counts and acreage. Lot-level details are shared with partner organizations on request.</p>
  </section>

  <section id="how">
    <h2>How this works</h2>
    <p>Every day, an automated check looks for new Fulton County Sheriff tax-sale lists and a new DeKalb County delinquent-tax list. When either changes, the screen reruns on all 171,029 City of Atlanta tax parcels and this page is rebuilt.</p>
    <p>Public land is kept when it is publicly owned, has no housing units or building value on the tax record, is at least a quarter acre with a buildable shape, is outside mapped parks, and shows no building in City or DeKalb County building outlines. Tax-delinquent lots go through the same checks. Each site is scored with the SiteLine LIHTC tool and compared with City zoning and Census renter cost burden.</p>
    <p>These are screening leads, not confirmed sites. Check ownership, zoning and availability with the City, County or Land Bank before acting. Housing estimates assume 20 to 40 homes per acre and are for planning only.</p>
    <p>Privacy: owner names are never shown. Homes on delinquent lists are counted but not mapped or listed, because the right response there is helping owners stay, not acquisition.</p>
    <p>Data: City of Atlanta tax parcels, zoning and building outlines; DeKalb County building outlines; Atlanta Regional Commission and City park maps; Fulton County Sheriff tax-sale lists; DeKalb County delinquent-tax list; U.S. Census ACS 2023; SiteLine LIHTC scores. <a href="__REPO__">Code and method</a> are open source.</p>
  </section>
</main>
<footer>__TEAM__</footer>
<script>
const D = __DATA__;
const css = n => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
const fmt = n => Number(n).toLocaleString('en-US');
const day = s => s ? new Date(s + 'T12:00:00').toLocaleDateString('en-US', {month: 'long', day: 'numeric', year: 'numeric'}) : '';
const esc = s => String(s ?? '').replace(/[&<>"]/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;'}[c]));
const S = D.stats;
const nNew = [...D.public, ...D.vacant, ...D.preserve].filter(i => i.new).length;

document.getElementById('status').innerHTML =
  `<b>${fmt(S.ready)} public sites</b> are zoned for apartments right now, room for roughly ${fmt(S.homes_low)} to ${fmt(S.homes_high)} homes. ` +
  `<b>${fmt(S.vacant)} tax-delinquent lots</b> are vacant, and ${fmt(S.preserve)} delinquent rentals or large buildings could be preserved.` +
  (D.first_run ? '' : ` ${nNew ? `<b>${fmt(nNew)} new</b> since the last update.` : 'Nothing new since the last update.'}`);
document.getElementById('updated').textContent = `Updated ${day(D.updated)}` + (D.previous_update ? `. Previous update ${day(D.previous_update)}.` : '.');

const figs = [
  ['--green', S.ready, `public sites zoned for apartments (${fmt(S.ready_acres)} acres)`],
  ['--amber', S.public - S.ready, `public sites that would need rezoning, ${S.single_family_share}% of all recommended sites are zoned single-family`],
  ['--teal', S.homes_on_lists, 'homes on delinquent lists, where tax relief and legal help can keep owners in place'],
];
document.getElementById('figs').innerHTML = figs.map(([c, n, t]) => `<div style="--c:var(${c})"><strong>${fmt(n)}</strong><span>${t}</span></div>`).join('');

document.getElementById('findings-text').innerHTML = `
  <p>Zoning, not land, is the main barrier. Of ${fmt(S.public)} recommended public sites, ${S.single_family_share}% are zoned single-family; only ${fmt(S.ready)} allow apartments today.</p>
  <p>Tax records overstate vacant land. Many public parcels with no building value turn out to be parks or already built, so every site here has been checked against park maps and building outlines.</p>
  <p>Tax-delinquent property is mostly people's homes. ${fmt(S.homes_on_lists)} delinquent parcels in Atlanta are homes; only ${fmt(S.vacant)} are vacant lots (${fmt(S.vacant_acres)} acres), and ${fmt(S.vacant_ready)} of those allow apartments.</p>`;

// ---------------- map
const dark = matchMedia('(prefers-color-scheme: dark)').matches;
const map = L.map('map', {scrollWheelZoom: false}).setView([33.755, -84.41], 12);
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
L.control.layers(bases, null, {position: 'topright', collapsed: true}).addTo(map);
const layers = {
  ready:   {label: 'Public site, zoned for apartments', color: css('--green'), items: D.public.filter(p => p.ready)},
  rezone:  {label: 'Public site, needs rezoning', color: css('--amber'), items: D.public.filter(p => !p.ready)},
  vacant:  {label: 'Vacant tax-delinquent lot', color: css('--purple'), items: D.vacant},
  preserve:{label: 'Delinquent building to preserve', color: css('--teal'), items: D.preserve, square: true},
};
const markers = {};
function popup(i) {
  const where = i.addr ? `<b>${esc(i.addr)}</b><br>${esc(i.nb)}` : `<b>${esc(i.nb)}</b>`;
  const sat = `https://www.google.com/maps/@${i.lat},${i.lon},19z/data=!3m1!1e3`;
  if (i.kind === 'preserve') return `${where}<br>${esc(i.type)}<br>${esc(i.path)}`;
  const who = i.kind === 'public' ? esc(i.owner) : `Tax-delinquent lot, ${esc(i.county)} County`;
  return `${where}<br>${who}<br>${i.acres ?? '?'} acres, SiteLine score ${i.score ?? 'n/a'}<br>Zoning ${esc(i.zoning || 'unknown')}` +
    (i.ready ? ' (allows apartments)' : ' (needs rezoning)') + `<br>First listed ${day(i.first_seen)}` +
    `<br><a href="${sat}" target="_blank" rel="noopener">Satellite view</a>`;
}
for (const [k, g] of Object.entries(layers)) {
  g.group = L.layerGroup().addTo(map);
  for (const i of g.items) {
    const r = i.kind === 'public' ? 5 + Math.min(i.acres || 0, 6) : 6;
    const m = L.circleMarker([i.lat, i.lon], {radius: r, color: i.new ? css('--new') : g.color, weight: i.new ? 3 : 1,
      fillColor: g.color, fillOpacity: 0.8}).bindPopup(popup(i)).addTo(g.group);
    markers[i.kind + i.id] = m;
  }
}
document.getElementById('key').innerHTML = Object.entries(layers).map(([k, g]) =>
  `<label><input type="checkbox" checked data-k="${k}"><span class="sw${g.square ? ' sq' : ''}" style="background:${g.color}"></span>${g.label}<span class="count">${fmt(g.items.length)}</span></label>`).join('');
document.querySelectorAll('#key input').forEach(cb => cb.addEventListener('change', e => {
  const g = layers[e.target.dataset.k].group; e.target.checked ? g.addTo(map) : map.removeLayer(g); }));

// ---------------- changes panel
const ch = document.getElementById('changes');
const all = [...D.public, ...D.vacant, ...D.preserve];
const fresh = all.filter(i => i.new);
const gone = Object.values(D.gone || {}).reduce((a, b) => a + b, 0);
const name = i => i.addr || `${i.kind === 'vacant' ? 'Vacant lot' : 'Building'} in ${i.nb}`;
const what = i => i.kind === 'public' ? `${esc(i.owner)}, ${i.acres} acres` : i.kind === 'vacant' ? `Delinquent lot, ${i.acres} acres` : esc(i.type);
let list, head, note;
if (D.first_run) {
  head = 'Top public sites';
  note = 'This is the first update. Later updates will list what is new here.';
  list = D.public.filter(p => p.ready).slice(0, 12);
} else if (fresh.length) {
  head = `New since ${day(D.previous_update)}`;
  note = gone ? `${fmt(gone)} earlier listings are no longer on the county lists.` : 'New listings are outlined on the map.';
  list = fresh;
} else {
  head = 'No new listings';
  note = `Nothing new since ${day(D.previous_update)}.` + (gone ? ` ${fmt(gone)} listings dropped off the county lists.` : '') + ' Top public sites:';
  list = D.public.filter(p => p.ready).slice(0, 12);
}
ch.innerHTML = `<h2>${head}</h2><p>${note}</p><ol>` + list.map((i, n) =>
  `<li><button data-n="${n}">${esc(name(i))}${i.new ? '<span class="tag">New</span>' : ''}<small>${what(i)}</small></button></li>`).join('') + '</ol>';
ch.querySelectorAll('button').forEach(b => b.addEventListener('click', () => {
  const i = list[+b.dataset.n]; map.flyTo([i.lat, i.lon], 17, {duration: matchMedia('(prefers-reduced-motion: reduce)').matches ? 0 : 0.8});
  const m = markers[i.kind + i.id]; if (m) setTimeout(() => m.openPopup(), 400); }));
</script>
</body>
</html>
"""


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default='config.toml')
    ap.add_argument('--qr', help='write docs/qr.svg and docs/qr.pdf pointing at this URL')
    ap.add_argument('--page-only', action='store_true', help='re-render the page from published data only')
    a = ap.parse_args()
    with open(a.config, 'rb') as fh:
        cfg = tomllib.load(fh)
    if a.page_only:
        page_only(cfg)
        raise SystemExit
    build(cfg)
    if a.qr:
        qr(a.qr, cfg.get('site', {}).get('docs_dir', 'docs'))
        print('QR code -> docs/qr.svg, docs/qr.pdf')
