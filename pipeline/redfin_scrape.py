"""Collect Redfin listings for the searches in config.toml [redfin_scrape] with a real browser.

    python3 -m pip install -r requirements-scrape.txt
    python3 -m playwright install chromium
    python3 -m pipeline.redfin_scrape

A Chromium window opens and loads each search URL. The script reads the listing data the page
itself loads (Redfin's map/list data), steps through result pages slowly, and saves one CSV per
search in data/raw/redfin/, which run_pipeline.py then reads. If the page data can't be found,
it falls back to the structured listing data (JSON-LD) embedded in each results page.

Pacing: one request every `delay_seconds` (plus a random extra second or two), at most
`max_pages` pages per search, and it stops if Redfin returns an error. If a verification page
appears, complete it in the browser window and press Return in Terminal.

Whether to run this is your decision: check Redfin's terms of use and your course's rules.
Keep the CSVs private (they are git-ignored) and don't republish the listing data.
"""
import json
import random
import re
import sys
import time
import tomllib
from datetime import date
from pathlib import Path
from urllib.parse import parse_qs, urlencode, urlparse, urlunparse

import pandas as pd

COLS = ['ADDRESS', 'CITY', 'STATE OR PROVINCE', 'ZIP OR POSTAL CODE', 'PRICE', 'PROPERTY TYPE', 'STATUS',
        'LOT SIZE', 'BEDS', 'SQUARE FEET', 'YEAR BUILT', 'DAYS ON MARKET', 'LATITUDE', 'LONGITUDE', 'URL',
        'MLS#', 'SOURCE']


def _v(x):
    """Redfin wraps many fields as {"value": ...}; unwrap them."""
    while isinstance(x, dict) and 'value' in x:
        x = x['value']
    return x


def parse_gis_text(text):
    """Parse the JSON behind Redfin's map/list (it starts with '{}&&')."""
    t = text.strip()
    if t.startswith('{}&&'):
        t = t[4:]
    js = json.loads(t)
    payload = js.get('payload') if isinstance(js.get('payload'), dict) else js
    homes = payload.get('homes') or []
    rows = []
    for h in homes:
        h = h.get('homeData', h) if isinstance(h, dict) else {}
        ll = _v(h.get('latLong')) or {}
        url = h.get('url') or ''
        addr = _v(h.get('streetLine')) or _v(h.get('address'))
        if isinstance(addr, dict):
            addr = addr.get('streetAddress') or addr.get('streetLine')
        rows.append({
            'ADDRESS': addr, 'CITY': h.get('city'), 'STATE OR PROVINCE': h.get('state'),
            'ZIP OR POSTAL CODE': h.get('zip') or h.get('postalCode'), 'PRICE': _v(h.get('price')),
            'PROPERTY TYPE': h.get('propertyType'), 'STATUS': h.get('mlsStatus') or _v(h.get('listingType')),
            'LOT SIZE': _v(h.get('lotSize')), 'BEDS': h.get('beds'), 'SQUARE FEET': _v(h.get('sqFt')),
            'YEAR BUILT': _v(h.get('yearBuilt')), 'DAYS ON MARKET': _v(h.get('dom')),
            'LATITUDE': ll.get('latitude') if isinstance(ll, dict) else None,
            'LONGITUDE': ll.get('longitude') if isinstance(ll, dict) else None,
            'URL': 'https://www.redfin.com' + url if str(url).startswith('/') else url,
            'MLS#': _v(h.get('mlsId')), 'SOURCE': 'page data'})
    return rows


def parse_jsonld(blobs):
    """Pull address, price, coordinates and URL from schema.org JSON-LD blocks on a results page."""
    rows = []

    def walk(o):
        if isinstance(o, list):
            for i in o:
                walk(i)
            return
        if not isinstance(o, dict):
            return
        addr = o.get('address')
        if isinstance(addr, dict) and addr.get('streetAddress'):
            geo = o.get('geo') if isinstance(o.get('geo'), dict) else {}
            offers = o.get('offers') or {}
            if isinstance(offers, list):
                offers = offers[0] if offers else {}
            rows.append({'ADDRESS': addr.get('streetAddress'), 'CITY': addr.get('addressLocality'),
                         'STATE OR PROVINCE': addr.get('addressRegion'), 'ZIP OR POSTAL CODE': addr.get('postalCode'),
                         'PRICE': offers.get('price') if isinstance(offers, dict) else None,
                         'LATITUDE': geo.get('latitude'), 'LONGITUDE': geo.get('longitude'),
                         'URL': o.get('url'), 'SOURCE': 'json-ld'})
            return
        for val in o.values():
            if isinstance(val, (dict, list)):
                walk(val)

    for b in blobs:
        try:
            walk(json.loads(b))
        except (json.JSONDecodeError, TypeError):
            continue
    return rows


def _with_page(url, n):
    """Set page_number=n on a Redfin data URL."""
    u = urlparse(url)
    q = {k: v[-1] for k, v in parse_qs(u.query).items()}
    q['page_number'] = str(n)
    return urlunparse(u._replace(query=urlencode(q)))


def _blocked(page):
    text = (page.title() + ' ' + page.content()[:5000]).lower()
    return any(w in text for w in ('captcha', 'are you a robot', 'verify you are human', 'access denied'))


def _pause(sc):
    time.sleep(sc['delay_seconds'] + random.uniform(0.5, 2.0))


def _check(page, sc):
    if _blocked(page):
        if sc.get('headless'):
            raise RuntimeError('Redfin showed a verification page. Set headless = false and run again.')
        input('A verification page appeared in the browser. Complete it there, then press Return here... ')


def scrape_search(ctx, page, search, sc, raw_dir):
    rows, seen = [], set()

    def add(new):
        k = 0
        for r in new:
            key = (str(r.get('ADDRESS')).upper(), str(r.get('ZIP OR POSTAL CODE')))
            if r.get('ADDRESS') and key not in seen:
                seen.add(key); rows.append(r); k += 1
        return k

    data_url = None
    try:
        with page.expect_response(lambda r: '/stingray/api/gis' in r.url and 'csv' not in r.url, timeout=45000) as info:
            page.goto(search, wait_until='domcontentloaded')
        resp = info.value
        data_url = resp.url
        body = resp.text()
        (raw_dir / 'page_1.json').write_text(body)
        print(f'  page 1: {add(parse_gis_text(body))} listings')
    except Exception as e:      # no data call seen; fall back to JSON-LD on each page
        print(f'  page data not found ({type(e).__name__}); using the structured data on each results page')
    _check(page, sc)

    if data_url:
        for n in range(2, sc['max_pages'] + 1):
            _pause(sc)
            r = ctx.request.get(_with_page(data_url, n), headers={'referer': search})
            if r.status != 200:
                print(f'  stopped at page {n}: HTTP {r.status}')
                break
            body = r.text()
            (raw_dir / f'page_{n}.json').write_text(body)
            k = add(parse_gis_text(body))
            print(f'  page {n}: {k} new listings')
            if k == 0:
                break
    else:
        for n in range(1, sc['max_pages'] + 1):
            if n > 1:
                _pause(sc)
                page.goto(search.rstrip('/') + f'/page-{n}', wait_until='domcontentloaded')
                _check(page, sc)
            page.wait_for_timeout(2500)
            blobs = page.eval_on_selector_all('script[type="application/ld+json"]', 'els => els.map(e => e.textContent)')
            (raw_dir / f'page_{n}_jsonld.json').write_text(json.dumps(blobs))
            k = add(parse_jsonld(blobs))
            print(f'  page {n}: {k} new listings')
            if k == 0:
                break
    return rows


def run(cfg):
    from playwright.sync_api import sync_playwright
    sc = cfg['redfin_scrape']
    out_dir = Path(cfg['paths']['redfin_dir'])
    out_dir.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=sc.get('headless', False))
        ctx = browser.new_context(locale='en-US', viewport={'width': 1280, 'height': 900})
        page = ctx.new_page()
        for i, search in enumerate(sc['search_urls'], 1):
            print(f'== Search {i}/{len(sc["search_urls"])}: {search}')
            slug = re.sub(r'[^a-z0-9]+', '_', urlparse(search).path.lower()).strip('_')[-60:]
            raw_dir = Path(cfg['paths']['interim']) / 'redfin_raw' / slug
            raw_dir.mkdir(parents=True, exist_ok=True)
            rows = scrape_search(ctx, page, search, sc, raw_dir)
            if not rows:
                print('  no listings captured. Send the files in', raw_dir, 'to get the parser adjusted.')
                continue
            df = pd.DataFrame(rows).reindex(columns=COLS)
            if 'property-type=land' in search.lower():
                df['PROPERTY TYPE CODE'] = df['PROPERTY TYPE']
                df['PROPERTY TYPE'] = 'Land (from a Land-filtered search)'
            out = out_dir / f'redfin_scraped_{slug}_{date.today().isoformat()}.csv'
            df.to_csv(out, index=False)
            print(f'  saved {len(df)} listings ({df["LATITUDE"].notna().sum()} with coordinates) -> {out}')
            if i < len(sc['search_urls']):
                _pause(sc)
        browser.close()
    print('Done. Now run: python3 run_pipeline.py')


if __name__ == '__main__':
    with open(sys.argv[1] if len(sys.argv) > 1 else 'config.toml', 'rb') as fh:
        run(tomllib.load(fh))
