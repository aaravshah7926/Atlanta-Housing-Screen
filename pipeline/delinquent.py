"""Tax-delinquent land as a second source of sites.

Lists used:
  * DeKalb County delinquent-tax list (PDF in data/raw/dekalb/, parsed by dekalb.py)
  * Fulton County Sheriff's monthly tax-sale lists (PDFs saved in data/raw/fulton/)
Each listed parcel number is matched to the City of Atlanta parcel file (parcel numbers are compared
after removing spaces and dashes, e.g. "14F-0042-LL-053-5" = "14F0042  LL0535"). Matched parcels go
through the same size, shape, park, zoning, need and SiteLine checks as public land.

Vacancy: Fulton parcels in the City file carry units and building value, so "no building on the tax
record" can be checked. DeKalb parcels in the City file have no building data, so they are labeled
"check for a building" unless mapped building footprints show the parcel is empty.

Owner names are never written to outputs. Delinquency can reflect hardship; parcels are research
leads for Land Bank and tax-sale channels, not targets for contacting owners.
"""
import io
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from . import dekalb

FULTON_PID = re.compile(r'\b(\d{2}[A-Z]?)\s*-?\s*(\d{4})\s*-?\s*(LL|\d{4})\s*-?\s*(\d{3})\s*-?\s*(\d)\b')
LOCATED = re.compile(r'(?:LOCATED ON|KNOWN AS|PROPERTY ADDRESS:?)\s+([0-9A-Z .\'-]{3,60}?)(?:,|\.|;|\n| FULTON| ATLANTA|$)')


def norm_pid(s):
    return re.sub(r'[^0-9A-Z]', '', str(s).upper())


def parse_fulton_text(text, source='', page=None):
    """Find each parcel number in an ad and read the amount and street from the text that follows it."""
    up = text.upper()
    hits = list(FULTON_PID.finditer(up))
    rows = []
    for k, m in enumerate(hits):
        end = hits[k + 1].start() if k + 1 < len(hits) else min(len(up), m.end() + 1500)
        start = max(0, m.start() - 600) if k == 0 else max(hits[k - 1].end(), m.start() - 600)
        after, before = up[m.end():end], up[start:m.start()]

        def first(pattern, *texts):
            for t in texts:
                hit = re.search(pattern, t)
                if hit:
                    return hit
            return None
        amt = first(r'AMOUNT DUE:?\s*\$?\s*([\d,]+\.\d{2})', after, before) or first(r'\$\s*([\d,]+\.\d{2})', after, before)
        clean = [dekalb.AMOUNT.sub(' ', FULTON_PID.sub(' ', t)) for t in (after, before)]
        loc = first(LOCATED.pattern, *clean)
        addr = first(dekalb.ADDR.pattern, *clean)
        rows.append({'county': 'Fulton', 'source': source, 'page': page, 'parcel_id': '-'.join(m.groups()),
                     'amount_due': float(amt.group(1).replace(',', '')) if amt else np.nan,
                     'address_guess': (f'{addr.group(1)} {addr.group(2)}' if addr else (loc.group(1).strip() if loc else ''))})
    return rows


OCR_HELP = ('  This list is a scanned image, so its text has to be recognized (OCR). On a Mac run:\n'
            '      python3 -m pip install -r requirements-mac-ocr.txt\n'
            '  and run the pipeline again. Or open the PDF in Preview, select all text, copy it into a\n'
            '  plain-text .txt file saved in data/raw/fulton, and run again.')


def _fix_ocr(text):
    """Common OCR slips inside numbers: O->0, l/I->1 between digits."""
    text = re.sub(r'(?<=\d)[Oo](?=[\d-])|(?<=[\d-])[Oo](?=\d)', '0', text)
    return re.sub(r'(?<=\d)[lI|](?=[\d-])|(?<=[\d-])[lI|](?=\d)', '1', text)


def ocr_page_mac(pdf_path, page_index, scale=3.0):
    """Recognize text on one PDF page with macOS's built-in Vision framework (pyobjc). Returns text or None."""
    if sys.platform != 'darwin':
        return None
    try:
        import pypdfium2
        import Vision
        from Foundation import NSData
    except ImportError:
        return None
    img = pypdfium2.PdfDocument(str(pdf_path))[page_index].render(scale=scale).to_pil()
    buf = io.BytesIO()
    img.save(buf, format='PNG')
    raw = buf.getvalue()
    handler = Vision.VNImageRequestHandler.alloc().initWithData_options_(NSData.dataWithBytes_length_(raw, len(raw)), None)
    req = Vision.VNRecognizeTextRequest.alloc().init()
    req.setRecognitionLevel_(Vision.VNRequestTextRecognitionLevelAccurate)
    req.setUsesLanguageCorrection_(False)
    handler.performRequests_error_([req], None)
    boxes = []
    for obs in req.results() or []:
        cand = obs.topCandidates_(1)
        if cand:
            bb = obs.boundingBox()
            boxes.append((bb.origin.x, bb.origin.y, str(cand[0].string())))
    return order_ocr_lines(boxes)


def order_ocr_lines(boxes):
    """Put recognized lines in reading order, handling one- or two-column pages (y is measured from the bottom)."""
    if not boxes:
        return ''
    xs = [b[0] for b in boxes]
    two_cols = sum(x >= 0.5 for x in xs) > 0.25 * len(xs) and sum(x < 0.4 for x in xs) > 0.25 * len(xs)
    key = (lambda b: (b[0] >= 0.5, -b[1], b[0])) if two_cols else (lambda b: (-b[1], b[0]))
    return '\n'.join(b[2] for b in sorted(boxes, key=key))


def parse_fulton_pdfs(folder, ocr=ocr_page_mac):
    """Parse Fulton tax-sale lists: text PDFs directly, scanned PDFs with OCR, and any .txt files."""
    folder = Path(folder)
    files = sorted(folder.glob('*.pdf')) + sorted(folder.glob('*.txt'))
    cache, stamp = folder / '_parsed_cache.csv', folder / '_parsed_cache.sha'
    digest = dekalb.files_digest(files) if files else ''
    if cache.exists() and stamp.exists() and stamp.read_text().strip() == digest:
        return pd.read_csv(cache, dtype={'parcel_id': str})
    import pdfplumber
    rows, warned = [], False
    for f in files:
        if f.suffix.lower() == '.txt':
            rows += parse_fulton_text(_fix_ocr(f.read_text(errors='ignore')), f.name, None)
            continue
        n_ocr = 0
        with pdfplumber.open(f) as doc:
            for pno, page in enumerate(doc.pages, 1):
                text = page.extract_text() or ''
                if len(text.strip()) < 30:
                    t = ocr(f, pno - 1)
                    if t is None:
                        if not warned:
                            print(OCR_HELP)
                            warned = True
                        break
                    text, n_ocr = _fix_ocr(t), n_ocr + 1
                rows += parse_fulton_text(text, f.name, pno)
        print(f'  {f.name}: {sum(r["source"] == f.name for r in rows)} parcels found'
              + (f' (text recognized on {n_ocr} scanned pages)' if n_ocr else ''), flush=True)
    d = pd.DataFrame(rows, columns=['county', 'source', 'page', 'parcel_id', 'amount_due', 'address_guess'])
    d = d.drop_duplicates(subset=['parcel_id']).reset_index(drop=True)
    if files and not warned:
        d.to_csv(cache, index=False)
        stamp.write_text(digest)
    return d


def match(df, lists):
    """Rows of the parcel file whose parcel number appears on a delinquent list."""
    if lists.empty:
        return lists.assign(parcel_row=pd.Series(dtype=int))
    index = {}
    for i, p in enumerate(df['PARCELID'].fillna('').to_numpy()):
        if p:
            index.setdefault(norm_pid(p), i)
    lists = lists.copy()
    lists['parcel_row'] = [index.get(norm_pid(p), -1) for p in lists['parcel_id']]
    return lists


def vacancy_from_tax_record(r):
    if r['county'] == 'DeKalb' or (pd.isna(r['LIVUNITS']) and pd.isna(r['IMPR_APPR'])):
        return 'Unknown (no building data for this parcel)'
    if (r['LIVUNITS'] or 0) > 0 or (r['IMPR_APPR'] or 0) > 0:
        return 'Has a building on the tax record'
    return 'No building on the tax record'


def build_leads(df, lists, dcfg):
    """Matched, unbuilt-looking delinquent parcels that pass size, shape and score checks."""
    m = match(df, lists)
    m = m[m['parcel_row'] >= 0]
    rows = df.iloc[m['parcel_row'].to_numpy()].copy()
    for col in ('county', 'amount_due', 'source'):
        rows[col] = m[col].to_numpy()
    rows['list_parcel_id'] = m['parcel_id'].to_numpy()
    rows['vacancy_tax_record'] = [vacancy_from_tax_record(r) for _, r in rows.iterrows()]
    rows = rows[~rows.index.duplicated()]
    built = rows[rows['vacancy_tax_record'] == 'Has a building on the tax record'].copy()
    counts = {'matched': len(rows), 'with_building': len(built)}
    keep = ((rows['vacancy_tax_record'] != 'Has a building on the tax record') & (rows['acres'] >= dcfg['min_acres'])
            & (rows['compact'] >= dcfg['min_compactness']) & rows['s_total'].notna())
    rows = rows[keep]
    counts['size_and_score_ok'] = len(rows)
    return rows, counts, built


def assign_lead_tiers(L, tcfg):
    has_bldg = 'bldg_cover' in L and L['bldg_cover'].notna().any()
    tiers, reasons = [], []
    for _, r in L.iterrows():
        drop, check, pos = [], [], []
        if r.get('in_park') == True:  # noqa: E712
            drop.append(f'Inside a mapped park or greenspace ({r.get("park_name") or "unnamed"})')
        if r['w_eq'] < tcfg['min_width_ft']:
            drop.append(f'Too narrow to build (about {r["w_eq"]:.0f} ft wide)')
        if r['hard_flag']:
            drop.append('Rear lot or park/water/rail/right-of-way keyword in address')
        cover = r.get('bldg_cover') if has_bldg else np.nan
        if pd.notna(cover) and cover >= tcfg['max_building_cover']:
            drop.append(f'Mapped building footprints cover {cover:.0%} of the parcel')
        if r['vacancy_tax_record'].startswith('Unknown'):
            if pd.notna(cover) and cover < tcfg['soft_building_cover']:
                pos.append('No building in county footprint data')
            elif not (pd.notna(cover) and cover >= tcfg['soft_building_cover']):
                check.append('No building data for this parcel: check for a building')
        elif r['vacancy_tax_record'] == 'No building on the tax record':
            pos.append('No building on the tax record')
        if pd.notna(cover) and tcfg['soft_building_cover'] <= cover < tcfg['max_building_cover']:
            check.append(f'Mapped building footprints cover {cover:.0%} of the parcel')
        if r['homes_400ft'] < tcfg['min_homes_400ft']:
            check.append(f'Few homes nearby ({int(r["homes_400ft"])} within 400 ft)')
        if drop:
            tiers.append('Drop'); reasons.append('; '.join(drop))
        elif check:
            tiers.append('Lead: check first'); reasons.append('; '.join(check + pos))
        else:
            tiers.append('Lead: vacant land'); reasons.append('; '.join(pos))
    L['lead_tier'], L['lead_reason'] = tiers, reasons
    return L


# ---------------------------------------------------------------- preservation track
PATHS = {
    'apartments': ('Apartment building (5+ units)', 'LIHTC acquisition-rehab: preserve existing rental'),
    'small_rental': ('Small multi-unit (2-4 units)', 'Preservation or Land Bank rehab'),
    'house': ('Single-family home', 'Owner retention: tax relief and legal help (not acquisition)'),
    'nonres': ('Building with no housing units', 'Check current use'),
    'large_bldg': ('Large building (likely apartments or commercial)', 'Check: possible LIHTC preservation'),
    'house_sized': ('House-sized building', 'Likely a home: owner retention (not acquisition)'),
}


def classify_built(r, large_ft2):
    """Building type from units on the tax record (Fulton) or, without that, from mapped footprints."""
    units = r.get('LIVUNITS')
    if r.get('built_evidence') == 'tax record' and pd.notna(units):
        if units >= 5:
            return PATHS['apartments']
        if units >= 2:
            return PATHS['small_rental']
        if units == 1:
            return PATHS['house']
        return PATHS['nonres']
    big = r.get('bldg_max_ft2')
    if pd.notna(big) and (big >= large_ft2 or (r.get('bldg_count') or 0) >= 4):
        return PATHS['large_bldg']
    return PATHS['house_sized']


def preservation(built_tax, leads, pcfg):
    """Delinquent parcels that already have buildings: sorted into preservation vs. owner-retention paths.

    built_tax: parcels with a building on the tax record (Fulton). leads: screened leads; those dropped
    because mapped footprints cover them are added (mostly DeKalb, which has no tax-record building data).
    """
    parts = []
    if built_tax is not None and len(built_tax):
        parts.append(built_tax.assign(built_evidence='tax record'))
    if leads is not None and len(leads) and 'lead_reason' in leads:
        fp = leads[(leads['lead_tier'] == 'Drop') & leads['lead_reason'].fillna('').str.contains('Mapped building footprints')]
        if len(fp):
            parts.append(fp.assign(built_evidence='mapped building footprints'))
    if not parts:
        return pd.DataFrame()
    P = pd.concat(parts, ignore_index=True)
    P = P.drop_duplicates(subset=['PARCELID'])
    types = [classify_built(r, pcfg['large_building_ft2']) for _, r in P.iterrows()]
    P['building_type'] = [t[0] for t in types]
    P['suggested_path'] = [t[1] for t in types]
    order = {v[1]: i for i, v in enumerate(PATHS.values())}
    P['path_order'] = P['suggested_path'].map(order)
    sort = ['path_order'] + (['need_pctile'] if 'need_pctile' in P else []) + ['s_total']
    return P.sort_values(sort, ascending=[True] + [False] * (len(sort) - 1)).reset_index(drop=True)
