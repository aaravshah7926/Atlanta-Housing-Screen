"""DeKalb County delinquent-tax / tax-sale PDFs: pull parcel IDs, addresses and amounts, then
cross-match against Redfin listings to find delinquent parcels that are listed as land.

Owner names in the PDF are not kept in the outputs. Tax delinquency is a research lead, not
evidence of vacancy, and parcels in a tax sale have redemption rights.
"""
import re
from pathlib import Path

import numpy as np
import pandas as pd

PID = re.compile(r'\b(\d{2})[\s-]?(\d{3})[\s-]?(\d{2})[\s-]?(\d{3})\b')
AMOUNT = re.compile(r'\$?\d{1,3}(?:,\d{3})*\.\d{2}')
SUFFIX = r'(?:RD|ROAD|ST|STREET|AVE|AVENUE|DR|DRIVE|LN|LANE|CT|COURT|CIR|CIRCLE|WAY|BLVD|PKWY|PL|PLACE|TRL|TRAIL|HWY|TER|PT|XING|RUN|PATH|SQ)'
ADDR = re.compile(r'\b(\d{1,6})\s+((?:[A-Z0-9.\']+\s+){0,5}?' + SUFFIX + r')\b')


def parse_lines(lines, source='', page=None):
    rows = []
    for line in lines:
        up = line.upper()
        m = PID.search(up)
        if not m:
            continue
        pid = ' '.join(m.groups())
        amounts = AMOUNT.findall(up)
        rest = PID.sub(' ', up)
        a = ADDR.search(rest)
        rows.append({'source': source, 'page': page, 'parcel_id': pid,
                     'amount_due': float(amounts[-1].replace('$', '').replace(',', '')) if amounts else np.nan,
                     'address_guess': f'{a.group(1)} {a.group(2)}' if a else ''})
    return rows


def files_digest(paths):
    """A fingerprint of the files' contents (not their dates), used to reuse parsed results."""
    import hashlib
    h = hashlib.sha256()
    for p in sorted(paths, key=lambda q: q.name):
        h.update(p.name.encode())
        h.update(hashlib.sha256(p.read_bytes()).digest())
    return h.hexdigest()


def parse_pdfs(folder):
    """Parse every PDF in folder. The result is cached as _parsed_cache.csv until a PDF changes."""
    pdfs = sorted(Path(folder).glob('*.pdf'))
    cache, stamp = Path(folder) / '_parsed_cache.csv', Path(folder) / '_parsed_cache.sha'
    digest = files_digest(pdfs) if pdfs else ''
    if cache.exists() and stamp.exists() and stamp.read_text().strip() == digest:
        return pd.read_csv(cache, dtype={'parcel_id': str})
    import pdfplumber
    rows = []
    for pdf in pdfs:
        with pdfplumber.open(pdf) as doc:
            for pno, page in enumerate(doc.pages, 1):
                text = page.extract_text() or ''
                rows += parse_lines(text.splitlines(), pdf.name, pno)
    d = pd.DataFrame(rows, columns=['source', 'page', 'parcel_id', 'amount_due', 'address_guess'])
    d = d.drop_duplicates(subset=['parcel_id']).reset_index(drop=True)
    d.to_csv(cache, index=False)
    stamp.write_text(digest)
    return d


def address_key(addr):
    """House number + first street word, e.g. '2051 CANDLER RD' -> '2051 CANDLER'."""
    s = re.sub(r'[^A-Z0-9 ]', ' ', str(addr).upper()).split()
    return f'{s[0]} {s[1]}' if len(s) >= 2 and s[0].isdigit() else ''


def cross_match(delinquent, listings):
    if delinquent.empty or listings.empty:
        return pd.DataFrame()
    a = delinquent.assign(key=delinquent['address_guess'].map(address_key))
    b = listings.assign(key=listings['address'].map(address_key))
    m = a[a.key != ''].merge(b[b.key != ''], on='key', how='inner', suffixes=('', '_listing'))
    return m
