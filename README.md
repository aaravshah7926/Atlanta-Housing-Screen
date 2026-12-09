# Public land for LIHTC housing in Atlanta: automated screening pipeline

One command takes the City of Atlanta tax parcel file and open map data and produces a ranked
list and map of publicly owned, underused parcels that score well on the SiteLine LIHTC tool.

```
pip install -r requirements.txt
python run_pipeline.py --download   # first run: fetch open data (needs internet)
python run_pipeline.py              # later runs: reuse what is in data/raw
python -m tests.test_pipeline       # tests
```

Python 3.11+ is required. No GIS software is needed: shapefiles, projections and
point-in-polygon tests are handled in `pipeline/geo.py` with numpy and scipy, so it runs on a
laptop, in Google Colab, or in GitHub Actions.

## What it does

| Step | Module | Output |
|---|---|---|
| 1. Load parcels, convert Georgia West State Plane to lat/lon | `geo.py`, `data.py` | 171,029 parcels |
| 2. Classify public owners from `owners.csv` (editable patterns) | `data.py` | owner type per parcel |
| 3. Score every parcel with the SiteLine 0.05-mile grid, plus lowest/highest score in the 3x3 cells around it | `data.py` | score and score confidence |
| 4. Select candidates: public owner, 0 units, $0 improvements, 0.25+ acres, usable shape | `screening.py` | 761 candidates |
| 5. First-stage flags: no street number, very large, park/water/rail keyword, rear lot, irregular shape | `screening.py` | 155 unflagged |
| 6. Second-stage features: estimated width, contiguous public land (park-like clusters), homes within 400 ft, unplatted ID | `screening.py` | features |
| 7. Map evidence: building-footprint coverage, park overlap, zoning class, tract housing need | `overlays.py` | evidence columns |
| 8. Tiers: Pass (confirmed), Keep, Review, Drop, each with a written reason | `screening.py` | tier + reason |
| 9. Composite ranking with a weight-sensitivity test | `rank.py` | rank, top-N stability |
| 10. Redfin listings: match each listing to a parcel, combine listing, assessor and footprint signals | `redfin.py` | listings sheet |
| 11. DeKalb delinquent-tax PDFs: parse parcel IDs, addresses, amounts; cross-match with listings | `dekalb.py` | DeKalb sheets |
| 12. Outputs: Excel workbook, CSVs, Leaflet web map | `outputs.py` | `outputs/` |
| 13. Validation: stratified sample to hand-label, then accuracy report | `validate.py` | `validation_*.csv` |

Every threshold is in `config.toml`. Steps 7, 10 and 11 run only when their input files exist,
so the pipeline always works with just the parcel file and the SiteLine grid.

## Data sources

| Data | How it gets into `data/raw` |
|---|---|
| City of Atlanta tax parcels (shapefile) | Copy the `Tax_Parcels_2025.*` files in, or set `parcels_zip_url` |
| SiteLine grid (`explore.json`) | Downloaded from the SiteLine GitHub Pages site |
| Building footprints, parks, cemeteries, sports fields | OpenStreetMap via the Overpass API (downloaded in tiles, politely rate-limited) |
| City of Atlanta zoning | Paste the zoning layer's GeoJSON download link into `zoning_geojson_url` |
| City of Atlanta parks (optional) | Paste a GeoJSON link into `parks_geojson_url`; merged with OSM parks |
| Renter share and rent burden by tract | Census ACS 5-year API, tables B25003 and B25070 |
| Census tract boundaries | TIGER/Line tracts for Georgia |
| DeKalb delinquent-tax list | PDF from the DeKalb Tax Commissioner site (`dekalb_pdf_url`); any other PDFs dropped in `data/raw/dekalb` are parsed too |
| Redfin listings | CSV files in `data/raw/redfin` (see below) |

### Redfin

Every CSV in `data/raw/redfin/` is read. Three ways to fill it:

1. **Scraper** (`pipeline/redfin_scrape.py`): opens a Chromium window, loads each search URL listed
   under `[redfin_scrape]` in `config.toml`, reads the listing data the page loads, steps through the
   result pages slowly, and saves `redfin_scraped_<search>_<date>.csv`. One-time setup:
   `python3 -m pip install -r requirements-scrape.txt` then `python3 -m playwright install chromium`.
   Run it with `python3 -m pipeline.redfin_scrape`. If a verification page appears, complete it in the
   browser and press Return in Terminal. Raw page data is saved in `data/interim/redfin_raw/` so the
   parser can be fixed if Redfin changes its page format. Running it is your decision: check
   Redfin's terms of use and your course's rules, keep the files private, don't republish the data.
2. **Redfin's "Download All" export**, where the local MLS allows it (it is switched off for Atlanta).
3. **By hand**: fill `templates/redfin_listings_template.csv`, or copy rows from Redfin's Table view
   into a spreadsheet and save as CSV (no header needed). Name the file with "land" in it
   (e.g. `redfin_land_p1.csv`) if it came from a Land-filtered search.

Listings with coordinates are matched to the parcel polygon that contains them; listings with only
an address are matched by street address (exact, then house number + street name). "0 Street"
addresses shared by several parcels are reported as ambiguous rather than guessed. Each listing gets
a 0-3 vacancy-evidence score (listed as land, assessor shows no building, no mapped building nearby).

### Tax-delinquent land

Save Fulton County Sheriff tax-sale list PDFs in `data/raw/fulton/` and the DeKalb delinquent-tax
list in `data/raw/dekalb/` (downloaded automatically). Listed parcel numbers are matched to the
City parcel file, parcels with a building on the tax record are excluded, and the rest go through the
same size, shape, park, zoning, need and SiteLine checks. Results: the "Delinquent leads" sheet,
`outputs/delinquent_leads.csv`, and a purple map layer. DeKalb parcels have no building data in the
City file, so they are marked "check first". Owner names are never written to outputs.

## Outputs (`outputs/`)

- `lihtc_public_land_screen.xlsx`: Summary (tier counts as formulas, funnel, which layers were
  used), Ranked, Review, Dropped, All candidates, and Redfin / DeKalb sheets when available.
  Every row has SiteLine-ready coordinates and a satellite-view link.
- `candidates_all.csv`, `redfin_listings_matched.csv`: the same data for analysis.
- `map.html`: interactive map (recommended, review, dropped, Redfin land listings). The GitHub
  Actions workflow publishes it to GitHub Pages.
- `funnel.json`: counts at each step.
- `validation_sample.csv`: parcels to label by hand (next section).

## Validation

1. Open `outputs/validation_sample.csv`. For each row, open the satellite link and fill
   `label` with `vacant_buildable`, `park_greenspace`, `built`, `row_or_sliver` or `unsure`.
2. Save it as `data/validation_labels.csv` and rerun the pipeline.
3. `outputs/validation_report.csv` gives the share of recommended parcels that were truly
   vacant and buildable, how many buildable parcels the pipeline caught, and how accurate the
   Drop tier was; `validation_confusion.csv` gives the full table.

## Self-updating website

`pipeline/site.py` builds a public website in `docs/` from the outputs: a map of recommended public
sites, vacant tax-delinquent lots and delinquent rentals to preserve, a "new since the last update"
list, headline numbers and downloads. Owner names, private parcel numbers and individual homes on
delinquent lists are never published. `.github/workflows/update-site.yml` checks the county lists
every morning and rebuilds the site when they change. Setup steps: `SETUP_WEBSITE.md`.

## Automation

`.github/workflows/refresh.yml` reruns the pipeline on the 1st of each month (or on demand from
the Actions tab), runs the tests, saves the outputs as an artifact, and publishes the map. The
parcel file is too large for a GitHub repo, so set `parcels_zip_url` for the workflow.

## Limits

- Tiers are screening heuristics. A Pass or Keep parcel has no red flags in the data; it is not
  confirmed vacant, buildable or available. Verify finalists with aerial imagery, the City/County
  and the SiteLine web tool.
- Scores come from 0.05-mile grid cells, not exact points. "Boundary-sensitive" marks parcels
  whose nearby cells differ by 4+ points.
- OpenStreetMap footprints are incomplete, so "no mapped buildings" is supporting evidence only.
- The zoning prefix lists in `config.toml` are starting assumptions; check them against the
  Atlanta zoning ordinance.
- The DeKalb PDF parser expects parcel IDs like `15 151 04 017`; if the County changes its layout,
  adjust the patterns in `dekalb.py`. Owner names from that list are not written to outputs.
- Not yet done: porting SiteLine's scoring logic to Python for exact-point scores across all
  11 metro counties. `GridScorer.score(lat, lon)` is the interface an exact scorer would replace.
