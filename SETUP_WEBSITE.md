# Put the self-updating website online (one-time setup, about 30-45 minutes)

The website rebuilds itself whenever Fulton County posts a new Sheriff tax-sale list or DeKalb County
updates its delinquent-tax list. It runs free on GitHub; nothing needs to stay running on your computer.

## Part A: on your Mac (10 minutes)

1. Build the results and the site once:
   ```
   cd ~/Downloads/lihtc_pipeline
   python3 run_pipeline.py
   python3 -m pipeline.site
   ```
   Open `docs/index.html` (double-click) to preview the site.

2. Zip the parcel file (it is too big for the normal upload, so it goes in a "release"):
   ```
   cd data/raw && zip ../../Tax_Parcels_2025.zip Tax_Parcels_2025.* && cd ../..
   ```
   This creates `Tax_Parcels_2025.zip` in the `lihtc_pipeline` folder.

## Part B: on GitHub (20-30 minutes)

3. Create a free account at github.com.
4. Install GitHub Desktop from desktop.github.com and sign in with that account.
5. In GitHub Desktop: File > Add Local Repository > choose the `lihtc_pipeline` folder.
   It will say this is not a repository yet: click "create a repository", name it
   `atlanta-housing-screen`, and click Create Repository.
6. Click "Publish repository". Uncheck "Keep this code private" (public repositories get the free
   Mac robot and free website hosting), then Publish.
   Private files are never uploaded: the `.gitignore` file keeps out `outputs/` (which lists
   delinquent homes), the parcel file, the county PDFs and caches.
7. On github.com, open the repository and click Releases > Create a new release.
   Tag: `parcels`. Title: `Parcel file`. Drag in `Tax_Parcels_2025.zip`. Click Publish release.
8. Settings > Actions > General > Workflow permissions: choose "Read and write permissions", Save.
9. Settings > Pages: Source "Deploy from a branch", Branch `main`, folder `/docs`, Save.
10. Actions tab > "Update website" > Run workflow. The first run takes 15-25 minutes
    (green check = done).
11. Your site: `https://YOUR-USERNAME.github.io/atlanta-housing-screen/`
    (Settings > Pages shows the exact link).

## After setup

- It checks every morning and rebuilds only when a county posts a new list. The page shows what is
  new since the last update and outlines new sites on the map.
- To force a rebuild: Actions tab > Update website > Run workflow.
- QR code for the poster:
  ```
  python3 -m pipeline.site --qr https://YOUR-USERNAME.github.io/atlanta-housing-screen/
  ```
  Use `docs/qr.svg` or `docs/qr.pdf`.
- New parcel file each year: replace the zip in the `parcels` release.

## If something goes wrong

- GitHub Desktop says a file is too large: a map layer is over 100 MB. Tell us which one.
- The Actions run shows a red X: open it, copy the last lines of the failed step, and ask for help.
