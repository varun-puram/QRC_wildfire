#!/usr/bin/env bash
# Retrieve the three raw sources used by build_dataset.py into data/raw/.
#   1. NASA FIRMS VIIRS (S-NPP + NOAA-20) archive/NRT CSVs and Meteostat daily
#      station weather, from a public GitHub mirror of the original downloads.
#      (Equivalent originals: https://firms.modaps.eosdis.nasa.gov/download/
#       box -125,32,-114,42, 2023-09-01..2025-08-29; and meteostat.net daily API.)
#   2. CAL FIRE incident records, recovered by mining the git history of the
#      LA Times Data Desk scraper, which commits the CAL FIRE incident API daily.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
RAW="$ROOT/data/raw"; TMP="$(mktemp -d)"
mkdir -p "$RAW/firms" "$RAW/meteostat" "$RAW/calfire_snapshots"

# --- 1. FIRMS + Meteostat mirror
git clone --depth 1 -q https://github.com/Sivarohitk/wildfire-risk-forecast.git "$TMP/mirror"
cp "$TMP"/mirror/data/raw/firms_archive/*.csv "$RAW/firms/"
cp "$TMP"/mirror/data/raw/weather_daily.parquet "$TMP"/mirror/data/raw/stations.parquet "$RAW/meteostat/"

# --- 2. CAL FIRE incidents from the scraper's commit history
git clone --filter=blob:none --no-checkout -q https://github.com/datadesk/calfire-wildfires.git "$TMP/dd"
cd "$TMP/dd"
echo "snapshots of data/all.json in history: $(git log --format=%H -- data/all.json | wc -l)"
# The feed is year-to-date, so the last snapshot of each year holds that year's fires.
# The scraper stopped committing after 2025-06-11, so that is the last 2025 snapshot.
for cutoff in 2023-12-31 2024-12-31 2025-06-30; do
  c=$(git log -1 --format=%H --before="$cutoff 23:59" -- data/all.json)
  d=$(git log -1 --format=%ad --date=short "$c")
  git show "$c:data/all.json" > "$RAW/calfire_snapshots/all_${d}.json"
  echo "  $cutoff -> commit ${c:0:10} ($d)"
done
rm -rf "$TMP"
echo "raw data ready in $RAW"
