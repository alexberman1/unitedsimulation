#!/usr/bin/env python3
"""
Download OpenAddresses US address data for address-level persona placement.

Usage:
    python scripts/download_openaddresses.py [--state STATE_ABBREV] [--output DIR]

OpenAddresses provides ~211M US address points under ODbL license.
Each address includes lat/lon coordinates which can be mapped to Census
block group FIPS codes via the Census geocoder or a spatial join.

Estimated download: ~15 GB compressed, ~60 GB uncompressed
Estimated runtime: 1-3 hours depending on connection speed
"""

import argparse
import json
import os
import sys
from pathlib import Path
from urllib.request import urlopen, Request
from urllib.error import HTTPError

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import CACHE_DIR

OPENADDRESSES_CACHE = CACHE_DIR / "openaddresses"

# OpenAddresses batch download endpoint
# Note: The actual URLs change; check https://batch.openaddresses.io/
# for current download links. State-level files are available.
OA_STATE_URL_TEMPLATE = (
    "https://data.openaddresses.io/runs/latest/us/{state_lower}.zip"
)

US_STATES = {
    "AL": "alabama", "AK": "alaska", "AZ": "arizona", "AR": "arkansas",
    "CA": "california", "CO": "colorado", "CT": "connecticut", "DE": "delaware",
    "DC": "district_of_columbia", "FL": "florida", "GA": "georgia", "HI": "hawaii",
    "ID": "idaho", "IL": "illinois", "IN": "indiana", "IA": "iowa",
    "KS": "kansas", "KY": "kentucky", "LA": "louisiana", "ME": "maine",
    "MD": "maryland", "MA": "massachusetts", "MI": "michigan", "MN": "minnesota",
    "MS": "mississippi", "MO": "missouri", "MT": "montana", "NE": "nebraska",
    "NV": "nevada", "NH": "new_hampshire", "NJ": "new_jersey", "NM": "new_mexico",
    "NY": "new_york", "NC": "north_carolina", "ND": "north_dakota", "OH": "ohio",
    "OK": "oklahoma", "OR": "oregon", "PA": "pennsylvania", "RI": "rhode_island",
    "SC": "south_carolina", "SD": "south_dakota", "TN": "tennessee", "TX": "texas",
    "UT": "utah", "VT": "vermont", "VA": "virginia", "WA": "washington",
    "WV": "west_virginia", "WI": "wisconsin", "WY": "wyoming",
}


def download_state(state_abbrev: str, output_dir: Path) -> bool:
    """Download OpenAddresses data for a single state."""
    state_lower = US_STATES.get(state_abbrev.upper())
    if not state_lower:
        print(f"Unknown state: {state_abbrev}")
        return False

    output_dir.mkdir(parents=True, exist_ok=True)
    out_file = output_dir / f"{state_abbrev.lower()}.zip"

    if out_file.exists():
        print(f"  {state_abbrev}: already downloaded ({out_file.stat().st_size / 1e6:.1f} MB)")
        return True

    url = OA_STATE_URL_TEMPLATE.format(state_lower=state_lower)
    print(f"  {state_abbrev}: downloading from {url}...")

    try:
        req = Request(url, headers={"User-Agent": "GeoPersona/1.0"})
        with urlopen(req, timeout=300) as response:
            with open(out_file, "wb") as f:
                while True:
                    chunk = response.read(8192)
                    if not chunk:
                        break
                    f.write(chunk)
        print(f"  {state_abbrev}: done ({out_file.stat().st_size / 1e6:.1f} MB)")
        return True
    except Exception as e:
        print(f"  {state_abbrev}: ERROR - {e}")
        if out_file.exists():
            out_file.unlink()
        return False


def geocode_addresses_to_block_groups(addresses_dir: Path, output_file: Path):
    """
    Map addresses to Census block groups using spatial join.

    Requires: geopandas, shapely, Census TIGER/Line block group shapefiles.

    This is the key step that connects OpenAddresses (lat/lon) to
    Census block groups (FIPS codes), enabling per-address persona generation.
    """
    try:
        import geopandas as gpd
        from shapely.geometry import Point
    except ImportError:
        print("ERROR: geopandas required. pip install geopandas")
        sys.exit(1)

    print("Geocoding addresses to Census block groups...")
    print("This requires Census TIGER/Line block group shapefiles.")
    print("Download from: https://www.census.gov/cgi-bin/geo/shapefiles/index.php")
    print("Select Year: 2022, Layer: Block Groups")

    # Implementation sketch:
    # 1. Load TIGER/Line block group boundaries
    # 2. For each state's OpenAddresses CSV:
    #    a. Create GeoDataFrame with Point geometries
    #    b. Spatial join with block group polygons
    #    c. Output: address -> block_group_fips mapping
    #
    # Full implementation requires ~60 GB RAM for national-scale spatial join.
    # Recommend processing state-by-state.

    print("\nFull implementation requires TIGER/Line shapefiles.")
    print("See README.md for detailed instructions.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Download OpenAddresses US data for GeoPersona"
    )
    parser.add_argument(
        "--state",
        type=str,
        help="Two-letter state abbreviation (e.g., 'CA'). Default: all states.",
    )
    parser.add_argument(
        "--output",
        type=str,
        help="Output directory for address data",
    )
    parser.add_argument(
        "--geocode",
        action="store_true",
        help="Run spatial join to map addresses to block groups",
    )
    args = parser.parse_args()

    output_dir = Path(args.output) if args.output else OPENADDRESSES_CACHE

    if args.geocode:
        geocode_addresses_to_block_groups(output_dir, output_dir / "address_fips.parquet")
    elif args.state:
        download_state(args.state, output_dir)
    else:
        print(f"Downloading OpenAddresses for all {len(US_STATES)} states...")
        print(f"Output: {output_dir}")
        successes = sum(
            download_state(abbrev, output_dir) for abbrev in sorted(US_STATES)
        )
        print(f"\nDone: {successes}/{len(US_STATES)} states downloaded")
