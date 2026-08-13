#!/usr/bin/env python3
"""
Download Census ACS 5-Year block group data for all US block groups.

Usage:
    export CENSUS_API_KEY="your_key_here"
    python scripts/download_census_data.py [--state FIPS] [--output DIR]

Get a free API key at: https://api.census.gov/data/key_signup.html

This script downloads the 15 ACS tables used by GeoPersona for all ~240,000
Census block groups in the US. Data is saved as Parquet files partitioned by
state for efficient loading.

Estimated runtime: 20-40 minutes (depends on Census API load)
Estimated disk: ~2 GB raw, ~400 MB Parquet
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path
from urllib.request import urlopen, Request
from urllib.error import HTTPError, URLError

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import CENSUS_API_KEY, CENSUS_TABLES, CENSUS_YEAR, CACHE_DIR

# All 50 states + DC + PR
ALL_STATE_FIPS = [
    "01", "02", "04", "05", "06", "08", "09", "10", "11", "12",
    "13", "15", "16", "17", "18", "19", "20", "21", "22", "23",
    "24", "25", "26", "27", "28", "29", "30", "31", "32", "33",
    "34", "35", "36", "37", "38", "39", "40", "41", "42", "44",
    "45", "46", "47", "48", "49", "50", "51", "53", "54", "55",
    "56", "72",
]

STATE_NAMES = {
    "01": "Alabama", "02": "Alaska", "04": "Arizona", "05": "Arkansas",
    "06": "California", "08": "Colorado", "09": "Connecticut", "10": "Delaware",
    "11": "District of Columbia", "12": "Florida", "13": "Georgia", "15": "Hawaii",
    "16": "Idaho", "17": "Illinois", "18": "Indiana", "19": "Iowa",
    "20": "Kansas", "21": "Kentucky", "22": "Louisiana", "23": "Maine",
    "24": "Maryland", "25": "Massachusetts", "26": "Michigan", "27": "Minnesota",
    "28": "Mississippi", "29": "Missouri", "30": "Montana", "31": "Nebraska",
    "32": "Nevada", "33": "New Hampshire", "34": "New Jersey", "35": "New Mexico",
    "36": "New York", "37": "North Carolina", "38": "North Dakota", "39": "Ohio",
    "40": "Oklahoma", "41": "Oregon", "42": "Pennsylvania", "44": "Rhode Island",
    "45": "South Carolina", "46": "South Dakota", "47": "Tennessee", "48": "Texas",
    "49": "Utah", "50": "Vermont", "51": "Virginia", "53": "Washington",
    "54": "West Virginia", "55": "Wisconsin", "56": "Wyoming", "72": "Puerto Rico",
}


def fetch_census_table(table_code: str, state_fips: str, api_key: str) -> list[dict]:
    """Fetch all variables from a Census ACS table for block groups in a state."""
    base_url = f"https://api.census.gov/data/{CENSUS_YEAR}/acs/acs5"

    # Get variable list for this table
    # Census API convention: TABLE_001E, TABLE_002E, ... for estimates
    # We request the group endpoint
    url = (
        f"{base_url}?get=group({table_code})"
        f"&for=block%20group:*"
        f"&in=state:{state_fips}&in=county:*&in=tract:*"
        f"&key={api_key}"
    )

    req = Request(url, headers={"User-Agent": "GeoPersona/1.0"})

    try:
        with urlopen(req, timeout=60) as response:
            data = json.loads(response.read().decode())
    except HTTPError as e:
        if e.code == 204:
            return []  # No data for this state/table combo
        raise

    if not data or len(data) < 2:
        return []

    headers = data[0]
    rows = data[1:]

    results = []
    for row in rows:
        record = dict(zip(headers, row))
        # Build FIPS code
        fips = (
            record.get("state", "")
            + record.get("county", "")
            + record.get("tract", "")
            + record.get("block group", "")
        )
        record["GEOID"] = fips
        results.append(record)

    return results


def download_all(
    states: list[str] | None = None,
    output_dir: Path | None = None,
    api_key: str | None = None,
):
    """Download all Census tables for specified states."""
    api_key = api_key or CENSUS_API_KEY
    if not api_key:
        print("ERROR: No Census API key found.")
        print("Get a free key at: https://api.census.gov/data/key_signup.html")
        print("Then: export CENSUS_API_KEY='your_key'")
        sys.exit(1)

    states = states or ALL_STATE_FIPS
    output_dir = output_dir or (CACHE_DIR / "census_raw")
    output_dir.mkdir(parents=True, exist_ok=True)

    total_tables = len(CENSUS_TABLES)
    total_states = len(states)
    total_requests = total_tables * total_states

    print(f"GeoPersona Census Data Download")
    print(f"{'=' * 50}")
    print(f"Tables: {total_tables}")
    print(f"States: {total_states}")
    print(f"Total API requests: {total_requests}")
    print(f"Output: {output_dir}")
    print(f"{'=' * 50}")

    completed = 0
    errors = []

    for table_code, table_name in CENSUS_TABLES.items():
        table_dir = output_dir / table_code
        table_dir.mkdir(exist_ok=True)

        print(f"\n--- {table_code}: {table_name} ---")

        for state_fips in states:
            state_name = STATE_NAMES.get(state_fips, state_fips)
            out_file = table_dir / f"{state_fips}.json"

            # Skip if already downloaded
            if out_file.exists():
                completed += 1
                print(f"  [{completed}/{total_requests}] {state_name}: cached")
                continue

            try:
                print(
                    f"  [{completed + 1}/{total_requests}] {state_name}...",
                    end="",
                    flush=True,
                )
                records = fetch_census_table(table_code, state_fips, api_key)
                with open(out_file, "w") as f:
                    json.dump(records, f)
                print(f" {len(records)} block groups")
                completed += 1

                # Rate limiting: Census API allows 500 requests/day without key,
                # unlimited with key but be polite
                time.sleep(0.5)

            except Exception as e:
                error_msg = f"{table_code}/{state_name}: {e}"
                errors.append(error_msg)
                print(f" ERROR: {e}")
                time.sleep(2)  # Back off on errors
                completed += 1

    print(f"\n{'=' * 50}")
    print(f"Download complete: {completed - len(errors)}/{total_requests} successful")
    if errors:
        print(f"Errors ({len(errors)}):")
        for e in errors:
            print(f"  - {e}")

    return len(errors) == 0


def convert_to_distributions(raw_dir: Path, output_file: Path):
    """
    Convert raw Census JSON files into the distribution format
    expected by GeoPersona's CensusDataProvider.

    This produces a single JSON file mapping:
        FIPS -> dimension -> {category: probability, ...}

    for all block groups, applying the crosswalk mappings from
    schema/census_mapping.json.
    """
    schema_dir = Path(__file__).resolve().parent.parent / "schema"
    with open(schema_dir / "census_mapping.json") as f:
        mappings = json.load(f)

    print(f"Converting raw Census data to GeoPersona distributions...")
    print(f"  Raw data: {raw_dir}")
    print(f"  Output: {output_file}")
    print(f"  Crosswalk mappings: {len(mappings)} tables")

    distributions = {}  # FIPS -> dimension -> distribution
    block_group_count = 0

    for table_code in CENSUS_TABLES:
        table_dir = raw_dir / table_code
        if not table_dir.exists():
            print(f"  WARNING: No data for {table_code}")
            continue

        mapping = None
        for m in mappings:
            if m.get("census_table") == table_code:
                mapping = m
                break

        if not mapping:
            print(f"  WARNING: No crosswalk mapping for {table_code}")
            continue

        for state_file in sorted(table_dir.glob("*.json")):
            with open(state_file) as f:
                records = json.load(f)

            for record in records:
                fips = record.get("GEOID", "")
                if not fips or len(fips) != 12:
                    continue

                if fips not in distributions:
                    distributions[fips] = {}
                    block_group_count += 1

                # Apply crosswalk mapping to convert Census variables
                # to GeoPersona dimension distributions
                for dim_mapping in mapping.get("dimension_mappings", []):
                    dim_name = dim_mapping["dimension"]
                    dist = {}
                    total = 0

                    for value_map in dim_mapping.get("value_crosswalk", []):
                        census_vars = value_map.get("census_variables", [])
                        schema_value = value_map.get("schema_value", "")
                        count = 0
                        for var in census_vars:
                            val = record.get(var, "0")
                            try:
                                count += max(0, float(val))
                            except (ValueError, TypeError):
                                pass
                        dist[schema_value] = count
                        total += count

                    # Normalize to probabilities
                    if total > 0:
                        dist = {k: v / total for k, v in dist.items()}
                        distributions[fips][dim_name] = dist

    output_file.parent.mkdir(parents=True, exist_ok=True)
    with open(output_file, "w") as f:
        json.dump(distributions, f)

    print(f"  Done: {block_group_count} block groups, {output_file.stat().st_size / 1e6:.1f} MB")
    return block_group_count


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download Census ACS data for GeoPersona")
    parser.add_argument(
        "--state",
        type=str,
        help="Single state FIPS code (e.g., '06' for California). Default: all states.",
    )
    parser.add_argument(
        "--output",
        type=str,
        help="Output directory for raw Census data",
    )
    parser.add_argument(
        "--convert",
        action="store_true",
        help="Convert downloaded raw data to GeoPersona distribution format",
    )
    args = parser.parse_args()

    states = [args.state] if args.state else None
    output_dir = Path(args.output) if args.output else None

    if args.convert:
        raw_dir = output_dir or (CACHE_DIR / "census_raw")
        dist_file = CACHE_DIR / "all_distributions.json"
        convert_to_distributions(raw_dir, dist_file)
    else:
        success = download_all(states=states, output_dir=output_dir)
        if success:
            print("\nNext step: python scripts/download_census_data.py --convert")
        sys.exit(0 if success else 1)
