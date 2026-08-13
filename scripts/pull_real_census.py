#!/usr/bin/env python3
"""
Pull REAL Census ACS 5-Year data for GeoPersona's 12 block groups
via the data.census.gov public API (no key required).

Fetches all 15 tables, parses raw variable counts, and saves to
data/real_census_raw.json
"""

import json
import subprocess
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

BLOCK_GROUPS = {
    "manhattan_ues":     "360610150012",
    "south_bronx":       "360050063015",
    "orange_county_ca":  "060590626148",
    "rural_mississippi": "281199501001",
    "east_la":           "060375311013",
    "miami_beach":       "120860044041",
    "sf_mission":        "060750208012",
    "detroit_midtown":   "261635202001",
    "college_station_tx":"480410013034",
    "navajo_nation_az":  "040019440001",
    "seattle_cap_hill":  "530330066003",
    "iowa_farm":         "191517802001",
}

TABLES = [
    "B01001", "B03002", "B15003", "B19001", "B23025",
    "C24030", "B08301", "B16001", "B25003", "B12001",
    "B27001", "B21001", "B28001", "B11001", "C16001",
]


def fetch_table(table: str, fips: str) -> dict:
    """Fetch one table for one block group via curl."""
    ucgid = f"1500000US{fips}"
    url = f"https://data.census.gov/api/access/data/table?g={ucgid}&id=ACSDT5Y2022.{table}"

    result = subprocess.run(
        ["curl", "-s", "--max-time", "20", url],
        capture_output=True, text=True
    )

    if result.returncode != 0 or not result.stdout.strip():
        return {}

    try:
        return json.loads(result.stdout)
    except json.JSONDecodeError:
        return {}


def parse_response(raw: dict) -> dict:
    """Extract {variable_code: count} from data.census.gov response."""
    if not raw or "response" not in raw:
        return {}

    data = raw["response"].get("data", [])
    if len(data) < 2:
        return {}

    headers = data[0]
    values = data[1]

    result = {}
    for h, v in zip(headers, values):
        # Only want estimate variables (end in E, not EA or MA)
        if h.endswith("E") and not h.endswith("EA") and not h.endswith("MA"):
            try:
                result[h] = int(v) if v is not None else 0
            except (ValueError, TypeError):
                result[h] = 0

    return result


def main():
    total = len(BLOCK_GROUPS) * len(TABLES)
    done = 0
    failed = 0
    results = {}

    for bg_name, fips in BLOCK_GROUPS.items():
        results[bg_name] = {"fips": fips, "tables": {}}

        for table in TABLES:
            done += 1
            sys.stdout.write(f"\r  [{done}/{total}] {bg_name} / {table}...")
            sys.stdout.flush()

            raw = fetch_table(table, fips)
            parsed = parse_response(raw)

            if parsed:
                results[bg_name]["tables"][table] = parsed
                sys.stdout.write(f" {len(parsed)} vars")
            else:
                failed += 1
                sys.stdout.write(" FAILED")

            time.sleep(0.2)

        print()

    out_path = PROJECT_ROOT / "data" / "real_census_raw.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)

    print(f"\nDone: {done - failed}/{total} successful, {failed} failed")
    print(f"Saved to {out_path} ({out_path.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
