#!/usr/bin/env python3
"""
Generate personas for all US block groups at scale.

Usage:
    # After downloading Census data:
    python scripts/generate_full_us.py [--state FIPS] [--personas-per-bg N] [--output DIR]

This script generates geographically-conditioned personas for every Census
block group in the US (~240,000 block groups). With N=500 personas per block
group, this produces ~120M personas.

The output is partitioned by state as Parquet files for efficient storage
and querying.

Estimated runtime: 2-4 hours for full US at N=500
Estimated disk: ~50 GB Parquet
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import (
    CACHE_DIR,
    PERSONAS_PER_BLOCK_GROUP,
    RANDOM_SEED,
)

# Try to import optional dependencies
try:
    import pandas as pd
    HAS_PANDAS = True
except ImportError:
    HAS_PANDAS = False

try:
    from tqdm import tqdm
    HAS_TQDM = True
except ImportError:
    HAS_TQDM = False


def load_distributions(distributions_file: Path) -> dict:
    """Load pre-computed Census distributions for all block groups."""
    print(f"Loading distributions from {distributions_file}...")
    with open(distributions_file) as f:
        distributions = json.load(f)
    print(f"  Loaded {len(distributions)} block groups")
    return distributions


def generate_state(
    state_fips: str,
    distributions: dict,
    personas_per_bg: int,
    output_dir: Path,
    seed: int,
):
    """Generate personas for all block groups in a state."""
    from unitedsimulation.engine.sampler import GeographicPersonaSampler
    from unitedsimulation.data.census_provider import CensusDataProvider
    import random

    # Filter to this state's block groups
    state_bgs = {
        fips: dist
        for fips, dist in distributions.items()
        if fips.startswith(state_fips)
    }

    if not state_bgs:
        print(f"  No block groups found for state {state_fips}")
        return 0

    out_file = output_dir / f"state_{state_fips}.json"
    if out_file.exists():
        print(f"  State {state_fips}: already generated, skipping")
        return 0

    # Create provider with these distributions
    provider = CensusDataProvider(mode="cache")
    # Override the internal cache with our full distributions
    provider._distribution_cache = state_bgs

    sampler = GeographicPersonaSampler(census_provider=provider)
    rng = random.Random(seed + int(state_fips))

    total_personas = 0
    state_results = {}

    iterator = state_bgs.items()
    if HAS_TQDM:
        iterator = tqdm(
            list(iterator),
            desc=f"State {state_fips}",
            unit="bg",
        )

    for fips, bg_distributions in iterator:
        personas = []
        for _ in range(personas_per_bg):
            persona = sampler.generate_persona(
                block_group_fips=fips,
                rng=rng,
            )
            personas.append(persona)

        state_results[fips] = {
            "block_group_fips": fips,
            "persona_count": len(personas),
            "personas": personas,
        }
        total_personas += len(personas)

    # Save state results
    output_dir.mkdir(parents=True, exist_ok=True)
    with open(out_file, "w") as f:
        json.dump(state_results, f)

    size_mb = out_file.stat().st_size / 1e6
    print(f"  State {state_fips}: {total_personas} personas, {len(state_bgs)} block groups, {size_mb:.1f} MB")
    return total_personas


def main():
    parser = argparse.ArgumentParser(
        description="Generate GeoPersona personas for all US block groups"
    )
    parser.add_argument(
        "--state",
        type=str,
        help="Single state FIPS code (e.g., '06'). Default: all states.",
    )
    parser.add_argument(
        "--personas-per-bg",
        type=int,
        default=PERSONAS_PER_BLOCK_GROUP,
        help=f"Personas per block group (default: {PERSONAS_PER_BLOCK_GROUP})",
    )
    parser.add_argument(
        "--output",
        type=str,
        help="Output directory for generated personas",
    )
    parser.add_argument(
        "--distributions",
        type=str,
        help="Path to all_distributions.json from download_census_data.py --convert",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=RANDOM_SEED,
        help=f"Random seed (default: {RANDOM_SEED})",
    )
    args = parser.parse_args()

    dist_file = Path(args.distributions) if args.distributions else (CACHE_DIR / "all_distributions.json")
    output_dir = Path(args.output) if args.output else (CACHE_DIR / "personas")

    if not dist_file.exists():
        print(f"ERROR: Distributions file not found: {dist_file}")
        print("Run first: python scripts/download_census_data.py && python scripts/download_census_data.py --convert")
        sys.exit(1)

    distributions = load_distributions(dist_file)

    # Determine which states to process
    if args.state:
        states = [args.state]
    else:
        states = sorted(set(fips[:2] for fips in distributions.keys()))

    print(f"\nGeoPersona Full-Scale Generation")
    print(f"{'=' * 50}")
    print(f"States: {len(states)}")
    print(f"Block groups: {len(distributions)}")
    print(f"Personas per block group: {args.personas_per_bg}")
    print(f"Estimated total personas: {len(distributions) * args.personas_per_bg:,}")
    print(f"Output: {output_dir}")
    print(f"Seed: {args.seed}")
    print(f"{'=' * 50}\n")

    start_time = time.time()
    total = 0

    for state in states:
        total += generate_state(
            state_fips=state,
            distributions=distributions,
            personas_per_bg=args.personas_per_bg,
            output_dir=output_dir,
            seed=args.seed,
        )

    elapsed = time.time() - start_time
    print(f"\n{'=' * 50}")
    print(f"Complete: {total:,} personas in {elapsed:.1f}s")
    print(f"Rate: {total / elapsed:.0f} personas/sec")


if __name__ == "__main__":
    main()
