"""
Census data provider for GeoPersona.

Provides a unified interface for obtaining demographic probability
distributions from either the Census Bureau API (production mode)
or pre-cached local JSON files (proof-of-concept / development mode).

The distributions produced by this module are consumed directly by the
persona sampler. Each distribution is a dict mapping category labels to
probabilities that sum to 1.0.

Usage:
    # Cache mode (no API key needed)
    provider = CensusDataProvider(mode="cache")
    dists = provider.get_distributions("manhattan_ues")

    # API mode (requires Census API key)
    provider = CensusDataProvider(mode="api", api_key="YOUR_KEY")
    dists = provider.get_distributions("360610138001")
"""

import json
import logging
import os
import math
from collections import OrderedDict
from typing import Any, Dict, List, Optional, Set, Tuple, Union

from .distributions import (
    normalize_distribution,
    merge_distributions,
    validate_distribution,
    distribution_summary,
)

logger = logging.getLogger(__name__)

# Path to the bundled sample block groups data
_SAMPLE_DATA_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "sample_block_groups.json",
)

# Path to the census mapping schema
_CENSUS_MAPPING_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "..",
    "schema",
    "census_mapping.json",
)


# ---------------------------------------------------------------------------
# Dimension name constants -- the keys the sampler expects
# ---------------------------------------------------------------------------

DIMENSION_AGE = "age_bracket"
DIMENSION_SEX = "sex"
DIMENSION_RACE = "race_ethnicity"
DIMENSION_EDUCATION = "education"
DIMENSION_INCOME = "household_income"
DIMENSION_EMPLOYMENT = "employment"
DIMENSION_INDUSTRY = "industry"
DIMENSION_COMMUTE = "commute_mode"
DIMENSION_LANGUAGE = "language"
DIMENSION_ENGLISH_PROF = "english_proficiency"
DIMENSION_TENURE = "housing_tenure"
DIMENSION_HOUSING_TYPE = "housing_type"
DIMENSION_MARITAL = "marital_status"
DIMENSION_INSURANCE = "health_insurance"
DIMENSION_INTERNET = "internet_access"
DIMENSION_VETERAN = "veteran_status"

ALL_DIMENSIONS = [
    DIMENSION_AGE, DIMENSION_SEX, DIMENSION_RACE, DIMENSION_EDUCATION,
    DIMENSION_INCOME, DIMENSION_EMPLOYMENT, DIMENSION_INDUSTRY,
    DIMENSION_COMMUTE, DIMENSION_LANGUAGE, DIMENSION_ENGLISH_PROF,
    DIMENSION_TENURE, DIMENSION_HOUSING_TYPE, DIMENSION_MARITAL,
    DIMENSION_INSURANCE, DIMENSION_INTERNET, DIMENSION_VETERAN,
]


class CensusDataProvider:
    """
    Unified provider for Census-derived demographic distributions.

    Supports two operating modes:

    1. "cache" mode (default):
       Loads pre-built distributions from a local JSON file. No network
       access or API key required. The bundled sample_block_groups.json
       contains 12 diverse neighborhood archetypes suitable for demos
       and proof-of-concept runs.

    2. "api" mode:
       Queries the Census Bureau ACS 5-Year API for real block-group-level
       data, then converts raw counts into probability distributions.
       Requires a Census API key (free from census.gov).

    In both modes, the output format is identical: a dict mapping
    dimension names to probability distributions (dict[str, float]).
    """

    def __init__(
        self,
        mode: str = "cache",
        api_key: Optional[str] = None,
        cache_path: Optional[str] = None,
        vintage: int = 2022,
        pseudocount: float = 0.001,
    ):
        """
        Initialize the Census data provider.

        Args:
            mode: Operating mode. "cache" for local JSON, "api" for live
                Census Bureau queries. Default "cache".
            api_key: Census API key (required for mode="api"). If None,
                reads from CENSUS_API_KEY environment variable.
            cache_path: Path to a JSON file with cached block group data.
                If None, uses the bundled sample_block_groups.json.
            vintage: ACS vintage year for API mode. Default 2022.
            pseudocount: Laplace smoothing constant applied when converting
                raw counts to probabilities. Prevents zero-probability
                categories. Default 0.001.

        Raises:
            ValueError: If mode is not "cache" or "api".
            ValueError: If mode is "api" and no API key is available.
            FileNotFoundError: If cache file does not exist in cache mode.
        """
        if mode not in ("cache", "api"):
            raise ValueError(
                f"Invalid mode '{mode}'. Use 'cache' or 'api'."
            )

        self.mode = mode
        self.pseudocount = pseudocount
        self.vintage = vintage
        self._census_mapping = None
        self._cache_data = None
        self._api_helper = None

        if mode == "cache":
            self._cache_path = cache_path or _SAMPLE_DATA_PATH
            if not os.path.exists(self._cache_path):
                raise FileNotFoundError(
                    f"Cache file not found: {self._cache_path}"
                )
            self._load_cache()

        elif mode == "api":
            self._api_key = api_key or os.environ.get("CENSUS_API_KEY")
            if not self._api_key:
                raise ValueError(
                    "Census API key required for api mode. Pass api_key= "
                    "or set the CENSUS_API_KEY environment variable. "
                    "Get a free key at https://api.census.gov/data/key_signup.html"
                )
            self._init_api_helper()

    # ------------------------------------------------------------------
    # Cache mode internals
    # ------------------------------------------------------------------

    def _load_cache(self) -> None:
        """Load and validate the cached block group data."""
        with open(self._cache_path, "r", encoding="utf-8") as f:
            raw = json.load(f)

        self._cache_data = raw.get("block_groups", {})
        if not self._cache_data:
            raise ValueError(
                f"Cache file {self._cache_path} contains no block_groups."
            )

        logger.info(
            "Loaded %d cached block groups from %s",
            len(self._cache_data),
            self._cache_path,
        )

    def list_cached_block_groups(self) -> List[Dict[str, str]]:
        """
        List all available block group archetypes in cache mode.

        Returns:
            List of dicts with "id", "name", and "description" for each
            cached block group.

        Raises:
            RuntimeError: If not in cache mode.
        """
        if self.mode != "cache":
            raise RuntimeError(
                "list_cached_block_groups() is only available in cache mode."
            )
        result = []
        for bg_id, bg_data in self._cache_data.items():
            result.append({
                "id": bg_id,
                "name": bg_data.get("name", bg_id),
                "description": bg_data.get("description", ""),
                "population": bg_data.get("population", 0),
            })
        return result

    # ------------------------------------------------------------------
    # API mode internals
    # ------------------------------------------------------------------

    def _init_api_helper(self) -> None:
        """
        Initialize the Census API helper.

        Imports CensusBlockGroupHelper from census_api_helper.py which
        should be on the Python path or in the project root.
        """
        # Lazy import to avoid requiring the API helper in cache mode
        import sys
        project_root = os.path.dirname(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        )
        if project_root not in sys.path:
            sys.path.insert(0, project_root)

        from census_api_helper import CensusBlockGroupHelper
        self._api_helper = CensusBlockGroupHelper(
            api_key=self._api_key,
            vintage=self.vintage,
        )

    def _convert_api_profile_to_distributions(
        self, profile: dict
    ) -> Dict[str, Dict[str, float]]:
        """
        Convert a raw Census API profile (from CensusBlockGroupHelper)
        into the standardized distribution format.

        This method bridges the API helper's compute_distributions() output
        (which uses its own category names) into the dimension names and
        category labels that the sampler expects.

        Args:
            profile: Output from CensusBlockGroupHelper.get_block_group_profile().

        Returns:
            Dict mapping dimension names to probability distributions.
        """
        # Use the API helper's built-in distribution computation
        raw_dists = self._api_helper.compute_distributions(profile)
        distributions = {}

        # Map API helper distribution names to our standardized names
        # and re-label categories to match the sampler's expectations.

        # Age - remap from API helper's coarser bins to our 11-bracket format
        if "age_group" in raw_dists:
            age_raw = raw_dists["age_group"]
            distributions[DIMENSION_AGE] = self._remap_age_distribution(
                age_raw, profile
            )

        # Sex
        if "sex" in raw_dists:
            sex = raw_dists["sex"]
            distributions[DIMENSION_SEX] = {
                "Male": sex.get("male", 0.5),
                "Female": sex.get("female", 0.5),
            }

        # Race/Ethnicity -- combine race and hispanic data
        race_dist = {}
        if "race" in raw_dists:
            r = raw_dists["race"]
            hisp = raw_dists.get("hispanic_latino", {})
            hisp_share = hisp.get("hispanic", 0.0)

            # Adjust non-Hispanic shares
            non_hisp_factor = 1.0 - hisp_share if hisp_share < 1.0 else 0.0
            race_dist = {
                "White": r.get("white", 0.0) * non_hisp_factor,
                "Black": r.get("black", 0.0) * non_hisp_factor,
                "Asian": r.get("asian", 0.0) * non_hisp_factor,
                "Hispanic": hisp_share,
                "Native American": r.get("aian", 0.0) * non_hisp_factor,
                "Other": (
                    r.get("other", 0.0) + r.get("nhpi", 0.0)
                ) * non_hisp_factor,
                "Two+": r.get("two_or_more", 0.0) * non_hisp_factor,
            }
            total = sum(race_dist.values())
            if total > 0:
                race_dist = {k: v / total for k, v in race_dist.items()}
            distributions[DIMENSION_RACE] = race_dist

        # Education
        if "education" in raw_dists:
            edu = raw_dists["education"]
            no_hs = edu.get("no_hs_diploma", 0.0)
            distributions[DIMENSION_EDUCATION] = {
                "No formal": no_hs * 0.3,
                "Primary": no_hs * 0.7,
                "Secondary": edu.get("hs_diploma_or_ged", 0.0),
                "Vocational": edu.get("some_college_or_associates", 0.0) * 0.15,
                "Some college": edu.get("some_college_or_associates", 0.0) * 0.55,
                "Associate": edu.get("some_college_or_associates", 0.0) * 0.30,
                "Bachelor": edu.get("bachelors", 0.0),
                "Master": edu.get("graduate_or_professional", 0.0) * 0.55,
                "Doctorate": edu.get("graduate_or_professional", 0.0) * 0.45,
            }

        # Household income -- remap from API helper's bins
        if "household_income" in raw_dists:
            inc = raw_dists["household_income"]
            under25 = inc.get("under_25k", 0.0)
            k25_50 = inc.get("25k_50k", 0.0)
            distributions[DIMENSION_INCOME] = {
                "<15K": under25 * 0.55,
                "15-25K": under25 * 0.45,
                "25-35K": k25_50 * 0.40,
                "35-50K": k25_50 * 0.60,
                "50-75K": inc.get("50k_75k", 0.0),
                "75-100K": inc.get("75k_100k", 0.0),
                "100-150K": inc.get("100k_150k", 0.0),
                "150-200K": inc.get("150k_200k", 0.0),
                "200K+": inc.get("200k_plus", 0.0),
            }

        # Employment
        if "employment" in raw_dists:
            emp = raw_dists["employment"]
            distributions[DIMENSION_EMPLOYMENT] = {
                "Employed": emp.get("employed", 0.0) + emp.get("armed_forces", 0.0),
                "Unemployed": emp.get("unemployed", 0.0),
                "Not in labor force": emp.get("not_in_labor_force", 0.0),
            }

        # Commute mode
        if "commute_mode" in raw_dists:
            com = raw_dists["commute_mode"]
            distributions[DIMENSION_COMMUTE] = {
                "Drive alone": com.get("drove_alone", 0.0),
                "Carpool": com.get("carpooled", 0.0),
                "Transit": com.get("public_transit", 0.0),
                "Walk": com.get("walked", 0.0),
                "Bike": com.get("bicycle", 0.0),
                "Work from home": com.get("work_from_home", 0.0),
                "Other": com.get("other", 0.0),
            }

        # Language
        if "language" in raw_dists:
            lang = raw_dists["language"]
            distributions[DIMENSION_LANGUAGE] = {
                "English only": lang.get("english_only", 0.0),
                "Spanish": lang.get("spanish", 0.0),
                "Asian languages": (
                    lang.get("chinese", 0.0)
                    + lang.get("tagalog", 0.0)
                    + lang.get("vietnamese", 0.0)
                    + lang.get("korean", 0.0)
                ),
                "Other": (
                    lang.get("arabic", 0.0)
                    + lang.get("other", 0.0)
                ),
            }

        # Housing tenure
        if "tenure" in raw_dists:
            ten = raw_dists["tenure"]
            distributions[DIMENSION_TENURE] = {
                "Own": ten.get("owner", 0.0),
                "Rent": ten.get("renter", 0.0),
            }

        # Internet access
        if "internet_access" in raw_dists:
            inet = raw_dists["internet_access"]
            distributions[DIMENSION_INTERNET] = {
                "Broadband": inet.get("broadband", 0.0),
                "Cellular only": inet.get("cellular_only", 0.0),
                "None": (
                    inet.get("no_access", 0.0)
                    + inet.get("no_subscription", 0.0)
                ),
            }

        # Veteran status
        if "veteran_status" in raw_dists:
            vet = raw_dists["veteran_status"]
            distributions[DIMENSION_VETERAN] = {
                "Veteran": vet.get("veteran", 0.0),
                "Non-veteran": vet.get("nonveteran", 0.0),
            }

        # Marital status
        if "marital_status" in raw_dists:
            mar = raw_dists["marital_status"]
            distributions[DIMENSION_MARITAL] = {
                "Never married": mar.get("never_married", 0.0),
                "Married": mar.get("married", 0.0),
                "Divorced": mar.get("divorced", 0.0),
                "Widowed": mar.get("widowed", 0.0),
                "Separated": mar.get("separated", 0.0) if "separated" in mar else 0.0,
            }

        # Normalize all distributions to ensure they sum to 1.0
        for dim_name in list(distributions.keys()):
            dist = distributions[dim_name]
            total = sum(dist.values())
            if total > 0 and abs(total - 1.0) > 1e-6:
                distributions[dim_name] = {
                    k: v / total for k, v in dist.items()
                }

        return distributions

    def _remap_age_distribution(
        self, age_raw: dict, profile: dict
    ) -> Dict[str, float]:
        """
        Remap the API helper's 8-bin age distribution to our 11-bin format.

        The API helper produces: under_18, 18_to_24, 25_to_34, 35_to_44,
        45_to_54, 55_to_64, 65_to_74, 75_plus.

        We need: Under 5, 5-12, 13-17, 18-24, 25-34, 35-44, 45-54,
        55-64, 65-74, 75-84, 85+.

        For the split of under_18 and 75_plus, we try to use the raw
        age-sex counts from the profile. If unavailable, we use
        national proportional splits.
        """
        under_18 = age_raw.get("under_18", 0.0)

        # Try to get finer splits from raw data
        cats = profile.get("categories", {})
        age_sex_data = cats.get("demographics_age_sex", {}).get("data", {})
        total_pop = age_sex_data.get("total_population")

        if total_pop and total_pop > 0:
            # Compute from raw counts
            def _sum_keys(*keys):
                return sum((age_sex_data.get(k, 0) or 0) for k in keys)

            under_5 = _sum_keys("male_under_5", "female_under_5") / total_pop
            age_5_9 = _sum_keys("male_5_to_9", "female_5_to_9") / total_pop
            age_10_14 = _sum_keys("male_10_to_14", "female_10_to_14") / total_pop
            age_15_17 = _sum_keys("male_15_to_17", "female_15_to_17") / total_pop

            # Split 10-14: 3/5 to 5-12, 2/5 to 13-17
            age_5_12 = age_5_9 + age_10_14 * 0.6
            age_13_17 = age_10_14 * 0.4 + age_15_17

            # 75+ split
            age_75_79 = _sum_keys("male_75_to_79", "female_75_to_79") / total_pop
            age_80_84 = _sum_keys("male_80_to_84", "female_80_to_84") / total_pop
            age_85_plus = _sum_keys("male_85_plus", "female_85_plus") / total_pop
            age_75_84 = age_75_79 + age_80_84

            return {
                "Under 5": under_5,
                "5-12": age_5_12,
                "13-17": age_13_17,
                "18-24": age_raw.get("18_to_24", 0.0),
                "25-34": age_raw.get("25_to_34", 0.0),
                "35-44": age_raw.get("35_to_44", 0.0),
                "45-54": age_raw.get("45_to_54", 0.0),
                "55-64": age_raw.get("55_to_64", 0.0),
                "65-74": age_raw.get("65_to_74", 0.0),
                "75-84": age_75_84,
                "85+": age_85_plus,
            }
        else:
            # Fallback: use national proportional splits
            # National: Under 5 ~32%, 5-12 ~42%, 13-17 ~26% of under-18
            p75 = age_raw.get("75_plus", 0.0)
            return {
                "Under 5": under_18 * 0.32,
                "5-12": under_18 * 0.42,
                "13-17": under_18 * 0.26,
                "18-24": age_raw.get("18_to_24", 0.0),
                "25-34": age_raw.get("25_to_34", 0.0),
                "35-44": age_raw.get("35_to_44", 0.0),
                "45-54": age_raw.get("45_to_54", 0.0),
                "55-64": age_raw.get("55_to_64", 0.0),
                "65-74": age_raw.get("65_to_74", 0.0),
                "75-84": p75 * 0.60,
                "85+": p75 * 0.40,
            }

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def get_distributions(
        self,
        block_group_id: str,
        dimensions: Optional[List[str]] = None,
    ) -> Dict[str, Dict[str, float]]:
        """
        Get probability distributions for a block group.

        This is the primary method for the sampler. It returns distributions
        in a format ready for weighted random sampling.

        Args:
            block_group_id: In cache mode, the archetype key (e.g.,
                "manhattan_ues"). In API mode, a 12-digit FIPS code
                (e.g., "360610138001").
            dimensions: Optional list of dimension names to return.
                If None, returns all available dimensions.

        Returns:
            Dict mapping dimension names to probability distributions.
            Example:
            {
                "age_bracket": {"Under 5": 0.04, "5-12": 0.05, ...},
                "sex": {"Male": 0.46, "Female": 0.54},
                "race_ethnicity": {"White": 0.76, "Black": 0.04, ...},
                ...
            }

        Raises:
            KeyError: If block_group_id is not found (cache mode).
            RuntimeError: If API call fails (API mode).
        """
        if self.mode == "cache":
            distributions = self._get_cache_distributions(block_group_id)
        else:
            distributions = self._get_api_distributions(block_group_id)

        # Filter to requested dimensions
        if dimensions is not None:
            distributions = {
                k: v for k, v in distributions.items()
                if k in dimensions
            }

        # Apply pseudocount smoothing and validate
        smoothed = {}
        for dim_name, dist in distributions.items():
            if self.pseudocount > 0:
                smoothed_dist = normalize_distribution(
                    dist, pseudocount=self.pseudocount
                )
            else:
                smoothed_dist = dist.copy()

            is_valid, errors = validate_distribution(smoothed_dist)
            if not is_valid:
                logger.warning(
                    "Distribution for '%s' has validation issues: %s. "
                    "Re-normalizing.",
                    dim_name,
                    "; ".join(errors),
                )
                total = sum(smoothed_dist.values())
                if total > 0:
                    smoothed_dist = {
                        k: v / total for k, v in smoothed_dist.items()
                    }
            smoothed[dim_name] = smoothed_dist

        return smoothed

    def _get_cache_distributions(
        self, block_group_id: str
    ) -> Dict[str, Dict[str, float]]:
        """Retrieve distributions from the local cache."""
        if block_group_id not in self._cache_data:
            available = ", ".join(sorted(self._cache_data.keys()))
            raise KeyError(
                f"Block group '{block_group_id}' not found in cache. "
                f"Available: {available}"
            )

        bg = self._cache_data[block_group_id]
        return dict(bg.get("distributions", {}))

    def _get_api_distributions(
        self, block_group_fips: str
    ) -> Dict[str, Dict[str, float]]:
        """Query the Census API and convert to distributions."""
        logger.info("Querying Census API for block group %s...", block_group_fips)
        profile = self._api_helper.get_block_group_profile(block_group_fips)
        return self._convert_api_profile_to_distributions(profile)

    def get_distribution(
        self,
        block_group_id: str,
        dimension: str,
    ) -> Dict[str, float]:
        """
        Get a single dimension's probability distribution.

        Convenience method that calls get_distributions() and extracts
        one dimension.

        Args:
            block_group_id: Block group identifier.
            dimension: Dimension name (e.g., "age_bracket").

        Returns:
            Probability distribution for the requested dimension.

        Raises:
            KeyError: If dimension is not available for this block group.
        """
        all_dists = self.get_distributions(
            block_group_id, dimensions=[dimension]
        )
        if dimension not in all_dists:
            raise KeyError(
                f"Dimension '{dimension}' not available for block group "
                f"'{block_group_id}'."
            )
        return all_dists[dimension]

    def get_block_group_summary(
        self, block_group_id: str
    ) -> Dict[str, Any]:
        """
        Get a human-readable summary of a block group's demographics.

        Args:
            block_group_id: Block group identifier.

        Returns:
            Dict with metadata and distribution summaries for each dimension.
        """
        if self.mode == "cache":
            bg = self._cache_data.get(block_group_id, {})
            meta = {
                "id": block_group_id,
                "name": bg.get("name", block_group_id),
                "description": bg.get("description", ""),
                "population": bg.get("population", 0),
                "mode": "cache",
            }
        else:
            meta = {
                "id": block_group_id,
                "fips": block_group_id,
                "mode": "api",
                "vintage": self.vintage,
            }

        dists = self.get_distributions(block_group_id)
        summaries = {}
        for dim_name, dist in dists.items():
            summaries[dim_name] = {
                "top_category": max(dist, key=dist.get) if dist else None,
                "top_probability": max(dist.values()) if dist else 0.0,
                "n_categories": len(dist),
                "stats": distribution_summary(dist),
            }

        meta["dimensions"] = summaries
        return meta

    def compare_block_groups(
        self,
        bg_id_1: str,
        bg_id_2: str,
        dimensions: Optional[List[str]] = None,
    ) -> Dict[str, Dict[str, float]]:
        """
        Compare two block groups across all dimensions using KL divergence.

        Args:
            bg_id_1: First block group identifier.
            bg_id_2: Second block group identifier.
            dimensions: Optional list of dimensions to compare.

        Returns:
            Dict mapping dimension names to comparison metrics:
            {
                "age_bracket": {
                    "kl_divergence_1_to_2": 0.15,
                    "kl_divergence_2_to_1": 0.12,
                    "jensen_shannon": 0.068,
                },
                ...
            }
        """
        from .distributions import kl_divergence

        dists_1 = self.get_distributions(bg_id_1, dimensions=dimensions)
        dists_2 = self.get_distributions(bg_id_2, dimensions=dimensions)

        common_dims = set(dists_1.keys()) & set(dists_2.keys())
        comparisons = {}

        for dim in sorted(common_dims):
            d1 = dists_1[dim]
            d2 = dists_2[dim]

            # Ensure both distributions have the same categories
            all_cats = set(d1.keys()) | set(d2.keys())
            d1_full = {c: d1.get(c, 1e-12) for c in all_cats}
            d2_full = {c: d2.get(c, 1e-12) for c in all_cats}

            # Re-normalize after filling in missing categories
            t1 = sum(d1_full.values())
            t2 = sum(d2_full.values())
            d1_full = {k: v / t1 for k, v in d1_full.items()}
            d2_full = {k: v / t2 for k, v in d2_full.items()}

            comparisons[dim] = {
                "kl_divergence_1_to_2": kl_divergence(d1_full, d2_full),
                "kl_divergence_2_to_1": kl_divergence(d2_full, d1_full),
                "jensen_shannon": kl_divergence(
                    d1_full, d2_full, symmetric=True
                ),
            }

        return comparisons

    def blend_with_prior(
        self,
        block_group_id: str,
        prior_weight: float = 0.1,
        dimensions: Optional[List[str]] = None,
    ) -> Dict[str, Dict[str, float]]:
        """
        Blend Census distributions with a uniform prior.

        This implements the pi_i(v|geo) prior from the MatrAIx formulation.
        A small uniform prior weight prevents any category from having
        zero probability, ensuring the sampler can always explore the
        full space.

        Args:
            block_group_id: Block group identifier.
            prior_weight: Weight given to the uniform prior (0.0 to 1.0).
                0.0 = pure Census, 1.0 = pure uniform. Default 0.1.
            dimensions: Optional list of dimensions.

        Returns:
            Blended distributions.
        """
        census_dists = self.get_distributions(
            block_group_id, dimensions=dimensions
        )

        blended = {}
        for dim_name, census_dist in census_dists.items():
            n_cats = len(census_dist)
            if n_cats == 0:
                continue

            uniform_prob = 1.0 / n_cats
            uniform_dist = {k: uniform_prob for k in census_dist}

            blended[dim_name] = merge_distributions(
                [census_dist, uniform_dist],
                weights=[1.0 - prior_weight, prior_weight],
            )

        return blended

    def get_sampling_weights(
        self,
        block_group_id: str,
        dimension: str,
    ) -> List[Tuple[str, float]]:
        """
        Get (category, probability) pairs sorted by probability descending.

        This is the format most convenient for weighted random sampling.

        Args:
            block_group_id: Block group identifier.
            dimension: Dimension name.

        Returns:
            List of (category_label, probability) tuples, sorted by
            probability descending.
        """
        dist = self.get_distribution(block_group_id, dimension)
        return sorted(dist.items(), key=lambda x: -x[1])

    def available_dimensions(
        self, block_group_id: str
    ) -> List[str]:
        """
        List dimensions available for a given block group.

        Args:
            block_group_id: Block group identifier.

        Returns:
            Sorted list of dimension names.
        """
        dists = self.get_distributions(block_group_id)
        return sorted(dists.keys())


# ---------------------------------------------------------------------------
# Module-level convenience functions
# ---------------------------------------------------------------------------

def get_cached_distributions(
    archetype: str,
    pseudocount: float = 0.001,
) -> Dict[str, Dict[str, float]]:
    """
    One-call convenience: get distributions for a cached archetype.

    Args:
        archetype: Block group archetype key (e.g., "manhattan_ues").
        pseudocount: Smoothing constant.

    Returns:
        Dict of distributions keyed by dimension name.
    """
    provider = CensusDataProvider(mode="cache", pseudocount=pseudocount)
    return provider.get_distributions(archetype)


def list_archetypes() -> List[Dict[str, str]]:
    """List all available cached block group archetypes."""
    provider = CensusDataProvider(mode="cache")
    return provider.list_cached_block_groups()
