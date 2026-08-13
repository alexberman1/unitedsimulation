"""Main validation runner for GeoPersona.

Loads schema, sample block group data, creates both samplers (GeoPersona
Census-conditioned + MatrAIx uniform baseline), generates personas, and
runs all validation tests.

Usage:
    python -m unitedsimulation.validation.run_validation

Results are written to /home/claude/unitedsimulation/results/.
"""

from __future__ import annotations

import json
import os
import random
import sys
import time
from collections import OrderedDict
from typing import Any, Dict, List, Optional, Tuple

# ---------------------------------------------------------------------------
# Ensure the package root is importable.
# ---------------------------------------------------------------------------
_PACKAGE_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PACKAGE_ROOT not in sys.path:
    sys.path.insert(0, os.path.dirname(_PACKAGE_ROOT))

from unitedsimulation.engine.sampler import GeographicPersonaSamplerWithPriors
from unitedsimulation.engine.baseline import UniformPersonaSampler
from unitedsimulation.validation.distribution_fidelity import (
    DistributionFidelityTest,
    format_fidelity_table,
)
from unitedsimulation.validation.geographic_coherence import (
    GeographicCoherenceTest,
    format_coherence_table,
)
from unitedsimulation.validation.comparison_report import (
    generate_report,
    save_report,
    save_results_json,
)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

N_PERSONAS = 500
SEED = 42
RESULTS_DIR = os.path.join(os.path.dirname(_PACKAGE_ROOT), "unitedsimulation", "results")
DATA_DIR = os.path.join(_PACKAGE_ROOT, "data")
SCHEMA_DIR = os.path.join(_PACKAGE_ROOT, "schema")


# ---------------------------------------------------------------------------
# Schema construction
# ---------------------------------------------------------------------------
# The samplers need a schema dict with {"dimensions": [{"id": ..., "values": [...]}, ...]}.
# We construct a minimal schema containing all geo-conditioned dimensions
# plus the DAG-constrained dimensions with their MatrAIx value sets.
# ---------------------------------------------------------------------------

DIMENSION_VALUES: Dict[str, List[str]] = OrderedDict([
    ("age_bracket", [
        "Under 5", "5-12", "13-17", "18-24", "25-34",
        "35-44", "45-54", "55-64", "65-74", "75-84", "85+",
    ]),
    ("life_stage", [
        "Student", "Early career", "Parent of young kids",
        "Mid-life", "Career change", "Empty nester", "Retirement",
    ]),
    ("seniority", [
        "Student / intern", "Entry", "Mid", "Senior",
        "Lead / Principal", "Manager", "Director", "VP", "Retired",
    ]),
    ("years_experience", ["0-2", "3-5", "6-10", "11-20", "20+"]),
    ("highest_education", [
        "No formal", "Primary", "Secondary", "Vocational / cert",
        "Some college", "Associate's", "Bachelor's", "Master's",
        "Doctorate", "Postdoc",
    ]),
    ("gender_identity", [
        "Man", "Woman", "Non-binary", "Self-described", "Prefer not to say",
    ]),
    ("demo_ethnicity_broad", [
        "White / European", "Black / African", "Hispanic / Latino",
        "East Asian", "South Asian", "Southeast Asian", "Middle Eastern",
        "Indigenous", "Pacific Islander", "Multiracial",
    ]),
    ("socioeconomic_band", [
        "Low income", "Lower-middle", "Middle",
        "Upper-middle", "High income",
    ]),
    ("demo_employment_status", [
        "Full-time", "Part-time", "Self-employed", "Gig / freelance",
        "Student", "Unemployed", "Retired", "Homemaker",
    ]),
    ("domain", [
        "Software & AI", "Healthcare & Medicine", "Education",
        "Finance & Economics", "Engineering", "Manufacturing",
        "Business & Management", "Agriculture", "Hospitality",
        "Skilled Trades", "Public Sector", "Law & Policy",
        "Natural Sciences", "Social Sciences", "Arts & Humanities",
        "Media & Journalism",
    ]),
    ("lstyle_commute_mode", [
        "Car", "Public transit", "Bike", "Walk", "Remote", "Rideshare",
    ]),
    ("primary_language", [
        "English", "Spanish", "Mandarin", "Hindi", "Arabic", "French",
        "Portuguese", "Bengali", "Russian", "Japanese", "German", "Swahili",
    ]),
    ("english_proficiency", [
        "Native", "Fluent (C1-C2)", "Intermediate (B1-B2)",
        "Basic (A1-A2)", "None",
    ]),
    ("demo_housing_status", [
        "Own outright", "Mortgage", "Renting",
        "Living with family", "Shared housing", "Temporary / transitional",
    ]),
    ("demo_marital_status", [
        "Single", "In a relationship", "Engaged", "Married",
        "Domestic partnership", "Separated", "Divorced", "Widowed",
    ]),
    ("health_insurance_status", [
        "Comprehensive", "Basic", "Minimal", "Uninsured",
    ]),
    ("demo_veteran_status", [
        "Civilian", "Active duty", "Reserve / guard",
        "Veteran", "Military family",
    ]),
    ("lstyle_device_ecosystem", [
        "Apple", "Android/Google", "Windows", "Mixed", "Linux",
    ]),
    ("demo_household_income", [
        "<$25k", "$25k-50k", "$50k-100k", "$100k-200k", "$200k+",
    ]),
    ("lstyle_household_size", [
        "Lives alone", "2 people", "3-4 people", "5+ people", "Communal",
    ]),
    ("urbanicity", [
        "Dense urban", "Suburban", "Small town", "Rural", "Nomadic / remote",
    ]),
])

# The set of dimensions that receive Census conditioning.
GEO_CONDITIONED_DIMS: List[str] = [
    "age_bracket",
    "gender_identity",
    "demo_ethnicity_broad",
    "highest_education",
    "socioeconomic_band",
    "demo_employment_status",
    "domain",
    "lstyle_commute_mode",
    "primary_language",
    "english_proficiency",
    "demo_housing_status",
    "demo_marital_status",
    "health_insurance_status",
    "demo_veteran_status",
    "lstyle_device_ecosystem",
    "demo_household_income",
    "lstyle_household_size",
    "urbanicity",
]


def build_schema() -> Dict[str, Any]:
    """Build a minimal schema dict for the samplers."""
    dims = []
    for dim_id, values in DIMENSION_VALUES.items():
        dims.append({"id": dim_id, "values": values})
    return {"dimensions": dims}


def build_dag() -> Dict[str, Any]:
    """Build DAG structure for samplers."""
    return {
        "constrained_dimensions": [
            "age_bracket", "life_stage", "seniority",
            "years_experience", "highest_education",
        ],
    }


# ---------------------------------------------------------------------------
# Census distribution mapping
# ---------------------------------------------------------------------------
# The sample_block_groups.json uses simplified keys and values.  The samplers
# expect distributions keyed by MatrAIx dimension IDs with MatrAIx values.
# This mapping layer converts between the two.
# ---------------------------------------------------------------------------

def _map_by_key_sum(src: Dict[str, float],
                    mapping: Dict[str, List[str]]) -> Dict[str, float]:
    """Map source distribution to target by summing source values.

    Parameters
    ----------
    src : dict
        Source distribution {source_value: probability}.
    mapping : dict
        target_value -> [source_values_to_sum].

    Returns
    -------
    dict  target_value -> probability (renormalized).
    """
    result: Dict[str, float] = {}
    for target_val, source_vals in mapping.items():
        result[target_val] = sum(src.get(sv, 0.0) for sv in source_vals)
    total = sum(result.values())
    if total > 0:
        result = {k: v / total for k, v in result.items()}
    return result


def _map_proportional_split(src: Dict[str, float],
                            mapping: Dict[str, Tuple[List[str], float]]) -> Dict[str, float]:
    """Map source distribution with proportional splits.

    Parameters
    ----------
    mapping : dict
        target_value -> ([source_values], multiplier).
        The multiplier determines what fraction of the source values
        is assigned to this target.
    """
    result: Dict[str, float] = {}
    for target_val, (source_vals, mult) in mapping.items():
        result[target_val] = sum(src.get(sv, 0.0) for sv in source_vals) * mult
    total = sum(result.values())
    if total > 0:
        result = {k: v / total for k, v in result.items()}
    return result


def map_block_group_distributions(
    raw_dists: Dict[str, Dict[str, float]],
) -> Dict[str, Dict[str, float]]:
    """Convert sample_block_groups.json distributions to MatrAIx dimension
    ID and value format.

    Parameters
    ----------
    raw_dists : dict
        The "distributions" dict from a block group entry in
        sample_block_groups.json.

    Returns
    -------
    dict  dimension_id -> {matraix_value: probability}
    """
    mapped: Dict[str, Dict[str, float]] = {}

    # -- age_bracket: values match directly --
    if "age_bracket" in raw_dists:
        mapped["age_bracket"] = dict(raw_dists["age_bracket"])

    # -- gender_identity: sex -> gender_identity with small non-binary priors --
    if "sex" in raw_dists:
        sex = raw_dists["sex"]
        nb_prior = 0.02  # Combined non-binary + self-described + prefer-not-to-say
        scale = 1.0 - nb_prior
        mapped["gender_identity"] = {
            "Man": sex.get("Male", 0.5) * scale,
            "Woman": sex.get("Female", 0.5) * scale,
            "Non-binary": 0.012,
            "Self-described": 0.005,
            "Prefer not to say": 0.003,
        }

    # -- demo_ethnicity_broad: race_ethnicity mapping --
    if "race_ethnicity" in raw_dists:
        re = raw_dists["race_ethnicity"]
        asian_total = re.get("Asian", 0.0)
        mapped["demo_ethnicity_broad"] = {
            "White / European": re.get("White", 0.0),
            "Black / African": re.get("Black", 0.0),
            "Hispanic / Latino": re.get("Hispanic", 0.0),
            "East Asian": asian_total * 0.50,
            "South Asian": asian_total * 0.30,
            "Southeast Asian": asian_total * 0.20,
            "Middle Eastern": re.get("Other", 0.0) * 0.5,
            "Indigenous": re.get("Native American", 0.0),
            "Pacific Islander": re.get("Other", 0.0) * 0.5,
            "Multiracial": re.get("Two+", 0.0),
        }
        # Renormalize.
        total = sum(mapped["demo_ethnicity_broad"].values())
        if total > 0:
            mapped["demo_ethnicity_broad"] = {
                k: v / total for k, v in mapped["demo_ethnicity_broad"].items()
            }

    # -- highest_education: education mapping --
    if "education" in raw_dists:
        edu = raw_dists["education"]
        mapped["highest_education"] = {
            "No formal": edu.get("No formal", 0.0),
            "Primary": edu.get("Primary", 0.0),
            "Secondary": edu.get("Secondary", 0.0),
            "Vocational / cert": edu.get("Vocational", 0.0),
            "Some college": edu.get("Some college", 0.0),
            "Associate's": edu.get("Associate", 0.0),
            "Bachelor's": edu.get("Bachelor", 0.0),
            "Master's": edu.get("Master", 0.0),
            "Doctorate": edu.get("Doctorate", 0.0),
            "Postdoc": edu.get("Doctorate", 0.0) * 0.05,
        }
        total = sum(mapped["highest_education"].values())
        if total > 0:
            mapped["highest_education"] = {
                k: v / total for k, v in mapped["highest_education"].items()
            }

    # -- socioeconomic_band: household_income aggregation --
    if "household_income" in raw_dists:
        inc = raw_dists["household_income"]
        mapped["socioeconomic_band"] = {
            "Low income": (
                inc.get("<15K", 0) + inc.get("15-25K", 0) + inc.get("25-35K", 0)
            ),
            "Lower-middle": inc.get("35-50K", 0),
            "Middle": inc.get("50-75K", 0) + inc.get("75-100K", 0),
            "Upper-middle": inc.get("100-150K", 0) + inc.get("150-200K", 0),
            "High income": inc.get("200K+", 0),
        }
        total = sum(mapped["socioeconomic_band"].values())
        if total > 0:
            mapped["socioeconomic_band"] = {
                k: v / total for k, v in mapped["socioeconomic_band"].items()
            }

    # -- demo_household_income --
    if "household_income" in raw_dists:
        inc = raw_dists["household_income"]
        mapped["demo_household_income"] = {
            "<$25k": inc.get("<15K", 0) + inc.get("15-25K", 0),
            "$25k-50k": inc.get("25-35K", 0) + inc.get("35-50K", 0),
            "$50k-100k": inc.get("50-75K", 0) + inc.get("75-100K", 0),
            "$100k-200k": inc.get("100-150K", 0) + inc.get("150-200K", 0),
            "$200k+": inc.get("200K+", 0),
        }
        total = sum(mapped["demo_household_income"].values())
        if total > 0:
            mapped["demo_household_income"] = {
                k: v / total for k, v in mapped["demo_household_income"].items()
            }

    # -- demo_employment_status: employment split --
    if "employment" in raw_dists:
        emp = raw_dists["employment"]
        employed = emp.get("Employed", 0.0)
        unemployed = emp.get("Unemployed", 0.0)
        nilf = emp.get("Not in labor force", 0.0)
        mapped["demo_employment_status"] = {
            "Full-time": employed * 0.78,
            "Part-time": employed * 0.14,
            "Self-employed": employed * 0.06,
            "Gig / freelance": employed * 0.02,
            "Student": nilf * 0.25,
            "Unemployed": unemployed,
            "Retired": nilf * 0.45,
            "Homemaker": nilf * 0.30,
        }
        total = sum(mapped["demo_employment_status"].values())
        if total > 0:
            mapped["demo_employment_status"] = {
                k: v / total for k, v in mapped["demo_employment_status"].items()
            }

    # -- domain: industry mapping --
    if "industry" in raw_dists:
        ind = raw_dists["industry"]
        info = ind.get("Information/Media", 0) + ind.get("Information/Tech", 0)
        prof = ind.get("Professional services", 0)
        arts_ent = ind.get("Arts/Entertainment", 0)
        edu_health = ind.get("Education", 0) + ind.get("Healthcare", 0)
        wrt = ind.get("Wholesale/Retail/Transport", 0)
        mapped["domain"] = {
            "Software & AI": info * 0.6,
            "Healthcare & Medicine": ind.get("Healthcare", 0),
            "Education": ind.get("Education", 0),
            "Finance & Economics": ind.get("Finance", 0),
            "Engineering": prof * 0.30,
            "Manufacturing": ind.get("Manufacturing", 0),
            "Business & Management": prof * 0.40 + wrt * 0.3,
            "Agriculture": ind.get("Agriculture", 0),
            "Hospitality": arts_ent * 0.5 + wrt * 0.2,
            "Skilled Trades": ind.get("Construction", 0),
            "Public Sector": ind.get("Public administration", 0),
            "Law & Policy": prof * 0.15,
            "Natural Sciences": prof * 0.10,
            "Social Sciences": prof * 0.05,
            "Arts & Humanities": arts_ent * 0.5,
            "Media & Journalism": info * 0.4,
        }
        # Add residual from Other and remaining Wholesale/Retail/Transport
        residual = ind.get("Other", 0) + wrt * 0.5
        mapped["domain"]["Business & Management"] += residual * 0.5
        mapped["domain"]["Hospitality"] += residual * 0.3
        mapped["domain"]["Skilled Trades"] += residual * 0.2

        total = sum(mapped["domain"].values())
        if total > 0:
            mapped["domain"] = {k: v / total for k, v in mapped["domain"].items()}

    # -- lstyle_commute_mode --
    if "commute_mode" in raw_dists:
        cm = raw_dists["commute_mode"]
        mapped["lstyle_commute_mode"] = {
            "Car": cm.get("Drive alone", 0) + cm.get("Carpool", 0),
            "Public transit": cm.get("Transit", 0),
            "Bike": cm.get("Bike", 0),
            "Walk": cm.get("Walk", 0),
            "Remote": cm.get("Work from home", 0),
            "Rideshare": cm.get("Other", 0),
        }
        total = sum(mapped["lstyle_commute_mode"].values())
        if total > 0:
            mapped["lstyle_commute_mode"] = {
                k: v / total for k, v in mapped["lstyle_commute_mode"].items()
            }

    # -- primary_language --
    if "language" in raw_dists:
        lang = raw_dists["language"]
        asian_lang = lang.get("Asian languages", 0.0)
        other_lang = lang.get("Other", 0.0)
        mapped["primary_language"] = {
            "English": lang.get("English only", 0.0),
            "Spanish": lang.get("Spanish", 0.0),
            "Mandarin": asian_lang * 0.40,
            "Hindi": other_lang * 0.15,
            "Arabic": other_lang * 0.10,
            "French": other_lang * 0.12,
            "Portuguese": other_lang * 0.08,
            "Bengali": other_lang * 0.05,
            "Russian": other_lang * 0.10,
            "Japanese": asian_lang * 0.15,
            "German": other_lang * 0.10,
            "Swahili": other_lang * 0.02,
        }
        # Remaining Asian languages go to other categories.
        remaining_asian = asian_lang * 0.45
        mapped["primary_language"]["Mandarin"] += remaining_asian * 0.4
        mapped["primary_language"]["Japanese"] += remaining_asian * 0.3
        mapped["primary_language"]["Hindi"] += remaining_asian * 0.3

        total = sum(mapped["primary_language"].values())
        if total > 0:
            mapped["primary_language"] = {
                k: v / total for k, v in mapped["primary_language"].items()
            }

    # -- english_proficiency --
    if "english_proficiency" in raw_dists:
        ep = raw_dists["english_proficiency"]
        mapped["english_proficiency"] = {
            "Native": ep.get("Native/fluent", 0.0),
            "Fluent (C1-C2)": ep.get("Well", 0.0),
            "Intermediate (B1-B2)": ep.get("Not well", 0.0) * 0.6,
            "Basic (A1-A2)": ep.get("Not well", 0.0) * 0.4,
            "None": ep.get("Not at all", 0.0),
        }
        total = sum(mapped["english_proficiency"].values())
        if total > 0:
            mapped["english_proficiency"] = {
                k: v / total for k, v in mapped["english_proficiency"].items()
            }

    # -- demo_housing_status --
    if "housing_tenure" in raw_dists:
        ht = raw_dists["housing_tenure"]
        own = ht.get("Own", 0.0)
        rent = ht.get("Rent", 0.0)
        mapped["demo_housing_status"] = {
            "Own outright": own * 0.40,
            "Mortgage": own * 0.60,
            "Renting": rent * 0.75,
            "Living with family": rent * 0.12,
            "Shared housing": rent * 0.10,
            "Temporary / transitional": rent * 0.03,
        }
        total = sum(mapped["demo_housing_status"].values())
        if total > 0:
            mapped["demo_housing_status"] = {
                k: v / total for k, v in mapped["demo_housing_status"].items()
            }

    # -- demo_marital_status --
    if "marital_status" in raw_dists:
        ms = raw_dists["marital_status"]
        never_m = ms.get("Never married", 0.0)
        mapped["demo_marital_status"] = {
            "Single": never_m * 0.67,
            "In a relationship": never_m * 0.27,
            "Engaged": never_m * 0.06,
            "Married": ms.get("Married", 0.0),
            "Domestic partnership": ms.get("Married", 0.0) * 0.05,
            "Separated": ms.get("Separated", 0.0),
            "Divorced": ms.get("Divorced", 0.0),
            "Widowed": ms.get("Widowed", 0.0),
        }
        total = sum(mapped["demo_marital_status"].values())
        if total > 0:
            mapped["demo_marital_status"] = {
                k: v / total for k, v in mapped["demo_marital_status"].items()
            }

    # -- health_insurance_status --
    if "health_insurance" in raw_dists:
        hi = raw_dists["health_insurance"]
        mapped["health_insurance_status"] = {
            "Comprehensive": hi.get("Private", 0) + hi.get("Both", 0) * 0.7,
            "Basic": hi.get("Public", 0) + hi.get("Both", 0) * 0.3,
            "Minimal": 0.02,  # Small residual.
            "Uninsured": hi.get("None", 0),
        }
        total = sum(mapped["health_insurance_status"].values())
        if total > 0:
            mapped["health_insurance_status"] = {
                k: v / total for k, v in mapped["health_insurance_status"].items()
            }

    # -- demo_veteran_status --
    if "veteran_status" in raw_dists:
        vs = raw_dists["veteran_status"]
        vet = vs.get("Veteran", 0.0)
        non_vet = vs.get("Non-veteran", 0.0)
        mapped["demo_veteran_status"] = {
            "Civilian": non_vet * 0.94,
            "Active duty": non_vet * 0.01,
            "Reserve / guard": non_vet * 0.015,
            "Veteran": vet,
            "Military family": non_vet * 0.035,
        }
        total = sum(mapped["demo_veteran_status"].values())
        if total > 0:
            mapped["demo_veteran_status"] = {
                k: v / total for k, v in mapped["demo_veteran_status"].items()
            }

    # -- lstyle_device_ecosystem: derived from internet_access + income --
    if "internet_access" in raw_dists:
        ia = raw_dists["internet_access"]
        broadband = ia.get("Broadband", 0.5)
        cell_only = ia.get("Cellular only", 0.2)
        no_internet = ia.get("None", 0.1)

        # Higher broadband -> more Apple/Mixed; cell-only -> more Android.
        mapped["lstyle_device_ecosystem"] = {
            "Apple": broadband * 0.30,
            "Android/Google": cell_only * 0.70 + broadband * 0.15 + no_internet * 0.3,
            "Windows": broadband * 0.30 + no_internet * 0.1,
            "Mixed": broadband * 0.22,
            "Linux": broadband * 0.03,
        }
        total = sum(mapped["lstyle_device_ecosystem"].values())
        if total > 0:
            mapped["lstyle_device_ecosystem"] = {
                k: v / total for k, v in mapped["lstyle_device_ecosystem"].items()
            }

    # -- lstyle_household_size: estimated from marital status + tenure --
    # Real Census data has housing_tenure (own/rent) and marital_status but
    # not housing_type.  Derive household size from marital + tenure signals.
    if "marital_status" in raw_dists:
        ms = raw_dists["marital_status"]
        ht = raw_dists.get("housing_tenure", {})
        single_frac = ms.get("Never married", 0.3)
        married_frac = ms.get("Married", 0.3)
        rent_frac = ht.get("Rent", 0.5)
        own_frac = ht.get("Own", 0.5)

        # Simple model: more singles + renters -> more living alone;
        # more married + owners -> more 3-4 person households.
        mapped["lstyle_household_size"] = {
            "Lives alone": single_frac * 0.45 + rent_frac * 0.15,
            "2 people": 0.22 + married_frac * 0.08,
            "3-4 people": married_frac * 0.50 + own_frac * 0.15,
            "5+ people": own_frac * 0.08 + 0.04,
            "Communal": rent_frac * 0.02 + 0.01,
        }
        total = sum(mapped["lstyle_household_size"].values())
        if total > 0:
            mapped["lstyle_household_size"] = {
                k: v / total for k, v in mapped["lstyle_household_size"].items()
            }

    # -- urbanicity: derive from commute mode + tenure --
    if "commute_mode" in raw_dists:
        cm = raw_dists["commute_mode"]
        ht = raw_dists.get("housing_tenure", {})
        transit = cm.get("Transit", 0.0)
        walk = cm.get("Walk", 0.0)
        bike = cm.get("Bike", 0.0)
        drive = cm.get("Drive alone", 0.0)
        carpool = cm.get("Carpool", 0.0)
        wfh = cm.get("Work from home", 0.0)
        rent_frac = ht.get("Rent", 0.5)

        # Transit/walk/bike signal dense urban; drive signals suburban/rural.
        mapped["urbanicity"] = {
            "Dense urban": (transit + walk + bike) * 0.55 + rent_frac * 0.15,
            "Suburban": (drive + carpool) * 0.30 + 0.05,
            "Small town": drive * 0.10 + 0.05,
            "Rural": drive * 0.15 + wfh * 0.15 + (1.0 - rent_frac) * 0.05,
            "Nomadic / remote": 0.02,
        }
        total = sum(mapped["urbanicity"].values())
        if total > 0:
            mapped["urbanicity"] = {
                k: v / total for k, v in mapped["urbanicity"].items()
            }

    return mapped


def prepare_block_group_data(
    bg_entry: Dict[str, Any],
    joint_data: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Convert a sample_block_groups.json entry into the format expected
    by GeographicPersonaSamplerWithPriors.generate_persona().

    Returns a dict with keys: "fips", "distributions", "geo_context",
    and optionally "joint_tables" for copula-constrained sampling.

    Parameters
    ----------
    bg_entry : dict
        Entry from sample_block_groups.json.
    joint_data : dict, optional
        B19037 joint table data for this block group, containing
        "conditional_income_given_age" mapping.
    """
    fips = bg_entry.get("fips", bg_entry.get("fips_example", "000000000000"))
    raw_dists = bg_entry.get("distributions", {})
    mapped_dists = map_block_group_distributions(raw_dists)

    result = {
        "fips": fips,
        "distributions": mapped_dists,
        "geo_context": {},  # No supplementary data in sample set.
    }

    # Add copula constraints from joint tables if available.
    if joint_data:
        joint_tables = {}
        cond = joint_data.get("conditional_income_given_age")
        if cond:
            joint_tables["B19037"] = cond
        if joint_tables:
            result["joint_tables"] = joint_tables

    return result


# ---------------------------------------------------------------------------
# Main validation runner
# ---------------------------------------------------------------------------

def run_validation() -> None:
    """Execute the full validation pipeline."""
    print("=" * 70)
    print("GeoPersona Validation Framework")
    print("=" * 70)
    print()

    # Ensure results directory exists.
    os.makedirs(RESULTS_DIR, exist_ok=True)

    # Load sample block groups.
    bg_path = os.path.join(DATA_DIR, "sample_block_groups.json")
    print(f"Loading sample block groups from {bg_path} ...")
    with open(bg_path) as f:
        bg_data = json.load(f)

    block_groups = bg_data.get("block_groups", {})
    bg_ids = list(block_groups.keys())
    print(f"  Found {len(bg_ids)} block groups: {', '.join(bg_ids)}")
    print()

    # Load census mapping (used by sampler constructor).
    cm_path = os.path.join(SCHEMA_DIR, "census_mapping.json")
    with open(cm_path) as f:
        census_mapping = json.load(f)

    # Load DAG.
    dag_path = os.path.join(SCHEMA_DIR, "extended_dag.json")
    with open(dag_path) as f:
        dag = json.load(f)

    # Build schema and samplers.
    schema = build_schema()
    simple_dag = build_dag()

    print("Initializing samplers ...")
    geo_sampler = GeographicPersonaSamplerWithPriors(
        schema=schema, dag=dag, census_mapping=census_mapping,
    )
    uni_sampler = UniformPersonaSampler(schema=schema, dag=simple_dag)
    print("  GeoPersona (Census-conditioned) sampler: ready")
    print("  Uniform (MatrAIx-style) baseline sampler: ready")
    print()

    # ---------------------------------------------------------------
    # Generate personas for each block group
    # ---------------------------------------------------------------
    rng_geo = random.Random(SEED)
    rng_uni = random.Random(SEED)

    geo_personas_by_bg: Dict[str, List[Dict[str, str]]] = {}
    uni_personas_by_bg: Dict[str, List[Dict[str, str]]] = {}
    bg_census_dists: Dict[str, Dict[str, Dict[str, float]]] = {}

    print(f"Generating {N_PERSONAS} personas per block group per method ...")
    t_start = time.time()

    for bg_id in bg_ids:
        bg_entry = block_groups[bg_id]
        bg_data_prepared = prepare_block_group_data(bg_entry)
        bg_census_dists[bg_id] = bg_data_prepared["distributions"]

        # GeoPersona: Census-conditioned.
        geo_personas = geo_sampler.generate_batch(
            bg_data_prepared, n=N_PERSONAS, rng=rng_geo,
        )
        geo_personas_by_bg[bg_id] = geo_personas

        # Uniform: MatrAIx-style.
        uni_personas = uni_sampler.generate_batch(
            n=N_PERSONAS, rng=rng_uni,
        )
        uni_personas_by_bg[bg_id] = uni_personas

        print(f"  {bg_id}: {len(geo_personas)} geo + {len(uni_personas)} uniform")

    elapsed = time.time() - t_start
    total_personas = len(bg_ids) * N_PERSONAS * 2
    print(f"  Generated {total_personas} total personas in {elapsed:.1f}s")
    print()

    # ---------------------------------------------------------------
    # Test 1: Distribution Fidelity (per block group)
    # ---------------------------------------------------------------
    print("Running distribution fidelity tests ...")
    fidelity_results: Dict[str, Dict[str, Any]] = {}

    for bg_id in bg_ids:
        census_dists = bg_census_dists[bg_id]
        fidelity_test = DistributionFidelityTest(census_dists)

        # Only test dimensions present in Census distributions.
        testable_dims = [
            d for d in GEO_CONDITIONED_DIMS if d in census_dists
        ]

        result = fidelity_test.evaluate(
            geo_personas=geo_personas_by_bg[bg_id],
            uniform_personas=uni_personas_by_bg[bg_id],
            dimensions=testable_dims,
        )
        fidelity_results[bg_id] = result

        s = result.get("summary", {})
        gs = s.get("unitedsimulation", {})
        us = s.get("uniform", {})
        print(
            f"  {bg_id}: KL(Geo)={gs.get('mean_kl', 0):.4f}  "
            f"KL(Uni)={us.get('mean_kl', 0):.4f}  "
            f"Chi2-pass: {gs.get('dims_matching_census', 0)}/"
            f"{s.get('n_dimensions_tested', 0)} (Geo) vs "
            f"{us.get('dims_matching_census', 0)}/"
            f"{s.get('n_dimensions_tested', 0)} (Uni)"
        )

    print()

    # ---------------------------------------------------------------
    # Test 2: Geographic Coherence (across block groups)
    # ---------------------------------------------------------------
    print("Running geographic coherence tests ...")

    # Only test dimensions present in all block groups' Census dists.
    common_dims = set(GEO_CONDITIONED_DIMS)
    for bg_id in bg_ids:
        common_dims &= set(bg_census_dists[bg_id].keys())
    common_dims_list = sorted(common_dims)

    coherence_test = GeographicCoherenceTest(
        block_group_ids=bg_ids,
        dimensions=common_dims_list,
    )

    coherence_results = coherence_test.evaluate(
        geo_personas_by_bg=geo_personas_by_bg,
        uniform_personas_by_bg=uni_personas_by_bg,
    )

    cs = coherence_results.get("summary", {})
    geo_cs = cs.get("unitedsimulation", {})
    uni_cs = cs.get("uniform", {})
    print(
        f"  Mean Cramer's V: Geo={geo_cs.get('mean_cramers_v', 0):.4f}  "
        f"Uni={uni_cs.get('mean_cramers_v', 0):.4f}"
    )
    print(
        f"  Mean between-group TV: Geo={geo_cs.get('mean_between_tv', 0):.4f}  "
        f"Uni={uni_cs.get('mean_between_tv', 0):.4f}"
    )
    print()

    # ---------------------------------------------------------------
    # Print formatted tables to stdout
    # ---------------------------------------------------------------
    print("=" * 70)
    print("DISTRIBUTION FIDELITY (first block group detail)")
    print("=" * 70)
    first_bg = bg_ids[0]
    print(f"\nBlock group: {first_bg}")
    print(format_fidelity_table(fidelity_results[first_bg]))
    print()

    print("=" * 70)
    print("GEOGRAPHIC COHERENCE (all block groups)")
    print("=" * 70)
    print()
    print(format_coherence_table(coherence_results))
    print()

    # ---------------------------------------------------------------
    # Generate and save comparison report
    # ---------------------------------------------------------------
    config = {
        "n_personas": N_PERSONAS,
        "n_block_groups": len(bg_ids),
        "seed": SEED,
        "n_geo_dims": len(GEO_CONDITIONED_DIMS),
        "block_groups": bg_ids,
    }

    print("Generating comparison report ...")
    report = generate_report(fidelity_results, coherence_results, config)

    report_path = os.path.join(RESULTS_DIR, "comparison_report.md")
    save_report(report, report_path)
    print(f"  Report saved to {report_path}")

    json_path = os.path.join(RESULTS_DIR, "validation_results.json")
    save_results_json(fidelity_results, coherence_results, config, json_path)
    print(f"  Raw results saved to {json_path}")

    # ---------------------------------------------------------------
    # Summary
    # ---------------------------------------------------------------
    print()
    print("=" * 70)
    print("VALIDATION COMPLETE")
    print("=" * 70)

    # Aggregate final statistics.
    all_geo_kl = []
    all_uni_kl = []
    geo_pass_total = 0
    uni_pass_total = 0
    n_tests = 0
    for bg_id, res in fidelity_results.items():
        for r in res.get("per_dimension", []):
            all_geo_kl.append(r["unitedsimulation"]["kl_divergence"])
            all_uni_kl.append(r["uniform"]["kl_divergence"])
            if r["unitedsimulation"]["matches_census"]:
                geo_pass_total += 1
            if r["uniform"]["matches_census"]:
                uni_pass_total += 1
            n_tests += 1

    def _mean(xs):
        return sum(xs) / len(xs) if xs else 0.0

    geo_mean = _mean(all_geo_kl)
    uni_mean = _mean(all_uni_kl)
    kl_ratio = uni_mean / max(geo_mean, 1e-12)

    print(f"\n  Mean KL divergence:  GeoPersona={geo_mean:.4f}  "
          f"Uniform={uni_mean:.4f}  ({kl_ratio:.1f}x lower)")
    print(f"  Chi-squared pass:    GeoPersona={geo_pass_total}/{n_tests}  "
          f"Uniform={uni_pass_total}/{n_tests}")
    print(f"  Cramer's V:          GeoPersona={geo_cs.get('mean_cramers_v', 0):.4f}  "
          f"Uniform={uni_cs.get('mean_cramers_v', 0):.4f}")
    print(f"\n  Results in: {RESULTS_DIR}/")
    print()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    run_validation()
