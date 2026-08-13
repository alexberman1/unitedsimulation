"""
GeoPersona Configuration
========================
Central configuration for the GeoPersona pipeline.
Set your Census API key and adjust parameters here.
"""

import os
from pathlib import Path

# ---------------------------------------------------------------------------
# Census API
# ---------------------------------------------------------------------------
CENSUS_API_KEY = os.environ.get("CENSUS_API_KEY", "")
CENSUS_BASE_URL = "https://api.census.gov/data"
CENSUS_DATASET = "acs/acs5"
CENSUS_YEAR = 2022

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
SCHEMA_DIR = PROJECT_ROOT / "schema"
RESULTS_DIR = PROJECT_ROOT / "results"
CACHE_DIR = DATA_DIR / "cache"

# Create directories on import
for d in [DATA_DIR, SCHEMA_DIR, RESULTS_DIR, CACHE_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Generation Parameters
# ---------------------------------------------------------------------------
PERSONAS_PER_BLOCK_GROUP = 500
RANDOM_SEED = 42
MAX_BLOCK_GROUPS_PER_BATCH = 50  # Census API rate limiting

# ---------------------------------------------------------------------------
# Census Tables Used
# ---------------------------------------------------------------------------
CENSUS_TABLES = {
    "B01001": "Sex by Age",
    "B03002": "Hispanic/Latino Origin by Race",
    "B15003": "Educational Attainment (25+)",
    "B19001": "Household Income (past 12 months)",
    "B23025": "Employment Status (16+)",
    "C24030": "Industry by Sex (civilian employed 16+)",
    "B08301": "Means of Transportation to Work (16+)",
    "B16001": "Language Spoken at Home (5+)",
    "B25003": "Tenure (owner/renter)",
    "B12001": "Marital Status (15+)",
    "B27001": "Health Insurance Coverage",
    "B21001": "Veteran Status (18+)",
    "B28001": "Types of Computers in Household",
    "B11001": "Household Type",
    "C16001": "Language Spoken at Home (English proficiency)",
}

# ---------------------------------------------------------------------------
# Schema Dimensions Conditioned on Census
# ---------------------------------------------------------------------------
GEO_CONDITIONED_DIMS = [
    "age_bracket",
    "gender_identity",
    "demo_ethnicity_broad",
    "highest_education",
    "socioeconomic_band",
    "demo_household_income",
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
    "lstyle_household_size",
    "urbanicity",
]

# ---------------------------------------------------------------------------
# Supplementary Data Sources (for full-scale deployment)
# ---------------------------------------------------------------------------
SUPPLEMENTARY_SOURCES = {
    "epa_smart_location": {
        "url": "https://edg.epa.gov/EPADataCommons/public/OA/SLD/SmartLocationDatabaseV3.zip",
        "join_key": "GEOID20",  # Census block group FIPS
        "dimensions": ["walkability_index"],
    },
    "usda_food_atlas": {
        "url": "https://www.ers.usda.gov/data-products/food-access-research-atlas/",
        "join_key": "CensusTract",  # Tract-level, imputed to block group
        "dimensions": ["food_desert"],
    },
    "fcc_broadband": {
        "url": "https://broadbandmap.fcc.gov/data-download",
        "join_key": "block_geoid",
        "dimensions": ["broadband_mbps"],
    },
    "epa_ejscreen": {
        "url": "https://gaftp.epa.gov/EJScreen/",
        "join_key": "ID",  # Block group FIPS
        "dimensions": ["air_quality"],
    },
    "fema_nri": {
        "url": "https://hazards.fema.gov/nri/data-resources",
        "join_key": "NRI_ID",
        "dimensions": ["flood_risk"],
    },
    "opportunity_atlas": {
        "url": "https://opportunityinsights.org/data/",
        "join_key": "tract",
        "dimensions": ["opportunity_index"],
    },
}

# ---------------------------------------------------------------------------
# OpenAddresses (for address-level persona placement)
# ---------------------------------------------------------------------------
OPENADDRESSES_US_URL = "https://batch.openaddresses.io/api/data"
OPENADDRESSES_CACHE_DIR = CACHE_DIR / "openaddresses"
