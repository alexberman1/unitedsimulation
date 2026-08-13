#!/usr/bin/env python3
"""
Convert raw Census ACS variable counts (from pull_real_census.py)
into GeoPersona probability distributions (sample_block_groups.json format).

Reads:  data/real_census_raw.json
Writes: data/sample_block_groups.json (replaces fake data with real Census)
"""

import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_PATH = PROJECT_ROOT / "data" / "real_census_raw.json"
OUT_PATH = PROJECT_ROOT / "data" / "sample_block_groups.json"

# Block group metadata (names/descriptions for the 12 archetypes)
BG_META = {
    "manhattan_ues": {
        "name": "Upper East Side, Manhattan, NYC",
        "description": "Wealthy, highly educated neighborhood on Manhattan's Upper East Side.",
    },
    "south_bronx": {
        "name": "Mott Haven, South Bronx, NYC",
        "description": "Lower-income, predominantly Hispanic and Black neighborhood in the South Bronx.",
    },
    "orange_county_ca": {
        "name": "Irvine, Orange County, CA",
        "description": "Suburban, affluent, diverse community in Orange County, California.",
    },
    "rural_mississippi": {
        "name": "Quitman County, Mississippi",
        "description": "Rural, low-income, predominantly Black community in the Mississippi Delta.",
    },
    "east_la": {
        "name": "East Los Angeles, CA",
        "description": "Predominantly Hispanic, working-class neighborhood in East LA.",
    },
    "miami_beach": {
        "name": "Miami Beach, FL",
        "description": "Diverse, tourism-oriented community with large Hispanic and international population.",
    },
    "sf_mission": {
        "name": "Mission District, San Francisco, CA",
        "description": "Historically Hispanic neighborhood undergoing gentrification in San Francisco.",
    },
    "detroit_midtown": {
        "name": "Midtown Detroit, MI",
        "description": "Revitalizing urban neighborhood near Wayne State University in Detroit.",
    },
    "college_station_tx": {
        "name": "College Station, TX",
        "description": "College town dominated by Texas A&M University student population.",
    },
    "navajo_nation_az": {
        "name": "Apache County, AZ (Navajo Nation)",
        "description": "Rural tribal community on the Navajo Nation in northeastern Arizona.",
    },
    "seattle_cap_hill": {
        "name": "Capitol Hill, Seattle, WA",
        "description": "Dense, progressive urban neighborhood known for arts and nightlife.",
    },
    "iowa_farm": {
        "name": "Rural Iowa (Pocahontas County)",
        "description": "Agricultural community in northwest Iowa, predominantly white and rural.",
    },
}


def safe_int(v):
    """Convert Census value to int, handling None, negative, and string edge cases."""
    if v is None:
        return 0
    try:
        val = int(v)
        return max(0, val)  # Census uses negative values for suppressed data
    except (ValueError, TypeError):
        return 0


def normalize(d):
    """Normalize dict values to sum to 1.0. Returns empty dict if all zeros."""
    total = sum(d.values())
    if total <= 0:
        return d
    return {k: round(v / total, 6) for k, v in d.items()}


def get(tables, table, var):
    """Get a Census variable value from the raw data."""
    t = tables.get(table, {})
    return safe_int(t.get(var, 0))


def convert_age(tables):
    """B01001 -> age_bracket distribution."""
    t = tables.get("B01001", {})
    if not t:
        return {}

    total = safe_int(t.get("B01001_001E", 0))
    if total == 0:
        return {}

    # Male + Female for each age range
    under5 = safe_int(t.get("B01001_003E", 0)) + safe_int(t.get("B01001_027E", 0))

    # 5-9 fully + 3/5 of 10-14
    m_5_9 = safe_int(t.get("B01001_004E", 0))
    f_5_9 = safe_int(t.get("B01001_028E", 0))
    m_10_14 = safe_int(t.get("B01001_005E", 0))
    f_10_14 = safe_int(t.get("B01001_029E", 0))
    age_5_12 = m_5_9 + f_5_9 + (m_10_14 + f_10_14) * 0.6

    # 2/5 of 10-14 + 15-17
    m_15_17 = safe_int(t.get("B01001_006E", 0))
    f_15_17 = safe_int(t.get("B01001_030E", 0))
    age_13_17 = (m_10_14 + f_10_14) * 0.4 + m_15_17 + f_15_17

    age_18_24 = sum(safe_int(t.get(f"B01001_{v:03d}E", 0)) for v in [7,8,9,10,31,32,33,34])
    age_25_34 = sum(safe_int(t.get(f"B01001_{v:03d}E", 0)) for v in [11,12,35,36])
    age_35_44 = sum(safe_int(t.get(f"B01001_{v:03d}E", 0)) for v in [13,14,37,38])
    age_45_54 = sum(safe_int(t.get(f"B01001_{v:03d}E", 0)) for v in [15,16,39,40])
    age_55_64 = sum(safe_int(t.get(f"B01001_{v:03d}E", 0)) for v in [17,18,19,41,42,43])
    age_65_74 = sum(safe_int(t.get(f"B01001_{v:03d}E", 0)) for v in [20,21,22,44,45,46])
    age_75_84 = sum(safe_int(t.get(f"B01001_{v:03d}E", 0)) for v in [23,24,47,48])
    age_85 = safe_int(t.get("B01001_025E", 0)) + safe_int(t.get("B01001_049E", 0))

    return normalize({
        "Under 5": under5,
        "5-12": age_5_12,
        "13-17": age_13_17,
        "18-24": age_18_24,
        "25-34": age_25_34,
        "35-44": age_35_44,
        "45-54": age_45_54,
        "55-64": age_55_64,
        "65-74": age_65_74,
        "75-84": age_75_84,
        "85+": age_85,
    })


def convert_sex(tables):
    """B01001 -> sex distribution."""
    t = tables.get("B01001", {})
    total = safe_int(t.get("B01001_001E", 0))
    if total == 0:
        return {}
    male = safe_int(t.get("B01001_002E", 0))
    female = safe_int(t.get("B01001_026E", 0))
    return normalize({"Male": male, "Female": female})


def convert_race(tables):
    """B03002 -> race_ethnicity distribution."""
    t = tables.get("B03002", {})
    total = safe_int(t.get("B03002_001E", 0))
    if total == 0:
        return {}
    return normalize({
        "White": safe_int(t.get("B03002_003E", 0)),
        "Black": safe_int(t.get("B03002_004E", 0)),
        "Asian": safe_int(t.get("B03002_006E", 0)),
        "Hispanic": safe_int(t.get("B03002_012E", 0)),
        "Native American": safe_int(t.get("B03002_005E", 0)),
        "Other": safe_int(t.get("B03002_007E", 0)) + safe_int(t.get("B03002_008E", 0)),
        "Two+": safe_int(t.get("B03002_009E", 0)),
    })


def convert_education(tables):
    """B15003 -> education distribution (population 25+)."""
    t = tables.get("B15003", {})
    total = safe_int(t.get("B15003_001E", 0))
    if total == 0:
        return {}

    no_school = safe_int(t.get("B15003_002E", 0))
    # Nursery through 8th grade (vars 003-012)
    primary = sum(safe_int(t.get(f"B15003_{v:03d}E", 0)) for v in range(3, 13))
    # 9th through GED (vars 013-018)
    secondary = sum(safe_int(t.get(f"B15003_{v:03d}E", 0)) for v in range(13, 19))
    some_college_lt1 = safe_int(t.get("B15003_019E", 0))
    some_college_1plus = safe_int(t.get("B15003_020E", 0))
    associates = safe_int(t.get("B15003_021E", 0))
    bachelors = safe_int(t.get("B15003_022E", 0))
    masters = safe_int(t.get("B15003_023E", 0))
    professional = safe_int(t.get("B15003_024E", 0))
    doctorate = safe_int(t.get("B15003_025E", 0))

    return normalize({
        "No formal": no_school,
        "Primary": primary,
        "Secondary": secondary,
        "Vocational": int(some_college_lt1 * 0.4),
        "Some college": int(some_college_lt1 * 0.6) + some_college_1plus,
        "Associate": associates,
        "Bachelor": bachelors,
        "Master": masters,
        "Doctorate": professional + doctorate,
    })


def convert_income(tables):
    """B19001 -> household_income distribution."""
    t = tables.get("B19001", {})
    total = safe_int(t.get("B19001_001E", 0))
    if total == 0:
        return {}
    return normalize({
        "<15K": safe_int(t.get("B19001_002E", 0)) + safe_int(t.get("B19001_003E", 0)),
        "15-25K": safe_int(t.get("B19001_004E", 0)) + safe_int(t.get("B19001_005E", 0)),
        "25-35K": safe_int(t.get("B19001_006E", 0)),
        "35-50K": safe_int(t.get("B19001_007E", 0)) + safe_int(t.get("B19001_008E", 0)),
        "50-75K": safe_int(t.get("B19001_009E", 0)) + safe_int(t.get("B19001_010E", 0)),
        "75-100K": safe_int(t.get("B19001_011E", 0)),
        "100-150K": safe_int(t.get("B19001_012E", 0)) + safe_int(t.get("B19001_013E", 0)),
        "150-200K": safe_int(t.get("B19001_014E", 0)),
        "200K+": safe_int(t.get("B19001_015E", 0)) + safe_int(t.get("B19001_016E", 0)) + safe_int(t.get("B19001_017E", 0)),
    })


def convert_employment(tables):
    """B23025 -> employment distribution (population 16+)."""
    t = tables.get("B23025", {})
    total = safe_int(t.get("B23025_001E", 0))
    if total == 0:
        return {}
    return normalize({
        "Employed": safe_int(t.get("B23025_004E", 0)),
        "Unemployed": safe_int(t.get("B23025_005E", 0)),
        "Not in labor force": safe_int(t.get("B23025_007E", 0)),
    })


def convert_industry(tables):
    """C24030 -> industry distribution."""
    t = tables.get("C24030", {})
    total = safe_int(t.get("C24030_001E", 0))
    if total == 0:
        return {}

    # Agriculture + Mining
    agri = safe_int(t.get("C24030_003E", 0)) + safe_int(t.get("C24030_031E", 0))
    # Construction
    construction = safe_int(t.get("C24030_006E", 0)) + safe_int(t.get("C24030_034E", 0))
    # Manufacturing
    mfg = safe_int(t.get("C24030_007E", 0)) + safe_int(t.get("C24030_035E", 0))
    # Wholesale + retail + transportation
    wrt = (safe_int(t.get("C24030_010E", 0)) + safe_int(t.get("C24030_038E", 0)))
    # Information
    info = safe_int(t.get("C24030_013E", 0)) + safe_int(t.get("C24030_041E", 0))
    # Finance, insurance, real estate
    fire = safe_int(t.get("C24030_014E", 0)) + safe_int(t.get("C24030_042E", 0))
    # Professional, scientific, management, admin
    prof = safe_int(t.get("C24030_017E", 0)) + safe_int(t.get("C24030_045E", 0))
    # Education + healthcare + social assistance
    edu_health = safe_int(t.get("C24030_020E", 0)) + safe_int(t.get("C24030_048E", 0))
    # Arts, entertainment, recreation, accommodation, food
    arts = safe_int(t.get("C24030_023E", 0)) + safe_int(t.get("C24030_051E", 0))
    # Other services
    other = safe_int(t.get("C24030_026E", 0)) + safe_int(t.get("C24030_054E", 0))
    # Public administration
    pub = safe_int(t.get("C24030_027E", 0)) + safe_int(t.get("C24030_055E", 0))

    return normalize({
        "Agriculture": agri,
        "Construction": construction,
        "Manufacturing": mfg,
        "Wholesale/Retail/Transport": wrt,
        "Information/Media": info,
        "Finance": fire,
        "Professional services": prof,
        "Education": int(edu_health * 0.35),
        "Healthcare": int(edu_health * 0.65),
        "Arts/Entertainment": arts,
        "Other": other,
        "Public administration": pub,
    })


def convert_commute(tables):
    """B08301 -> commute_mode distribution."""
    t = tables.get("B08301", {})
    total = safe_int(t.get("B08301_001E", 0))
    if total == 0:
        return {}

    drove = safe_int(t.get("B08301_003E", 0))
    carpool = safe_int(t.get("B08301_004E", 0))
    transit = safe_int(t.get("B08301_010E", 0))
    walk = safe_int(t.get("B08301_019E", 0))
    bike = safe_int(t.get("B08301_018E", 0))
    wfh = safe_int(t.get("B08301_021E", 0))
    taxi = safe_int(t.get("B08301_016E", 0))
    moto = safe_int(t.get("B08301_017E", 0))
    other = safe_int(t.get("B08301_020E", 0))

    return normalize({
        "Drive alone": drove,
        "Carpool": carpool,
        "Transit": transit,
        "Walk": walk,
        "Bike": bike,
        "Work from home": wfh,
        "Other": taxi + moto + other,
    })


def convert_language(tables):
    """B16004 -> language distribution.

    B16004: Age by Language Spoken at Home by Ability to Speak English
    for the Population 5 Years and Over.

    Structure: age groups (5-17, 18-64, 65+) x language x proficiency
    We aggregate across age groups for the language distribution.
    """
    t = tables.get("B16004", {})
    total = safe_int(t.get("B16004_001E", 0))
    if total == 0:
        return {}

    # English only: sum across age groups
    # 5-17: B16004_003E, 18-64: B16004_025E, 65+: B16004_047E
    english = (safe_int(t.get("B16004_003E", 0)) +
               safe_int(t.get("B16004_025E", 0)) +
               safe_int(t.get("B16004_047E", 0)))

    # Spanish: sum across age groups
    # 5-17: B16004_004E, 18-64: B16004_026E, 65+: B16004_048E
    spanish = (safe_int(t.get("B16004_004E", 0)) +
               safe_int(t.get("B16004_026E", 0)) +
               safe_int(t.get("B16004_048E", 0)))

    # Other Indo-European: 5-17: B16004_009E, 18-64: B16004_031E, 65+: B16004_053E
    # Structure per age group: total, English-only, Spanish(+4 prof), OIE(+4 prof),
    # Asian/PI(+4 prof), Other(+4 prof) → stride of 5 per language group.
    indo_euro = (safe_int(t.get("B16004_009E", 0)) +
                 safe_int(t.get("B16004_031E", 0)) +
                 safe_int(t.get("B16004_053E", 0)))

    # Asian/Pacific Island: 5-17: B16004_014E, 18-64: B16004_036E, 65+: B16004_058E
    asian = (safe_int(t.get("B16004_014E", 0)) +
             safe_int(t.get("B16004_036E", 0)) +
             safe_int(t.get("B16004_058E", 0)))

    # Other: 5-17: B16004_019E, 18-64: B16004_041E, 65+: B16004_063E
    other = (safe_int(t.get("B16004_019E", 0)) +
             safe_int(t.get("B16004_041E", 0)) +
             safe_int(t.get("B16004_063E", 0)))

    return normalize({
        "English only": english,
        "Spanish": spanish,
        "Indo-European": indo_euro,
        "Asian languages": asian,
        "Other": other,
    })


def convert_english_proficiency(tables):
    """B16004 -> english_proficiency distribution.

    For non-English speakers, extract proficiency levels across all age groups.
    """
    t = tables.get("B16004", {})
    total = safe_int(t.get("B16004_001E", 0))
    if total == 0:
        return {}

    # English only (native/fluent)
    english_only = (safe_int(t.get("B16004_003E", 0)) +
                    safe_int(t.get("B16004_025E", 0)) +
                    safe_int(t.get("B16004_047E", 0)))

    # "Speak English very well" across all language groups and age groups
    # Correct B16004 structure per age group (22 vars each):
    #   Total, English-only, Spanish-total, Sp-very-well, Sp-well, Sp-not-well, Sp-not-at-all,
    #   OIE-total, OIE-vw, OIE-w, OIE-nw, OIE-naa,
    #   Asian-total, Asian-vw, Asian-w, Asian-nw, Asian-naa,
    #   Other-total, Other-vw, Other-w, Other-nw, Other-naa
    # 5-17 starts at 002, 18-64 at 024, 65+ at 046
    very_well = 0
    # 5-17: Sp=005, OIE=010, Asian=015, Other=020
    # 18-64: Sp=027, OIE=032, Asian=037, Other=042
    # 65+: Sp=049, OIE=054, Asian=059, Other=064
    for vw in ["005","010","015","020","027","032","037","042","049","054","059","064"]:
        very_well += safe_int(t.get(f"B16004_{vw}E", 0))

    # "Speak English well"
    well = 0
    for w in ["006","011","016","021","028","033","038","043","050","055","060","065"]:
        well += safe_int(t.get(f"B16004_{w}E", 0))

    # "Speak English not well"
    not_well = 0
    for nw in ["007","012","017","022","029","034","039","044","051","056","061","066"]:
        not_well += safe_int(t.get(f"B16004_{nw}E", 0))

    # "Speak English not at all"
    not_at_all = 0
    for na in ["008","013","018","023","030","035","040","045","052","057","062","067"]:
        not_at_all += safe_int(t.get(f"B16004_{na}E", 0))

    return normalize({
        "Native/fluent": english_only + very_well,
        "Well": well,
        "Not well": not_well,
        "Not at all": not_at_all,
    })


def convert_tenure(tables):
    """B25003 -> housing_tenure distribution."""
    t = tables.get("B25003", {})
    total = safe_int(t.get("B25003_001E", 0))
    if total == 0:
        return {}
    return normalize({
        "Own": safe_int(t.get("B25003_002E", 0)),
        "Rent": safe_int(t.get("B25003_003E", 0)),
    })


def convert_marital(tables):
    """B12001 -> marital_status distribution (population 15+)."""
    t = tables.get("B12001", {})
    total = safe_int(t.get("B12001_001E", 0))
    if total == 0:
        return {}

    never = safe_int(t.get("B12001_003E", 0)) + safe_int(t.get("B12001_012E", 0))
    married = safe_int(t.get("B12001_004E", 0)) + safe_int(t.get("B12001_013E", 0))
    separated = safe_int(t.get("B12001_006E", 0)) + safe_int(t.get("B12001_015E", 0))
    widowed = safe_int(t.get("B12001_009E", 0)) + safe_int(t.get("B12001_018E", 0))
    divorced = safe_int(t.get("B12001_010E", 0)) + safe_int(t.get("B12001_019E", 0))

    return normalize({
        "Never married": never,
        "Married": married,
        "Divorced": divorced,
        "Widowed": widowed,
        "Separated": separated,
    })


def convert_insurance(tables):
    """B27010 -> health_insurance distribution.

    B27010: Types of Health Insurance Coverage by Age
    Age groups: Under 19, 19-34, 35-64, 65+
    For each: with coverage (employer, direct-purchase, Medicare, Medicaid, etc.), no coverage
    """
    t = tables.get("B27010", {})
    total = safe_int(t.get("B27010_001E", 0))
    if total == 0:
        return {}

    # Private insurance (employer-based + direct-purchase)
    # Under 19: B27010_003E (employer) + B27010_004E (direct)
    # 19-34: B27010_019E + B27010_020E
    # 35-64: B27010_035E + B27010_036E
    # 65+: B27010_051E + B27010_052E
    private = 0
    for emp, direct in [("003","004"), ("019","020"), ("035","036"), ("051","052")]:
        private += safe_int(t.get(f"B27010_{emp}E", 0)) + safe_int(t.get(f"B27010_{direct}E", 0))

    # Public insurance (Medicare + Medicaid/means-tested)
    # Under 19: B27010_005E (Medicare) + B27010_006E (Medicaid)
    # 19-34: B27010_021E + B27010_022E
    # 35-64: B27010_037E + B27010_038E
    # 65+: B27010_053E + B27010_054E
    public = 0
    for mc, md in [("005","006"), ("021","022"), ("037","038"), ("053","054")]:
        public += safe_int(t.get(f"B27010_{mc}E", 0)) + safe_int(t.get(f"B27010_{md}E", 0))

    # Tricare/VA/other
    # Under 19: B27010_007E + B27010_008E + B27010_009E
    # Similar pattern for other age groups
    other_ins = 0
    for trip, va, other in [("007","008","009"), ("023","024","025"), ("039","040","041"), ("055","056","057")]:
        other_ins += (safe_int(t.get(f"B27010_{trip}E", 0)) +
                      safe_int(t.get(f"B27010_{va}E", 0)) +
                      safe_int(t.get(f"B27010_{other}E", 0)))

    # Uninsured
    # Under 19: B27010_017E, 19-34: B27010_033E, 35-64: B27010_050E, 65+: B27010_066E
    uninsured = 0
    for u in ["017", "033", "050", "066"]:
        uninsured += safe_int(t.get(f"B27010_{u}E", 0))

    return normalize({
        "Private": private,
        "Public": public,
        "Both": other_ins,  # Tricare/VA/other as proxy for dual coverage
        "None": uninsured,
    })


def convert_veteran(tables):
    """B21001 -> veteran_status distribution (civilian 18+)."""
    t = tables.get("B21001", {})
    total = safe_int(t.get("B21001_001E", 0))
    if total == 0:
        return {}
    veteran = safe_int(t.get("B21001_002E", 0))
    return normalize({
        "Veteran": veteran,
        "Non-veteran": total - veteran,
    })


def convert_internet(tables):
    """B28001 -> internet_access distribution (households)."""
    t = tables.get("B28001", {})
    total = safe_int(t.get("B28001_001E", 0))
    if total == 0:
        return {}

    # Has computing device: B28001_002E
    has_device = safe_int(t.get("B28001_002E", 0))
    # Desktop/laptop: B28001_003E
    desktop = safe_int(t.get("B28001_003E", 0))
    # Smartphone: B28001_005E
    smartphone = safe_int(t.get("B28001_005E", 0))
    # Tablet: B28001_007E
    tablet = safe_int(t.get("B28001_007E", 0))
    # Other: B28001_009E
    other_device = safe_int(t.get("B28001_009E", 0))
    # No device: B28001_011E
    no_device = safe_int(t.get("B28001_011E", 0))

    # Approximate internet access from device ownership
    # Broadband ~ has desktop/laptop + smartphone + tablet
    # Cellular only ~ smartphone only (no desktop)
    # None ~ no device
    broadband = max(0, has_device - no_device)

    return normalize({
        "Broadband": broadband,
        "Cellular only": max(0, smartphone - desktop) if smartphone > desktop else 0,
        "None": no_device,
    })


def convert_block_group(bg_name, bg_data):
    """Convert a single block group's raw Census data to distributions."""
    tables = bg_data.get("tables", {})
    fips = bg_data.get("fips", "")

    # Get total population from B01001
    pop = safe_int(tables.get("B01001", {}).get("B01001_001E", 0))

    meta = BG_META.get(bg_name, {"name": bg_name, "description": ""})

    distributions = {}

    converters = [
        ("age_bracket", convert_age),
        ("sex", convert_sex),
        ("race_ethnicity", convert_race),
        ("education", convert_education),
        ("household_income", convert_income),
        ("employment", convert_employment),
        ("industry", convert_industry),
        ("commute_mode", convert_commute),
        ("language", convert_language),
        ("english_proficiency", convert_english_proficiency),
        ("housing_tenure", convert_tenure),
        ("marital_status", convert_marital),
        ("health_insurance", convert_insurance),
        ("veteran_status", convert_veteran),
        ("internet_access", convert_internet),
    ]

    for dim_name, converter in converters:
        result = converter(tables)
        if result:
            distributions[dim_name] = result

    return {
        "name": meta["name"],
        "description": meta["description"],
        "fips": fips,
        "population": pop,
        "census_source": "ACS 5-Year 2022 (ACSDT5Y2022)",
        "distributions": distributions,
    }


def main():
    with open(RAW_PATH) as f:
        raw = json.load(f)

    block_groups = {}
    for bg_name, bg_data in raw.items():
        print(f"Converting {bg_name}...")
        result = convert_block_group(bg_name, bg_data)
        n_dims = len(result["distributions"])
        print(f"  pop={result['population']}, dims={n_dims}")
        block_groups[bg_name] = result

    output = {
        "_metadata": {
            "description": "Real Census ACS 5-Year 2022 demographic distributions for 12 diverse US block groups.",
            "source": "American Community Survey 5-Year Estimates, 2022 (data.census.gov)",
            "geography_level": "Census Block Group",
            "tables_used": [
                "B01001 (Sex by Age)", "B03002 (Hispanic/Race)", "B15003 (Education)",
                "B19001 (Household Income)", "B23025 (Employment)", "C24030 (Industry)",
                "B08301 (Commute)", "B16004 (Language by Age by Proficiency)",
                "B25003 (Housing Tenure)", "B12001 (Marital Status)",
                "B27010 (Health Insurance Types)", "B21001 (Veteran Status)",
                "B28001 (Computers/Internet)", "B11001 (Household Type)",
            ],
            "total_block_groups": len(block_groups),
        },
        "block_groups": block_groups,
    }

    with open(OUT_PATH, "w") as f:
        json.dump(output, f, indent=2)

    size_kb = OUT_PATH.stat().st_size / 1024
    print(f"\nWrote {OUT_PATH} ({size_kb:.1f} KB)")
    print(f"Block groups: {len(block_groups)}")

    # Quick sanity check
    for bg_name, bg in block_groups.items():
        dists = bg["distributions"]
        for dim, dist in dists.items():
            total = sum(dist.values())
            if abs(total - 1.0) > 0.01:
                print(f"  WARNING: {bg_name}/{dim} sums to {total:.4f}")


if __name__ == "__main__":
    main()
