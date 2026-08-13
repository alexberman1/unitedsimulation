"""Compatibility rules for GeoPersona persona generation.

Contains MatrAIx's original hard-constraint compatibility masks (life_stage by
age, seniority by life_stage, etc.) and new geographic compatibility rules.
All masks are binary: a value is either allowed (1) or forbidden (0) given
the parent dimension values.

The masks are applied AFTER the geographic prior: if a value is masked to 0 by
a compatibility rule, it cannot be sampled regardless of its Census-derived
prior probability.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Set, Tuple

# Type alias for a persona: dimension_id -> sampled value string.
Persona = Dict[str, str]

# ---------------------------------------------------------------------------
# MatrAIx compatibility masks -- faithfully reproduced from
# matraix_dag_structure.json compatibility_masks section.
# ---------------------------------------------------------------------------

# Which life-stage values are allowed for each age bracket.
LIFE_STAGE_BY_AGE: Dict[str, List[str]] = {
    "Under 5":  ["Student"],
    "5-12":     ["Student"],
    "13-17":    ["Student"],
    "18-24":    ["Student", "Early career"],
    "25-34":    ["Early career", "Parent of young kids", "Career change"],
    "35-44":    ["Mid-life", "Parent of young kids", "Early career", "Career change"],
    "45-54":    ["Mid-life", "Parent of young kids", "Empty nester", "Career change"],
    "55-64":    ["Mid-life", "Empty nester", "Career change", "Retirement"],
    "65-74":    ["Retirement", "Empty nester"],
    "75-84":    ["Retirement", "Empty nester"],
    "85+":      ["Retirement", "Empty nester"],
}

# Which seniority values are allowed for each life stage.
SENIORITY_BY_LIFE_STAGE: Dict[str, List[str]] = {
    "Student":             ["Student / intern"],
    "Early career":        ["Student / intern", "Entry", "Mid"],
    "Parent of young kids": ["Entry", "Mid", "Senior", "Manager"],
    "Mid-life":            ["Mid", "Senior", "Lead / Principal", "Manager", "Director"],
    "Career change":       ["Entry", "Mid", "Senior"],
    "Empty nester":        ["Senior", "Lead / Principal", "Manager", "Director", "VP"],
    "Retirement":          ["Retired"],
}

# Additional age-based filter on seniority (applied on top of life-stage mask).
SENIORITY_AGE_FILTERS: List[Dict] = [
    {
        "ages": {"Under 5", "5-12", "13-17", "18-24"},
        "keep_only": {"Student / intern", "Entry", "Mid"},
    },
    {
        "ages": {"65-74", "75-84", "85+"},
        "keep_only": {"Retired", "Senior", "Lead / Principal", "Director", "VP"},
    },
]

# Years-of-experience rules keyed by seniority, then by age bracket.
YEARS_EXPERIENCE_BY_SENIORITY: Dict[str, List[str]] = {
    "Retired":          ["11-20", "20+"],
    "Student / intern": ["0-2"],
    "Entry":            ["0-2", "3-5"],
}

YEARS_EXPERIENCE_BY_AGE: Dict[str, List[str]] = {
    "Under 5":  ["0-2", "3-5"],
    "5-12":     ["0-2", "3-5"],
    "13-17":    ["0-2", "3-5"],
    "18-24":    ["0-2", "3-5"],
    "25-34":    ["0-2", "3-5", "6-10"],
    "35-44":    ["3-5", "6-10", "11-20"],
    "45-54":    ["3-5", "6-10", "11-20"],
    "55-64":    ["6-10", "11-20", "20+"],
    "65-74":    ["6-10", "11-20", "20+"],
    "75-84":    ["6-10", "11-20", "20+"],
    "85+":      ["6-10", "11-20", "20+"],
}

# Education mask by age bracket.
EDUCATION_BY_AGE: Dict[str, List[str]] = {
    "Under 5":  ["No formal"],
    "5-12":     ["No formal", "Primary"],
    "13-17":    ["No formal", "Primary", "Secondary"],
    "18-24":    ["Secondary", "Vocational / cert", "Some college", "Associate's", "Bachelor's"],
    "25-34":    ["Secondary", "Vocational / cert", "Some college", "Associate's", "Bachelor's", "Master's"],
    "35-44":    ["Secondary", "Vocational / cert", "Some college", "Associate's", "Bachelor's", "Master's", "Doctorate"],
    "45-54":    ["Secondary", "Vocational / cert", "Some college", "Associate's", "Bachelor's", "Master's", "Doctorate"],
    "55-64":    ["Secondary", "Vocational / cert", "Some college", "Associate's", "Bachelor's", "Master's", "Doctorate"],
    "65-74":    ["Secondary", "Vocational / cert", "Some college", "Associate's", "Bachelor's", "Master's", "Doctorate"],
    "75-84":    ["Secondary", "Vocational / cert", "Some college", "Associate's", "Bachelor's", "Master's", "Doctorate"],
    "85+":      ["Secondary", "Vocational / cert", "Some college", "Associate's", "Bachelor's", "Master's", "Doctorate"],
}

# Student filter: when life_stage == "Student" and age <= 18-24, exclude
# Master's and Doctorate from education options.
STUDENT_YOUNG_AGES: Set[str] = {"Under 5", "5-12", "13-17", "18-24"}


# ---------------------------------------------------------------------------
# NEW: Age-dependent masks for Census-conditioned dimensions
# These prevent impossible personas like employed toddlers, married children,
# and 5-year-old veterans.
# ---------------------------------------------------------------------------

# Employment status allowed by age bracket.
# Uses MatrAIx vocabulary (Full-time, Part-time, etc.) which is what the
# sampler's mapped distributions use after Census→MatrAIx crosswalk.
# Children cannot be employed; only "Student" is allowed.
_ALL_EMPLOYMENT = [
    "Full-time", "Part-time", "Self-employed", "Gig / freelance",
    "Student", "Unemployed", "Retired", "Homemaker",
]
EMPLOYMENT_BY_AGE: Dict[str, List[str]] = {
    "Under 5":  ["Student"],
    "5-12":     ["Student"],
    "13-17":    ["Student"],
    "18-24":    list(_ALL_EMPLOYMENT),
    "25-34":    list(_ALL_EMPLOYMENT),
    "35-44":    list(_ALL_EMPLOYMENT),
    "45-54":    list(_ALL_EMPLOYMENT),
    "55-64":    list(_ALL_EMPLOYMENT),
    "65-74":    list(_ALL_EMPLOYMENT),
    "75-84":    list(_ALL_EMPLOYMENT),
    "85+":      list(_ALL_EMPLOYMENT),
}

# Marital status allowed by age bracket.
# Uses MatrAIx vocabulary (Single, In a relationship, Engaged, Married,
# Domestic partnership, Separated, Divorced, Widowed).
# Young children can only be "Single".
_ALL_MARITAL = [
    "Single", "In a relationship", "Engaged", "Married",
    "Domestic partnership", "Separated", "Divorced", "Widowed",
]
MARITAL_BY_AGE: Dict[str, List[str]] = {
    "Under 5":  ["Single"],
    "5-12":     ["Single"],
    "13-17":    ["Single"],
    "18-24":    ["Single", "In a relationship", "Engaged", "Married",
                 "Domestic partnership", "Separated", "Divorced"],
    "25-34":    list(_ALL_MARITAL),
    "35-44":    list(_ALL_MARITAL),
    "45-54":    list(_ALL_MARITAL),
    "55-64":    list(_ALL_MARITAL),
    "65-74":    list(_ALL_MARITAL),
    "75-84":    list(_ALL_MARITAL),
    "85+":      list(_ALL_MARITAL),
}

# Veteran status allowed by age bracket.
# Uses MatrAIx vocabulary (Civilian, Active duty, Reserve / guard,
# Veteran, Military family).  Minors can only be "Civilian".
_ALL_VETERAN = [
    "Civilian", "Active duty", "Reserve / guard", "Veteran",
    "Military family",
]
VETERAN_BY_AGE: Dict[str, List[str]] = {
    "Under 5":  ["Civilian"],
    "5-12":     ["Civilian"],
    "13-17":    ["Civilian"],
    "18-24":    list(_ALL_VETERAN),
    "25-34":    list(_ALL_VETERAN),
    "35-44":    list(_ALL_VETERAN),
    "45-54":    list(_ALL_VETERAN),
    "55-64":    list(_ALL_VETERAN),
    "65-74":    list(_ALL_VETERAN),
    "75-84":    list(_ALL_VETERAN),
    "85+":      list(_ALL_VETERAN),
}


# ---------------------------------------------------------------------------
# Individual mask functions
# ---------------------------------------------------------------------------

def allowed_life_stages(age_bracket: str) -> List[str]:
    """Return the life-stage values allowed for *age_bracket*."""
    return list(LIFE_STAGE_BY_AGE.get(age_bracket, []))


def allowed_seniority(life_stage: str, age_bracket: str) -> List[str]:
    """Return seniority values allowed for *life_stage* + *age_bracket*."""
    candidates = set(SENIORITY_BY_LIFE_STAGE.get(life_stage, []))
    for rule in SENIORITY_AGE_FILTERS:
        if age_bracket in rule["ages"]:
            candidates &= rule["keep_only"]
    return list(candidates)


def allowed_years_experience(
    age_bracket: str, seniority: str
) -> List[str]:
    """Return years-of-experience values allowed for *age_bracket* + *seniority*.

    The rule intersection is: seniority-specific constraints AND age-specific
    constraints. If seniority has no specific rule, only age limits apply.
    """
    by_seniority: Optional[List[str]] = YEARS_EXPERIENCE_BY_SENIORITY.get(seniority)
    by_age: Optional[List[str]] = YEARS_EXPERIENCE_BY_AGE.get(age_bracket)

    if by_seniority is not None and by_age is not None:
        result = list(set(by_seniority) & set(by_age))
        # If the intersection is empty (e.g., a Student/intern in age 55-64),
        # fall back to the seniority constraint alone to avoid zero-probability.
        return result if result else list(by_seniority)
    if by_seniority is not None:
        return list(by_seniority)
    if by_age is not None:
        return list(by_age)
    # Fallback: all values allowed.
    return ["0-2", "3-5", "6-10", "11-20", "20+"]


def allowed_education(age_bracket: str, life_stage: str) -> List[str]:
    """Return education values allowed for *age_bracket* + *life_stage*.

    Applies the student filter: when life_stage is Student and age is young
    (<=18-24), Master's and Doctorate are excluded.
    """
    candidates = list(EDUCATION_BY_AGE.get(age_bracket, []))
    if life_stage == "Student" and age_bracket in STUDENT_YOUNG_AGES:
        candidates = [c for c in candidates if c not in ("Master's", "Doctorate")]
    return candidates


def allowed_employment(age_bracket: str) -> List[str]:
    """Return employment values allowed for *age_bracket*."""
    return list(EMPLOYMENT_BY_AGE.get(age_bracket, list(_ALL_EMPLOYMENT)))


def allowed_marital_status(age_bracket: str) -> List[str]:
    """Return marital status values allowed for *age_bracket*."""
    return list(MARITAL_BY_AGE.get(age_bracket, list(_ALL_MARITAL)))


def allowed_veteran_status(age_bracket: str) -> List[str]:
    """Return veteran status values allowed for *age_bracket*."""
    return list(VETERAN_BY_AGE.get(age_bracket, list(_ALL_VETERAN)))


def allowed_english_proficiency(primary_language: str) -> List[str]:
    """Return english_proficiency values allowed for *primary_language*.

    Binary mask: a persona whose primary language is English cannot have
    English proficiency 'None'.  All other combinations are allowed.
    """
    all_values = ["Native", "Fluent (C1-C2)", "Intermediate (B1-B2)",
                  "Basic (A1-A2)", "None"]
    if primary_language == "English":
        return [v for v in all_values if v != "None"]
    return all_values


# ---------------------------------------------------------------------------
# Full persona validation
# ---------------------------------------------------------------------------

def validate_persona(persona: Persona) -> Tuple[bool, List[str]]:
    """Check all compatibility rules on a completed persona.

    Parameters
    ----------
    persona : dict
        Mapping of dimension_id to sampled value string.

    Returns
    -------
    (valid, violations) : (bool, list[str])
        *valid* is True when every rule passes.
        *violations* is a list of human-readable violation descriptions
        (empty when valid is True).
    """
    violations: List[str] = []

    age = persona.get("age_bracket")
    life_stage = persona.get("life_stage")
    seniority = persona.get("seniority")
    years_exp = persona.get("years_experience")
    education = persona.get("highest_education")
    language = persona.get("primary_language")
    eng_prof = persona.get("english_proficiency")

    # -- life_stage <- age_bracket ----------------------------------------
    if age and life_stage:
        allowed = allowed_life_stages(age)
        if allowed and life_stage not in allowed:
            violations.append(
                f"life_stage '{life_stage}' is incompatible with "
                f"age_bracket '{age}'. Allowed: {allowed}"
            )

    # -- seniority <- life_stage, age_bracket -----------------------------
    if life_stage and age and seniority:
        allowed = allowed_seniority(life_stage, age)
        if allowed and seniority not in allowed:
            violations.append(
                f"seniority '{seniority}' is incompatible with "
                f"life_stage '{life_stage}' + age_bracket '{age}'. "
                f"Allowed: {allowed}"
            )

    # -- years_experience <- age_bracket, seniority -----------------------
    if age and seniority and years_exp:
        allowed = allowed_years_experience(age, seniority)
        if allowed and years_exp not in allowed:
            violations.append(
                f"years_experience '{years_exp}' is incompatible with "
                f"age_bracket '{age}' + seniority '{seniority}'. "
                f"Allowed: {allowed}"
            )

    # -- highest_education <- age_bracket, life_stage ---------------------
    if age and life_stage and education:
        allowed = allowed_education(age, life_stage)
        if allowed and education not in allowed:
            violations.append(
                f"highest_education '{education}' is incompatible with "
                f"age_bracket '{age}' + life_stage '{life_stage}'. "
                f"Allowed: {allowed}"
            )

    # -- english_proficiency <- primary_language --------------------------
    if language and eng_prof:
        allowed = allowed_english_proficiency(language)
        if eng_prof not in allowed:
            violations.append(
                f"english_proficiency '{eng_prof}' is incompatible with "
                f"primary_language '{language}'. Allowed: {allowed}"
            )

    # -- employment <- age_bracket ----------------------------------------
    employment = persona.get("demo_employment_status") or persona.get("employment")
    if age and employment:
        allowed = allowed_employment(age)
        if employment not in allowed:
            violations.append(
                f"employment '{employment}' is incompatible with "
                f"age_bracket '{age}'. Allowed: {allowed}"
            )

    # -- marital_status <- age_bracket ------------------------------------
    marital = persona.get("demo_marital_status") or persona.get("marital_status")
    if age and marital:
        allowed = allowed_marital_status(age)
        if marital not in allowed:
            violations.append(
                f"marital_status '{marital}' is incompatible with "
                f"age_bracket '{age}'. Allowed: {allowed}"
            )

    # -- veteran_status <- age_bracket ------------------------------------
    veteran = persona.get("demo_veteran_status") or persona.get("veteran_status")
    if age and veteran:
        allowed = allowed_veteran_status(age)
        if veteran not in allowed:
            violations.append(
                f"veteran_status '{veteran}' is incompatible with "
                f"age_bracket '{age}'. Allowed: {allowed}"
            )

    return (len(violations) == 0, violations)
