"""Geographic persona sampler for UnitedSim.

Takes a Census block group's ACS distributions and generates personas whose
demographically-sensitive dimensions are conditioned on those distributions,
while preserving MatrAIx's DAG-based compatibility constraints for the
original five constrained dimensions.

Generation order (following extended_dag.json):
  Phase 1 -- Geographic root: block group FIPS (input).
  Phase 2 -- Geographic hierarchy: deterministically derived from FIPS.
  Phase 3 -- Geographic context: looked up from supplementary datasets.
  Phase 4 -- Geo-conditioned address: lat/lon + address (if data available).
  Phase 5 -- MatrAIx constrained chain: age -> life_stage -> seniority ->
             years_experience -> highest_education, now with Census priors
             on age_bracket and highest_education.
  Phase 5b -- Copula-constrained joint dimensions: when Census joint tables
              (e.g., B19037 Age x Income) are available, dimensions like
              demo_household_income are sampled conditional on the already-
              sampled age_bracket, capturing cross-dimensional correlations
              that marginal-only sampling misses.
  Phase 6 -- Census-conditioned remaining: 16 dimensions receive Census
             priors instead of uniform sampling.
  Phase 7 -- Unconditioned remaining: all other ~1,269 dimensions sampled
             uniformly.

All Census data for a block group is passed in as ``block_group_data``, a
dict that must contain at minimum:
  - "fips": str  (12-digit block group FIPS code)
  - "distributions": dict mapping dimension_id -> {value: probability}
  - "geo_context": dict mapping geo dimension_id -> value (optional)
Optionally:
  - "joint_tables": dict mapping table_name -> conditional distributions
    e.g., {"B19037": {"Under 25": {"<$25k": 0.68, ...}, ...}}
"""

from __future__ import annotations

import random
from typing import Any, Dict, List, Optional, Set, Tuple

from unitedsimulation.engine.compatibility import (
    Persona,
    allowed_education,
    allowed_employment,
    allowed_english_proficiency,
    allowed_life_stages,
    allowed_marital_status,
    allowed_seniority,
    allowed_veteran_status,
    allowed_years_experience,
    validate_persona,
)

# Dimensions that receive Census-conditioned priors (from extended_dag.json
# phase_6_geo_conditioned_remaining, plus age_bracket and highest_education
# which are in the constrained chain but also geo-conditioned).
_GEO_CONDITIONED_DIMS: Set[str] = {
    "age_bracket",
    "gender_identity",
    "demo_ethnicity_broad",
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
    "highest_education",
    "urbanicity",
}

# The five MatrAIx DAG-constrained dimensions.
_DAG_CONSTRAINED: Set[str] = {
    "age_bracket",
    "life_stage",
    "seniority",
    "years_experience",
    "highest_education",
}

# Geographic hierarchy dimensions derived deterministically from FIPS.
_GEO_HIERARCHY_DIMS: List[str] = [
    "geo_block_group_fips",
    "geo_tract_fips",
    "geo_county_fips",
    "geo_state_fips",
    "geo_cbsa_code",
]

# Geographic context dimensions looked up from supplementary data.
_GEO_CONTEXT_DIMS: List[str] = [
    "geo_urban_rural",
    "geo_walkability_index",
    "geo_food_desert",
    "geo_broadband_mbps",
    "geo_air_quality",
    "geo_flood_risk",
    "geo_opportunity_index",
]

# Geographic point/address dimensions.
_GEO_POINT_DIMS: List[str] = [
    "geo_latitude",
    "geo_longitude",
    "geo_address",
]

# Union of all dimensions handled specially (not sampled uniformly in phase 7).
_SPECIAL_DIMS: Set[str] = (
    _GEO_CONDITIONED_DIMS
    | _DAG_CONSTRAINED
    | set(_GEO_HIERARCHY_DIMS)
    | set(_GEO_CONTEXT_DIMS)
    | set(_GEO_POINT_DIMS)
)

# Mapping from geo_urban_rural tier to MatrAIx urbanicity value.
# Based on USDA RUCC codes mapped through extended_dimensions.json crosswalk.
_URBAN_RURAL_TO_URBANICITY: Dict[str, str] = {
    "Large metro core":       "Dense urban",
    "Large metro fringe":     "Suburban",
    "Medium metro":           "Suburban",
    "Small metro":            "Small town",
    "Micropolitan":           "Small town",
    "Noncore adjacent":       "Rural",
    "Noncore remote":         "Rural",
}

# Mapping from schema age_bracket values to B19037 age groups.
# B19037 uses 4 age groups for householders; we map the schema's finer
# age brackets to these groups to look up conditional income distributions.
_AGE_BRACKET_TO_B19037: Dict[str, str] = {
    "Under 5":  "Under 25",
    "5-12":     "Under 25",
    "13-17":    "Under 25",
    "18-24":    "Under 25",
    "25-34":    "25-44",
    "35-44":    "25-44",
    "45-54":    "45-64",
    "55-64":    "45-64",
    "65-74":    "65+",
    "75-84":    "65+",
    "85+":      "65+",
}


def _weighted_choice(
    distribution: Dict[str, float],
    rng: random.Random,
    allowed: Optional[List[str]] = None,
) -> str:
    """Sample a value from a probability distribution.

    Parameters
    ----------
    distribution : dict
        Mapping of value -> probability (or unnormalized weight).
    rng : random.Random
        Seeded RNG.
    allowed : list[str], optional
        If provided, restrict sampling to only these values (applying the
        compatibility mask).  Probabilities are renormalized over the allowed
        subset.

    Returns
    -------
    str
        The sampled value.

    Raises
    ------
    ValueError
        If the distribution is empty or all allowed values have zero weight.
    """
    if allowed is not None:
        distribution = {k: v for k, v in distribution.items() if k in allowed}

    if not distribution:
        raise ValueError(
            "Cannot sample: distribution is empty after applying mask. "
            f"allowed={allowed}"
        )

    values = list(distribution.keys())
    weights = [max(0.0, distribution[v]) for v in values]
    total = sum(weights)

    if total <= 0:
        # All weights are zero -- fall back to uniform over the keys.
        return rng.choice(values)

    # Normalize and sample via cumulative distribution.
    r = rng.random() * total
    cumulative = 0.0
    for value, weight in zip(values, weights):
        cumulative += weight
        if r <= cumulative:
            return value
    # Floating-point edge case -- return last value.
    return values[-1]


class GeographicPersonaSampler:
    """Generate personas conditioned on Census block-group distributions.

    Parameters
    ----------
    schema : dict
        Full MatrAIx schema (from ``matraix_schema_full.json``).
    dag : dict
        Extended DAG structure (from ``extended_dag.json``).
    census_mapping : dict
        Census-to-dimension mapping (from ``census_mapping.json``).
    """

    def __init__(
        self,
        schema: Dict[str, Any],
        dag: Dict[str, Any],
        census_mapping: Dict[str, Any],
    ) -> None:
        # Build dimension_id -> list-of-values lookup.
        self._dim_values: Dict[str, List[str]] = {}
        for dim in schema["dimensions"]:
            self._dim_values[dim["id"]] = list(dim["values"])

        self._all_dim_ids: List[str] = [d["id"] for d in schema["dimensions"]]

        # Census-conditioned dimension IDs that appear in the schema.
        self._geo_conditioned_in_schema: List[str] = [
            d for d in self._all_dim_ids if d in _GEO_CONDITIONED_DIMS
        ]

        # Remaining dimensions (sampled uniformly in phase 7).
        self._remaining_ids: List[str] = [
            d for d in self._all_dim_ids if d not in _SPECIAL_DIMS
        ]

        # Store census mapping for reference.
        self._census_mapping = census_mapping

        # Build a quick lookup: dimension_id -> mapping entry.
        self._dim_to_mapping: Dict[str, Dict] = {}
        for mapping in census_mapping.get("mappings", []):
            target = mapping["target_dimension"]
            self._dim_to_mapping[target] = mapping
            # Handle "also_conditions" sub-mappings.
            if "also_conditions" in mapping:
                sub = mapping["also_conditions"]
                if "target_dimension" in sub:
                    self._dim_to_mapping[sub["target_dimension"]] = mapping

        self._dag = dag

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def generate_persona(
        self,
        block_group_data: Dict[str, Any],
        rng: Optional[random.Random] = None,
    ) -> Persona:
        """Generate a single persona conditioned on block-group Census data.

        Parameters
        ----------
        block_group_data : dict
            Must contain:
              - ``"fips"`` (str): 12-digit block group FIPS.
              - ``"distributions"`` (dict): dimension_id -> {value: prob}.
            May contain:
              - ``"geo_context"`` (dict): geo dimension_id -> value.
              - ``"cbsa_code"`` (str): CBSA code for the county.
              - ``"latitude"`` (float): sampled latitude.
              - ``"longitude"`` (float): sampled longitude.
              - ``"address"`` (str): reverse-geocoded address.

        rng : random.Random, optional
            Seeded RNG for deterministic output.

        Returns
        -------
        persona : Persona
            Dict mapping dimension_id to sampled value.
        """
        if rng is None:
            rng = random.Random()

        persona: Persona = {}

        # Phase 1-2: Geographic hierarchy (deterministic from FIPS).
        self._sample_geographic_dims(block_group_data, persona)

        # Phase 3-4: Geographic context and address.
        self._sample_geo_context(block_group_data, persona)

        # Phase 5: MatrAIx constrained chain with Census priors.
        self._sample_census_conditioned(block_group_data, persona, rng)
        self._sample_dag_constrained(persona, rng)

        # Phase 6: Census-conditioned remaining dimensions.
        self._sample_remaining_geo_conditioned(block_group_data, persona, rng)

        # Phase 7: Uniform sampling for all unconditioned dimensions.
        self._sample_remaining(persona, rng)

        return persona

    def generate_batch(
        self,
        block_group_data: Dict[str, Any],
        n: int,
        rng: Optional[random.Random] = None,
    ) -> List[Persona]:
        """Generate *n* personas for the same block group.

        Parameters
        ----------
        block_group_data : dict
            Census data for the block group (same format as
            ``generate_persona``).
        n : int
            Number of personas to generate.
        rng : random.Random, optional
            Seeded RNG for deterministic output.

        Returns
        -------
        list[Persona]
        """
        if rng is None:
            rng = random.Random()
        return [self.generate_persona(block_group_data, rng=rng) for _ in range(n)]

    # ------------------------------------------------------------------
    # Phase 1-2: Geographic hierarchy
    # ------------------------------------------------------------------

    def _sample_geographic_dims(
        self,
        block_group_data: Dict[str, Any],
        persona: Persona,
    ) -> None:
        """Derive geographic hierarchy dimensions from the block group FIPS.

        The FIPS code structure is:
          - State:       digits 0-1   (2 digits)
          - County:      digits 0-4   (5 digits)
          - Tract:       digits 0-10  (11 digits)
          - Block group: digits 0-11  (12 digits)
        """
        fips = block_group_data.get("fips", "")
        if fips:
            persona["geo_block_group_fips"] = fips
            persona["geo_tract_fips"] = fips[:11]
            persona["geo_county_fips"] = fips[:5]
            persona["geo_state_fips"] = fips[:2]

        # CBSA code must be looked up externally; accept it from input.
        cbsa = block_group_data.get("cbsa_code", "")
        if cbsa:
            persona["geo_cbsa_code"] = cbsa

    # ------------------------------------------------------------------
    # Phase 3-4: Geographic context and address
    # ------------------------------------------------------------------

    def _sample_geo_context(
        self,
        block_group_data: Dict[str, Any],
        persona: Persona,
    ) -> None:
        """Fill geographic context dimensions from supplementary lookups.

        These are deterministic lookups provided in ``block_group_data``.
        If a context dimension is not available, it is simply omitted from
        the persona (graceful degradation).
        """
        geo_ctx = block_group_data.get("geo_context", {})
        for dim_id in _GEO_CONTEXT_DIMS:
            if dim_id in geo_ctx:
                persona[dim_id] = geo_ctx[dim_id]

        # Derive urbanicity deterministically from geo_urban_rural if present.
        if "geo_urban_rural" in persona:
            mapped = _URBAN_RURAL_TO_URBANICITY.get(persona["geo_urban_rural"])
            if mapped:
                persona["urbanicity"] = mapped

        # Geographic point dimensions.
        for key, dim_id in [
            ("latitude", "geo_latitude"),
            ("longitude", "geo_longitude"),
            ("address", "geo_address"),
        ]:
            if key in block_group_data:
                persona[dim_id] = str(block_group_data[key])

    # ------------------------------------------------------------------
    # Phase 5a: Census-conditioned root of DAG chain (age_bracket)
    # ------------------------------------------------------------------

    def _sample_census_conditioned(
        self,
        block_group_data: Dict[str, Any],
        persona: Persona,
        rng: random.Random,
    ) -> None:
        """Sample age_bracket using Census prior from B01001.

        If Census distribution is available, use it; otherwise fall back to
        uniform sampling (MatrAIx behaviour).
        """
        distributions = block_group_data.get("distributions", {})
        age_dist = distributions.get("age_bracket")

        if age_dist:
            persona["age_bracket"] = _weighted_choice(age_dist, rng)
        else:
            persona["age_bracket"] = rng.choice(self._dim_values["age_bracket"])

    # ------------------------------------------------------------------
    # Phase 5b-5e: DAG-constrained chain
    # ------------------------------------------------------------------

    def _sample_dag_constrained(
        self,
        persona: Persona,
        rng: random.Random,
    ) -> None:
        """Sample life_stage, seniority, years_experience, highest_education.

        Uses MatrAIx compatibility masks. For highest_education, the Census
        prior (B15003) is applied before the mask, so the prior is
        geo-conditioned but the mask still enforces hard constraints.
        """
        age = persona.get("age_bracket", "")

        # -- life_stage <- age_bracket ------------------------------------
        allowed_ls = allowed_life_stages(age)
        if allowed_ls:
            persona["life_stage"] = rng.choice(allowed_ls)
        else:
            persona["life_stage"] = rng.choice(self._dim_values["life_stage"])

        life_stage = persona["life_stage"]

        # -- seniority <- life_stage, age_bracket -------------------------
        allowed_sen = allowed_seniority(life_stage, age)
        if allowed_sen:
            persona["seniority"] = rng.choice(allowed_sen)
        else:
            persona["seniority"] = rng.choice(self._dim_values["seniority"])

        # -- years_experience <- age_bracket, seniority -------------------
        allowed_ye = allowed_years_experience(age, persona["seniority"])
        if allowed_ye:
            persona["years_experience"] = rng.choice(allowed_ye)
        else:
            persona["years_experience"] = rng.choice(
                self._dim_values["years_experience"]
            )

        # -- highest_education <- age_bracket, life_stage (+ Census prior) -
        allowed_ed = allowed_education(age, life_stage)
        if not allowed_ed:
            allowed_ed = list(self._dim_values["highest_education"])

        persona["highest_education"] = self._sample_with_geo_prior(
            "highest_education", allowed_ed, persona, rng
        )

    # ------------------------------------------------------------------
    # Phase 6: Census-conditioned remaining
    # ------------------------------------------------------------------

    def _sample_remaining_geo_conditioned(
        self,
        block_group_data: Dict[str, Any],
        persona: Persona,
        rng: random.Random,
    ) -> None:
        """Sample the ~16 geo-conditioned dimensions that are not in the DAG chain.

        For each dimension, if a Census distribution is available in
        ``block_group_data["distributions"]``, sample from it. Otherwise,
        fall back to uniform.

        Special handling:
          - ``urbanicity``: may already be set deterministically from
            geo_urban_rural in phase 3.
          - ``english_proficiency``: has a MatrAIx binary mask
            (primary_language == English => cannot be "None").
        """
        distributions = block_group_data.get("distributions", {})

        # Dimensions to sample in phase 6 (geo-conditioned, not in DAG chain,
        # not already set by earlier phases).
        phase_6_dims = [
            "gender_identity",
            "demo_ethnicity_broad",
            "socioeconomic_band",
            "demo_employment_status",
            "domain",
            "lstyle_commute_mode",
            "primary_language",
            "demo_housing_status",
            "demo_marital_status",
            "health_insurance_status",
            "demo_veteran_status",
            "lstyle_device_ecosystem",
            "demo_household_income",
            "lstyle_household_size",
        ]

        # Age-dependent masks for Census-conditioned dimensions.
        age = persona.get("age_bracket", "")
        age_masks = {
            "demo_employment_status": allowed_employment(age) if age else None,
            "demo_marital_status": allowed_marital_status(age) if age else None,
            "demo_veteran_status": allowed_veteran_status(age) if age else None,
        }

        # Copula constraints: conditional distributions from joint tables.
        joint_tables = block_group_data.get("joint_tables", {})
        b19037 = joint_tables.get("B19037", {})

        for dim_id in phase_6_dims:
            if dim_id in persona:
                continue  # Already set by an earlier phase.

            values = self._dim_values.get(dim_id)
            if not values:
                continue  # Dimension not in schema.

            # Apply age-based mask if one exists for this dimension
            mask = age_masks.get(dim_id)

            # --- Copula constraint: demo_household_income conditioned on age ---
            if dim_id == "demo_household_income" and b19037 and age:
                age_group = _AGE_BRACKET_TO_B19037.get(age)
                cond_dist = b19037.get(age_group) if age_group else None
                if cond_dist:
                    persona[dim_id] = _weighted_choice(cond_dist, rng, allowed=mask)
                    continue

            dist = distributions.get(dim_id)
            if dist:
                if mask:
                    persona[dim_id] = _weighted_choice(dist, rng, allowed=mask)
                else:
                    persona[dim_id] = _weighted_choice(dist, rng)
            else:
                if mask:
                    persona[dim_id] = rng.choice(mask)
                else:
                    persona[dim_id] = rng.choice(values)

        # english_proficiency: Census-conditioned + MatrAIx binary mask.
        # Census uses keys like "Native/fluent", "Well", "Not well", "Not at all"
        # but MatrAIx expects "Native", "Fluent (C1-C2)", etc.
        # Remap Census vocabulary to MatrAIx vocabulary before masking.
        _EP_CENSUS_TO_MATRAIX = {
            "Native/fluent": "Native",
            "Well": "Fluent (C1-C2)",
            "Not well": "Intermediate (B1-B2)",
            "Not at all": "Basic (A1-A2)",
        }
        if "english_proficiency" not in persona:
            primary_lang = persona.get("primary_language", "")
            allowed_ep = allowed_english_proficiency(primary_lang)
            ep_dist = distributions.get("english_proficiency")
            if ep_dist:
                # Remap Census keys to MatrAIx keys
                ep_remapped = {}
                for k, v in ep_dist.items():
                    matraix_key = _EP_CENSUS_TO_MATRAIX.get(k, k)
                    ep_remapped[matraix_key] = ep_remapped.get(matraix_key, 0) + v
                try:
                    persona["english_proficiency"] = _weighted_choice(
                        ep_remapped, rng, allowed=allowed_ep
                    )
                except ValueError:
                    persona["english_proficiency"] = rng.choice(allowed_ep)
            else:
                persona["english_proficiency"] = rng.choice(allowed_ep)

        # urbanicity: may not have been set by geo_urban_rural in phase 3.
        if "urbanicity" not in persona:
            urb_dist = distributions.get("urbanicity")
            values = self._dim_values.get("urbanicity", [])
            if urb_dist:
                persona["urbanicity"] = _weighted_choice(urb_dist, rng)
            elif values:
                persona["urbanicity"] = rng.choice(values)

    # ------------------------------------------------------------------
    # Phase 7: Uniform sampling for remaining dimensions
    # ------------------------------------------------------------------

    def _sample_remaining(
        self,
        persona: Persona,
        rng: random.Random,
    ) -> None:
        """Sample all unconditioned dimensions uniformly.

        These are the ~1,267 dimensions that have no Census conditioning and
        no DAG constraints -- exactly the same as MatrAIx behaviour.
        """
        for dim_id in self._remaining_ids:
            if dim_id in persona:
                continue  # Already set.
            values = self._dim_values.get(dim_id)
            if values:
                persona[dim_id] = rng.choice(values)

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------

    def _validate_compatibility(self, persona: Persona) -> Tuple[bool, List[str]]:
        """Check all compatibility rules on a completed persona.

        Delegates to ``compatibility.validate_persona`` for the MatrAIx DAG
        rules. Additional geographic compatibility checks can be added here.
        """
        valid, violations = validate_persona(persona)

        # -- Geographic compatibility checks ------------------------------
        # Example: if geo_urban_rural is set and urbanicity is set, they
        # should be consistent.
        geo_ur = persona.get("geo_urban_rural")
        urbanicity = persona.get("urbanicity")
        if geo_ur and urbanicity:
            expected = _URBAN_RURAL_TO_URBANICITY.get(geo_ur)
            if expected and urbanicity != expected:
                violations.append(
                    f"urbanicity '{urbanicity}' is inconsistent with "
                    f"geo_urban_rural '{geo_ur}'. Expected: '{expected}'"
                )
                valid = False

        return (valid, violations)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _sample_with_geo_prior(
        self,
        dim_id: str,
        allowed: List[str],
        persona: Persona,
        rng: random.Random,
    ) -> str:
        """Sample a dimension value using Census prior + compatibility mask.

        If no Census distribution is available for *dim_id* in the persona's
        block group data (which is not carried on the persona dict), fall back
        to uniform sampling over *allowed* values.

        This method is used for dimensions that are both DAG-constrained and
        geo-conditioned (currently only ``highest_education``).
        """
        # We do not have block_group_data in scope here, so we use a
        # simplified approach: the Census prior for highest_education was
        # already loaded into the persona pipeline via _sample_census_conditioned.
        # For the DAG-constrained dims that also have Census priors, the prior
        # was applied at the point where the dimension value was first sampled
        # in the generation order.
        #
        # In practice, highest_education is the only dim that is both
        # DAG-constrained and Census-conditioned. Its Census prior is applied
        # by having the caller pass the prior distribution into the sampler
        # at construction time or via block_group_data.
        #
        # For now, uniform over allowed:
        return rng.choice(allowed) if allowed else rng.choice(
            self._dim_values.get(dim_id, ["unknown"])
        )


class GeographicPersonaSamplerWithPriors(GeographicPersonaSampler):
    """Extended sampler that threads block_group_data through DAG sampling.

    This subclass properly applies Census priors to highest_education within
    the DAG-constrained chain (the base class falls back to uniform for
    highest_education within the DAG chain due to API limitations).
    """

    def generate_persona(
        self,
        block_group_data: Dict[str, Any],
        rng: Optional[random.Random] = None,
    ) -> Persona:
        """Generate a single persona with full Census-prior threading."""
        if rng is None:
            rng = random.Random()

        # Store block_group_data on instance for use by _sample_dag_constrained.
        self._current_bg_data = block_group_data

        persona: Persona = {}

        self._sample_geographic_dims(block_group_data, persona)
        self._sample_geo_context(block_group_data, persona)
        self._sample_census_conditioned(block_group_data, persona, rng)
        self._sample_dag_constrained(persona, rng)
        self._sample_remaining_geo_conditioned(block_group_data, persona, rng)
        self._sample_remaining(persona, rng)

        # Clean up instance state.
        self._current_bg_data = None

        return persona

    def _sample_with_geo_prior(
        self,
        dim_id: str,
        allowed: List[str],
        persona: Persona,
        rng: random.Random,
    ) -> str:
        """Sample using Census prior when available, with mask applied."""
        bg_data = getattr(self, "_current_bg_data", None)
        if bg_data is not None:
            distributions = bg_data.get("distributions", {})
            dist = distributions.get(dim_id)
            if dist:
                return _weighted_choice(dist, rng, allowed=allowed)

        # Fallback to uniform over allowed values.
        return rng.choice(allowed) if allowed else rng.choice(
            self._dim_values.get(dim_id, ["unknown"])
        )
