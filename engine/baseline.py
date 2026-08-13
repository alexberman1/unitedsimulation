"""MatrAIx-style baseline persona sampler.

This sampler reproduces MatrAIx's actual behaviour: 5 dimensions are sampled
through the DAG-constrained chain (age -> life_stage -> seniority ->
years_experience; age + life_stage -> highest_education), and the remaining
1,285 dimensions are sampled uniformly from their value sets.

Used as a comparison baseline when validating GeoPersona's Census-conditioned
sampler against the unconditioned approach.
"""

from __future__ import annotations

import random
from typing import Any, Dict, List, Optional

from unitedsimulation.engine.compatibility import (
    Persona,
    allowed_education,
    allowed_english_proficiency,
    allowed_life_stages,
    allowed_seniority,
    allowed_years_experience,
    validate_persona,
)

# The five MatrAIx-constrained dimension IDs, in topological generation order.
_CONSTRAINED_ORDER: List[str] = [
    "age_bracket",
    "life_stage",
    "seniority",
    "years_experience",
    "highest_education",
]


class UniformPersonaSampler:
    """Generate personas using MatrAIx's uniform sampling strategy.

    For the 5 DAG-constrained dimensions, compatibility masks are applied.
    For all other 1,285 dimensions, values are drawn uniformly at random from
    each dimension's value set -- exactly matching what MatrAIx does.

    Parameters
    ----------
    schema : dict
        The full MatrAIx schema (loaded from ``matraix_schema_full.json``).
        Must contain a ``"dimensions"`` list where each entry has ``"id"``
        and ``"values"`` keys.
    dag : dict
        The DAG structure (loaded from ``matraix_dag_structure.json``).
        Used only to confirm which dimensions are constrained.
    """

    def __init__(self, schema: Dict[str, Any], dag: Dict[str, Any]) -> None:
        # Build dimension_id -> list-of-values lookup.
        self._dim_values: Dict[str, List[str]] = {}
        for dim in schema["dimensions"]:
            self._dim_values[dim["id"]] = list(dim["values"])

        # Confirm the DAG's constrained set matches expectations.
        self._constrained_ids: set = set(dag.get("constrained_dimensions", []))

        # All dimension IDs in schema order (stable iteration).
        self._all_dim_ids: List[str] = [d["id"] for d in schema["dimensions"]]

        # The remaining dimensions are everything not in the constrained set.
        self._remaining_ids: List[str] = [
            d for d in self._all_dim_ids if d not in self._constrained_ids
        ]

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def generate_persona(
        self,
        rng: Optional[random.Random] = None,
    ) -> Persona:
        """Generate a single persona using uniform + DAG-constrained sampling.

        Parameters
        ----------
        rng : random.Random, optional
            A seeded ``random.Random`` instance for deterministic output.
            If *None*, a new unseeded instance is created.

        Returns
        -------
        persona : dict
            Mapping of dimension_id to sampled value string.
        """
        if rng is None:
            rng = random.Random()

        persona: Persona = {}

        # -- Step 1: age_bracket (uniform root) ---------------------------
        persona["age_bracket"] = rng.choice(self._dim_values["age_bracket"])

        # -- Step 2: life_stage (conditioned on age_bracket) --------------
        allowed_ls = allowed_life_stages(persona["age_bracket"])
        persona["life_stage"] = rng.choice(allowed_ls) if allowed_ls else rng.choice(
            self._dim_values["life_stage"]
        )

        # -- Step 3: seniority (conditioned on life_stage + age_bracket) --
        allowed_sen = allowed_seniority(persona["life_stage"], persona["age_bracket"])
        persona["seniority"] = rng.choice(allowed_sen) if allowed_sen else rng.choice(
            self._dim_values["seniority"]
        )

        # -- Step 4: years_experience (conditioned on age + seniority) ----
        allowed_ye = allowed_years_experience(
            persona["age_bracket"], persona["seniority"]
        )
        persona["years_experience"] = rng.choice(allowed_ye) if allowed_ye else rng.choice(
            self._dim_values["years_experience"]
        )

        # -- Step 5: highest_education (conditioned on age + life_stage) --
        allowed_ed = allowed_education(
            persona["age_bracket"], persona["life_stage"]
        )
        persona["highest_education"] = rng.choice(allowed_ed) if allowed_ed else rng.choice(
            self._dim_values["highest_education"]
        )

        # -- Step 6: all remaining dimensions, uniform --------------------
        for dim_id in self._remaining_ids:
            values = self._dim_values.get(dim_id)
            if values:
                persona[dim_id] = rng.choice(values)

        return persona

    def generate_batch(
        self,
        n: int,
        rng: Optional[random.Random] = None,
    ) -> List[Persona]:
        """Generate *n* personas.

        Parameters
        ----------
        n : int
            Number of personas to generate.
        rng : random.Random, optional
            Seeded RNG for deterministic output.

        Returns
        -------
        list[Persona]
            List of *n* persona dicts.
        """
        if rng is None:
            rng = random.Random()
        return [self.generate_persona(rng=rng) for _ in range(n)]

    def validate(self, persona: Persona) -> tuple:
        """Convenience wrapper around ``compatibility.validate_persona``."""
        return validate_persona(persona)
