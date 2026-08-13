"""GeoPersona persona generation engine.

Generates synthetic personas conditioned on Census block-group distributions,
extending the MatrAIx DAG-based generation framework with geographic priors.
"""

from unitedsimulation.engine.sampler import GeographicPersonaSampler
from unitedsimulation.engine.baseline import UniformPersonaSampler
from unitedsimulation.engine.compatibility import validate_persona

__all__ = [
    "GeographicPersonaSampler",
    "UniformPersonaSampler",
    "validate_persona",
]
