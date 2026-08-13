"""GeoPersona persona generation engine.

Generates synthetic personas conditioned on Census block-group distributions,
extending the MatrAIx DAG-based generation framework with geographic priors.
"""

from geopersona.engine.sampler import GeographicPersonaSampler
from geopersona.engine.baseline import UniformPersonaSampler
from geopersona.engine.compatibility import validate_persona

__all__ = [
    "GeographicPersonaSampler",
    "UniformPersonaSampler",
    "validate_persona",
]
