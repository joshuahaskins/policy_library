"""Public environment constructors.

Scripts should import from this package instead of constructing dm_control or
Gymnasium wrappers directly. That keeps backend selection, YAML configuration,
and observation flattening consistent across training and evaluation.
"""

from .factory import make_environment
from .gymnasium import make_gym_environment

__all__ = [
    "make_environment",
    "make_gym_environment",
]
