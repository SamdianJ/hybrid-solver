"""Single-world rigid simulation optimization with explicit physics checks."""

from .core import Candidate, Objective, SceneAdapter
from .optimizer import Optimizer
from .report import Result

__all__ = ["Candidate", "Objective", "Optimizer", "Result", "SceneAdapter"]
