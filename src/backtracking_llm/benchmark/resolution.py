"""Provides logic for resolving operator class names to types."""

import importlib
import logging
from typing import Type

from backtracking_llm import decision
from backtracking_llm.decision import Operator

logger = logging.getLogger(__name__)


def resolve_operator_class(name: str) -> Type[Operator]:
    """Retrieves an Operator class by its name.

    Searches in `backtracking_llm.decision`, then in
    `backtracking_llm.rl.operators`, which needs the `rl` extra.

    Args:
        name: The name of the class (e.g., 'ProbabilityThreshold').

    Returns:
        The class type corresponding to the name.

    Raises:
        ValueError: If the class is not found or is not a valid Operator.
    """
    cls = getattr(decision, name, None)
    if cls is None:
        try:
            operators = importlib.import_module('backtracking_llm.rl.operators')
        except ImportError as e:
            raise ValueError(
                f"'{name}' is not a valid Operator class name. RL operators "
                'require `pip install "backtracking-llm[rl]"`.') from e
        cls = getattr(operators, name, None)

    if not isinstance(cls, type) or not issubclass(cls, Operator):
        raise ValueError(f"'{name}' is not a valid Operator class name.")

    return cls
