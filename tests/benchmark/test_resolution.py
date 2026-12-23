# pylint: disable=missing-module-docstring
# pylint: disable=missing-function-docstring

import sys

import pytest

from backtracking_llm.benchmark import resolution
from backtracking_llm.decision import Repetition
from backtracking_llm.rl.operators import RlPolicyOperator


@pytest.mark.parametrize('operator_cls', [Repetition, RlPolicyOperator])
def test_resolves_operator_by_name(operator_cls):
    name = operator_cls.__name__

    assert resolution.resolve_operator_class(name) is operator_cls


@pytest.mark.parametrize('name', ['Unknown', 'logger', 'Tensor'])
def test_raises_for_names_that_are_not_operators(name):
    with pytest.raises(ValueError, match='is not a valid Operator class name'):
        resolution.resolve_operator_class(name)


def test_resolves_heuristic_operator_without_rl_extra(monkeypatch):
    monkeypatch.setitem(sys.modules, 'backtracking_llm.rl.operators', None)

    assert resolution.resolve_operator_class('Repetition') is Repetition


def test_names_missing_rl_extra(monkeypatch):
    monkeypatch.setitem(sys.modules, 'backtracking_llm.rl.operators', None)

    with pytest.raises(ValueError, match=r'backtracking-llm\[rl\]'):
        resolution.resolve_operator_class('RlPolicyOperator')
