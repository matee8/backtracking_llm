# pylint: disable=missing-module-docstring
# pylint: disable=missing-function-docstring

import pytest

from backtracking_llm.benchmark.config import (EvaluationConfig,
                                               GenerationConfig, HPOConfig)
from backtracking_llm.benchmark.hpo import HyperparameterOptimizer


def optimize(generator, task, search_space):
    HyperparameterOptimizer(HPOConfig(n_trials=1, search_space=search_space),
                            EvaluationConfig(tasks=[task]), GenerationConfig(),
                            generator, 'ProbabilityThreshold', {}).optimize()


def test_failed_trial_stops_the_search(mock_generator, arithmetic_task):
    mock_generator.stream_batch.side_effect = RuntimeError('out of memory')

    with pytest.raises(RuntimeError, match='out of memory'):
        optimize(mock_generator, arithmetic_task, {})


def test_raises_for_ranges_that_are_not_numbers(mock_generator,
                                                arithmetic_task):
    with pytest.raises(TypeError,
                       match="Unsupported type for hyperparameter 'bad_param'"):
        optimize(mock_generator, arithmetic_task,
                 {'bad_param': ['low', 'high']})
