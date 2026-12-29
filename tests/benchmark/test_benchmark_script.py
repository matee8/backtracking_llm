"""Reads the configuration file of the benchmark command."""

from unittest import mock

import pytest

from backtracking_llm._scripts import benchmark
from backtracking_llm.benchmark.config import (BenchmarkingConfig,
                                               EvaluationConfig,
                                               GenerationConfig, HPOConfig)

CONFIG = """
model_name_or_path: test
operator_to_tune: ProbabilityThreshold
evaluation: {tasks: [aime24], limit: 2}
generation: {max_new_tokens: 5}
hpo: {n_trials: 3, search_space: {min_probability: [0.1, 0.2]}}
"""


@pytest.fixture
def run(monkeypatch, tmp_path):
    """Runs the command and returns the replaced class that runs benchmarks."""

    def run_command(text):
        path = tmp_path / 'config.yaml'
        path.write_text(text, encoding='utf-8')
        monkeypatch.setattr('sys.argv', ['benchmark', '--config', str(path)])
        with mock.patch.object(benchmark, 'BenchmarkRunner') as runner_cls:
            benchmark.main()
        return runner_cls

    return run_command


def test_settings_reach_the_runner(run):
    runner_cls = run(CONFIG)

    runner_cls.assert_called_once_with(
        BenchmarkingConfig(model_name_or_path='test',
                           operator_to_tune='ProbabilityThreshold',
                           evaluation=EvaluationConfig(tasks=['aime24'],
                                                       limit=2),
                           generation=GenerationConfig(max_new_tokens=5),
                           hpo=HPOConfig(
                               n_trials=3,
                               search_space={'min_probability': [0.1, 0.2]})))
    runner_cls.return_value.run.assert_called_once_with()


@pytest.mark.parametrize('old, new', [
    ('operator_to_tune', 'operator_to_tun'),
    ('max_new_tokens', 'max_tokens'),
])
def test_unknown_settings_are_rejected(run, caplog, old, new):
    with pytest.raises(SystemExit):
        run(CONFIG.replace(old, new))

    assert f"unexpected keyword argument '{new}'" in caplog.text
