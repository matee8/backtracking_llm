# pylint: disable=missing-module-docstring
# pylint: disable=missing-function-docstring
# pylint: disable=redefined-outer-name

import csv
import json
from unittest.mock import patch

import pytest

from backtracking_llm.benchmark.config import (BenchmarkingConfig,
                                               EvaluationConfig,
                                               GenerationConfig, HPOConfig)
from backtracking_llm.benchmark.evaluator import Evaluator
from backtracking_llm.benchmark.runner import BenchmarkRunner


@pytest.fixture
def run(model_path, arithmetic_task, tmp_path):
    """Runs a benchmark in a new directory, which is returned."""

    def run_benchmark(**config):
        output_dir = tmp_path / 'new' / 'results'
        BenchmarkRunner(
            BenchmarkingConfig(model_name_or_path=model_path,
                               generation=GenerationConfig(max_new_tokens=12),
                               evaluation=EvaluationConfig(
                                   tasks=[arithmetic_task],
                                   output_dir=str(output_dir)),
                               **config)).run()
        return output_dir

    return run_benchmark


def list_files(directory):
    return sorted(
        str(path.relative_to(directory))
        for path in directory.rglob('*')
        if path.is_file())


def read_samples(path):
    results = json.loads(path.read_text(encoding='utf-8'))
    return [sample['resps'] for sample in results['samples']['arithmetic']]


def read_settings(path):
    return json.loads(path.read_text(encoding='utf-8').splitlines()[0])


@pytest.mark.parametrize('operator, task, message', [
    ('Misspelled', 'task', "'Misspelled' is not a valid Operator"),
    ('ProbabilityThreshold', 'ifbench', "Cannot tune on 'ifbench'"),
])
def test_invalid_settings_raise_before_model_loads(operator, task, message):
    config = BenchmarkingConfig(model_name_or_path='test',
                                evaluation=EvaluationConfig(tasks=[task]),
                                operator_to_tune=operator,
                                hpo=HPOConfig(n_trials=1, search_space={}))

    with patch('backtracking_llm.benchmark.runner.Generator.from_pretrained'
              ) as mock_from_pretrained:
        with pytest.raises(ValueError, match=message):
            BenchmarkRunner(config)

    mock_from_pretrained.assert_not_called()


@pytest.mark.parametrize('settings, message', [
    ({
        'operator_params': {
            'min_probability': 2.0
        }
    }, '`min_probability` must be between'),
    ({
        'operator_params': {
            'probability': 0.1
        }
    }, "'probability'"),
    ({
        'hpo': HPOConfig(1, {'backtrack_count': [0, 3]})
    }, '`backtrack_count` must be positive'),
    ({
        'hpo': HPOConfig(1, {'min_probability': [0.1, 1.0]})
    }, '`min_probability` must be between'),
    ({
        'hpo': HPOConfig(1, {'probability': [0.1, 0.2]})
    }, "'probability'"),
])
def test_invalid_operator_settings_raise_before_model_loads(settings, message):
    config = BenchmarkingConfig(model_name_or_path='test',
                                evaluation=EvaluationConfig(tasks=['task']),
                                operator_to_tune='ProbabilityThreshold',
                                **settings)

    with patch('backtracking_llm.benchmark.runner.Generator.from_pretrained'
              ) as mock_from_pretrained:
        with pytest.raises(ValueError, match=message):
            BenchmarkRunner(config)

    mock_from_pretrained.assert_not_called()


def test_run_cannot_be_continued_on_another_device(run):
    run(device='cpu')

    with pytest.raises(ValueError, match='created with other settings'):
        run(device='cpu:0')


def test_fixed_operator_is_compared_with_baseline(run):
    params = {'min_probability': 0.05, 'backtrack_count': 2}

    output_dir = run(operator_to_tune='ProbabilityThreshold',
                     operator_params=params)

    assert list_files(output_dir) == [
        'ProbabilityThreshold_eval.json', 'baseline_results.json',
        'responses/ProbabilityThreshold.jsonl', 'responses/baseline.jsonl'
    ]
    baseline = read_samples(output_dir / 'baseline_results.json')
    evaluation = read_samples(output_dir / 'ProbabilityThreshold_eval.json')
    assert len(baseline) == len(evaluation) == 4
    assert baseline != evaluation

    settings = read_settings(output_dir / 'responses/baseline.jsonl')
    assert read_settings(output_dir /
                         'responses/ProbabilityThreshold.jsonl') == {
                             **settings, 'operator': 'ProbabilityThreshold',
                             'operator_params': params
                         }


def test_tuning_without_baseline(monkeypatch, run):
    monkeypatch.setattr(
        Evaluator, 'extract_primary_score',
        lambda results, _: results['results']['arithmetic']['exact_match,none'])

    output_dir = run(run_baseline=False,
                     operator_to_tune='ProbabilityThreshold',
                     hpo=HPOConfig(n_trials=2,
                                   search_space={
                                       'min_probability': [0.01, 0.05],
                                       'backtrack_count': [1, 3]
                                   }))

    assert list_files(output_dir) == [
        'full_results.csv', 'hpo_results.json',
        'responses/ProbabilityThreshold_trial_0.jsonl',
        'responses/ProbabilityThreshold_trial_1.jsonl'
    ]
    with open(output_dir / 'full_results.csv', encoding='utf-8') as f:
        trials = list(csv.DictReader(f))
    assert len(trials) == 2
    for trial in trials:
        assert 0.01 <= float(trial['params_min_probability']) <= 0.05
        assert trial['params_backtrack_count'] in ('1', '2', '3')
