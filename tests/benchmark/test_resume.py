"""Runs whole benchmarks with a tiny model that is loaded from disk."""

import json

import pytest

from backtracking_llm.benchmark.config import (BenchmarkingConfig,
                                               EvaluationConfig,
                                               GenerationConfig, HPOConfig)
from backtracking_llm.benchmark.evaluator import Evaluator
from backtracking_llm.benchmark.responses import ResponseLog
from backtracking_llm.benchmark.runner import BenchmarkRunner

# pylint: disable=missing-function-docstring


def read_responses(output_dir):
    """Returns the lines of every response file, in any order."""
    return {
        path.name: sorted(path.read_text(encoding='utf-8').splitlines())
        for path in (output_dir / 'responses').iterdir()
    }


@pytest.mark.parametrize('n_saved', [2, 5, 9])
def test_continued_run_matches_uninterrupted_run(monkeypatch, tmp_path,
                                                 model_path, arithmetic_task,
                                                 n_saved):
    monkeypatch.setattr(
        Evaluator, 'extract_primary_score',
        lambda results, _: results['results']['arithmetic']['exact_match,none'])

    def run(name):
        BenchmarkRunner(
            BenchmarkingConfig(
                model_name_or_path=model_path,
                model_kwargs={'dtype': 'float32'},
                operator_to_tune='ProbabilityThreshold',
                generation=GenerationConfig(max_new_tokens=12),
                evaluation=EvaluationConfig(tasks=[arithmetic_task],
                                            output_dir=str(tmp_path / name),
                                            batch_size=3),
                hpo=HPOConfig(n_trials=2,
                              search_space={'min_probability': [0.01,
                                                                0.05]}))).run()

    run('uninterrupted')
    expected = read_responses(tmp_path / 'uninterrupted')
    assert [len(lines) for lines in expected.values()] == [5, 5, 5]

    add = ResponseLog.add
    n_added = 0

    def interrupt(*args):
        nonlocal n_added
        if n_added == n_saved:
            raise KeyboardInterrupt
        n_added += 1
        add(*args)

    with monkeypatch.context() as patch:
        patch.setattr(ResponseLog, 'add', interrupt)
        with pytest.raises(KeyboardInterrupt):
            run('continued')
    before = read_responses(tmp_path / 'continued')
    run('continued')

    assert read_responses(tmp_path / 'continued') == expected
    assert sum(len(lines) - 1 for lines in before.values()) == n_saved
    best = [
        json.loads(
            (tmp_path / name / 'hpo_results.json').read_text(encoding='utf-8'))
        for name in ('uninterrupted', 'continued')
    ]
    assert best[0] == best[1]
