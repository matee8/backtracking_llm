# pylint: disable=missing-module-docstring
# pylint: disable=missing-function-docstring
# pylint: disable=redefined-outer-name

import json
from unittest.mock import patch

import datasets
import huggingface_hub
import pytest

from backtracking_llm.benchmark import tasks
from backtracking_llm.benchmark.config import (BenchmarkingConfig,
                                               EvaluationConfig)
from backtracking_llm.benchmark.runner import BenchmarkRunner


@pytest.fixture
def answer_with(mock_generator, make_result):
    """Sets the texts that the generator returns."""

    def set_responses(responses):
        mock_generator.stream_batch.side_effect = lambda prompts, **_: (
            enumerate(map(make_result, responses[:len(prompts)])))

    return set_responses


@pytest.fixture
def livecodebench_files(monkeypatch, tmp_path):
    """Replaces the downloaded files with two small ones."""
    problems = {
        'test.jsonl': [('abc1', '2024-01-01', 'Add two numbers.', '')],
        'test6.jsonl': [
            ('10', '2025-04-05', 'Sort a list.', 'class Solution:\n    pass'),
            ('9', '2025-04-06', 'Print 1.', ''),
        ],
    }
    for name, rows in problems.items():
        lines = [
            json.dumps({
                'question_id': question_id,
                'contest_date': date,
                'question_content': content,
                'starter_code': starter_code,
                'private_test_cases': 'large'
            }) + '\n' for question_id, date, content, starter_code in rows
        ]
        (tmp_path / name).write_text(''.join(lines), encoding='utf-8')
    monkeypatch.setattr(tasks, 'LIVECODEBENCH_FILES', tuple(problems))
    monkeypatch.setattr(huggingface_hub, 'hf_hub_download',
                        lambda _, name, **__: str(tmp_path / name))


@pytest.fixture
def run(mock_generator, tmp_path):
    """Runs a benchmark and returns the output directory."""

    def run_benchmark(task, num_fewshot=0, **config):
        with patch(
                'backtracking_llm.benchmark.runner.Generator.from_pretrained',
                return_value=mock_generator):
            BenchmarkRunner(
                BenchmarkingConfig(model_name_or_path='test',
                                   evaluation=EvaluationConfig(
                                       tasks=[task],
                                       num_fewshot=num_fewshot,
                                       output_dir=str(tmp_path / 'out')),
                                   **config)).run()
        return tmp_path / 'out'

    return run_benchmark


def test_ifbench_responses_are_exported(monkeypatch, mock_generator,
                                        answer_with, run):
    prompts = ['Say hi. ', 'Use {{braces}} and \u00e9.']
    monkeypatch.setattr(
        datasets, 'load_dataset', lambda *_, **__: datasets.DatasetDict({
            'train':
                datasets.Dataset.from_list([{
                    'prompt': prompt
                } for prompt in prompts])
        }))
    answer_with(['Hi!\n\nBye.', ''])

    # The official benchmark has no examples, so the setting has no effect.
    output_dir = run('ifbench',
                     num_fewshot=1,
                     operator_to_tune='ProbabilityThreshold')

    assert mock_generator.stream_batch.call_args.args[0] == prompts
    for name in ('baseline', 'ProbabilityThreshold'):
        lines = (output_dir / f'{name}_ifbench.jsonl').read_text(
            encoding='utf-8').splitlines()
        assert [json.loads(line) for line in lines] == [{
            'prompt': prompts[0],
            'response': 'Hi!\n\nBye.'
        }, {
            'prompt': prompts[1],
            'response': ''
        }]


@pytest.mark.usefixtures('livecodebench_files')
def test_livecodebench_code_is_exported(mock_generator, answer_with, run):
    answer_with([
        'First:\n```python\nold\n```\nNew:\n```python\nx = 1\n\nprint(x)\n```',
        'No code, or an unfinished block:\n```python\nx',
        '',
    ])

    output_dir = run('livecodebench_v6', num_fewshot=1)

    newest, with_starter_code, oldest = (
        mock_generator.stream_batch.call_args.args[0])
    assert 'Print 1.' in newest
    for prompt in (newest, with_starter_code, oldest):
        assert prompt.count('### Question:') == 1
    assert '```python\nclass Solution:\n    pass\n```' in with_starter_code
    assert 'Add two numbers.' in oldest
    exported = json.loads(
        (output_dir /
         'baseline_livecodebench_v6.json').read_text(encoding='utf-8'))
    assert exported == [{
        'question_id': '9',
        'code_list': ['x = 1\n\nprint(x)']
    }, {
        'question_id': '10',
        'code_list': ['']
    }, {
        'question_id': 'abc1',
        'code_list': ['']
    }]


def test_tasks_scored_by_lm_eval_are_not_exported(run, arithmetic_task):
    output_dir = run(arithmetic_task)

    assert sorted(path.name for path in output_dir.iterdir()) == [
        'baseline_results.json', 'responses'
    ]
