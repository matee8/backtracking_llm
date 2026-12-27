"""Compares runs that the benchmark runner saved."""

import importlib
import importlib.util
import json
import pathlib
import shutil
from unittest.mock import patch

import datasets
import pytest

from backtracking_llm.benchmark import tasks
from backtracking_llm.benchmark.config import (BenchmarkingConfig,
                                               EvaluationConfig)
from backtracking_llm.benchmark.runner import BenchmarkRunner

# pylint: disable=missing-function-docstring
# pylint: disable=redefined-outer-name

SCRIPT = (pathlib.Path(__file__).parents[2] / 'scripts' /
          'compare_benchmarks.py')


@pytest.fixture(scope='module')
def script():
    spec = importlib.util.spec_from_file_location('compare_benchmarks', SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def run_benchmark(mock_generator, make_result, tmp_path):
    """Saves a baseline and an operator run with the given answers.

    Answers that end with `...` are cut off by the token limit.
    """

    def run(task, baseline_answers, operator_answers, seed=0, model='model'):
        mock_generator.stream_batch.side_effect = (
            lambda prompts, operator, **_: enumerate(
                make_result(answer.removesuffix('...'), answer.endswith('...'))
                for answer in (operator_answers
                               if operator else baseline_answers)))
        output_dir = tmp_path / 'results' / model / str(seed)
        with patch(
                'backtracking_llm.benchmark.runner.Generator.from_pretrained',
                return_value=mock_generator):
            BenchmarkRunner(
                BenchmarkingConfig(model_name_or_path=model,
                                   operator_to_tune='ProbabilityThreshold',
                                   operator_params={'min_probability': 0.1},
                                   evaluation=EvaluationConfig(
                                       tasks=[task],
                                       seed=seed,
                                       output_dir=str(output_dir)))).run()
        return output_dir

    return run


@pytest.fixture
def get_rows(script, monkeypatch, capsys, tmp_path):
    """Runs the script and returns the cells of each table row."""

    def run_script(directory='results'):
        monkeypatch.setattr('sys.argv', ['script', str(tmp_path / directory)])
        capsys.readouterr()
        script.main()
        lines = capsys.readouterr().out.splitlines()
        return [[cell.strip()
                 for cell in line.split('|')[1:-1]]
                for line in lines
                if line.startswith('|') and not line.startswith(('| Benchmark',
                                                                 '|---'))]

    return run_script


def make_run(script, scores, seeds=(0,)):
    return script.Run({
        ('task', number, seed): score for number, score in enumerate(scores)
        for seed in seeds
    })


def write_official_scores(path, docs, passed):
    """Writes the files of the IFBench or LiveCodeBench scorer."""
    if path.name.endswith('ifbench'):
        lines = [
            json.dumps({
                'prompt': doc['prompt'].strip(),
                'follow_all_instructions': passed
            }) for doc in docs
        ]
        path.with_name(f'{path.name}-eval_results_loose.jsonl').write_text(
            '\n'.join(lines), encoding='utf-8')
        return
    results = [{
        'question_id': doc['question_id'],
        'graded_list': [passed]
    } for doc in docs]
    start = f'{path.name}_codegeneration_output_eval'
    path.with_name(f'{start}_all.json').write_text(json.dumps(results),
                                                   encoding='utf-8')
    # The scorer also writes this file, which is not a run.
    path.with_name(f'{start}.json').write_text('[]', encoding='utf-8')


@pytest.mark.parametrize('seeds', [(0,), (0, 1)])
def test_interval_matches_calculated_values(script, seeds):
    # 100 of 1,000 questions improve and 50 get worse. The standard error is
    # sqrt(0.15 - 0.05**2) / sqrt(1000) = 0.0121. Repeating every answer with a
    # second seed adds no information, so the interval must not shrink.
    baseline = make_run(script, [0] * 100 + [1] * 50 + [1] * 850, seeds)
    run = make_run(script, [1] * 100 + [0] * 50 + [1] * 850, seeds)

    mean, low, high = script.compare(run, baseline)

    assert mean == pytest.approx(0.05)
    assert low == pytest.approx(0.05 - 1.96 * 0.0121, abs=0.002)
    assert high == pytest.approx(0.05 + 1.96 * 0.0121, abs=0.002)


def test_only_shared_questions_are_compared(script):
    baseline = make_run(script, [1, 0])
    run = make_run(script, [1, 0, 1, 1])

    assert script.compare(run, baseline) == (0, 0, 0)
    assert script.compare(run, script.Run()) is None


def test_runs_with_several_seeds_are_combined(run_benchmark, get_rows,
                                              arithmetic_task):
    run_benchmark(arithmetic_task, ['2', '3', 'x', '...'],
                  ['2', '3', '4...', '...'])
    run_benchmark(arithmetic_task, ['2', '3', 'x', 'x'], ['2', '3', '4', 'x'],
                  seed=1)

    baseline, operator = get_rows()

    assert baseline == ['arithmetic', 'baseline', '8', '50.0%', '', '12.5%']
    assert operator[:4] == [
        'arithmetic', 'ProbabilityThreshold(min_probability=0.1)', '8', '75.0%'
    ]
    assert operator[4].startswith('+25.0 (+0.0 to +')
    # An answer that was cut off can still be correct.
    assert operator[5] == '25.0%'


def test_models_are_not_mixed(run_benchmark, get_rows, arithmetic_task):
    run_benchmark(arithmetic_task, ['2'] * 4, ['2'] * 4, model='a')
    run_benchmark(arithmetic_task, ['x'] * 4, ['x'] * 4, model='b')

    assert [row[3] for row in get_rows()] == ['25.0%', '25.0%', '0.0%', '0.0%']


def test_repeated_questions_are_counted_separately(monkeypatch, run_benchmark,
                                                   get_rows, arithmetic_task):
    question = {'question': '1 + 1 =', 'answer': '2'}
    monkeypatch.setitem(
        arithmetic_task, 'custom_dataset',
        lambda **_: {'test': datasets.Dataset.from_list([question] * 2)})

    run_benchmark(arithmetic_task, ['2', '...'], ['2', '2'])

    assert [row[5] for row in get_rows()] == ['50.0%', '0.0%']


def test_newest_answers_of_continued_run_are_used(monkeypatch, run_benchmark,
                                                  get_rows, arithmetic_task):
    question = {'question': '1 + 1 =', 'answer': '2'}
    monkeypatch.setitem(
        arithmetic_task, 'custom_dataset',
        lambda **_: {'test': datasets.Dataset.from_list([question] * 2)})
    run_benchmark(arithmetic_task, ['...', '...'], ['2', '2'])
    # The log keeps the old answers, because the settings are part of a request.
    arithmetic_task['generation_kwargs']['until'] = ['Q:']
    run_benchmark(arithmetic_task, ['2', '2'], ['2', '...'])

    assert [row[5] for row in get_rows()] == ['0.0%', '50.0%']


def test_each_filter_of_a_task_has_its_own_rows(run_benchmark, get_rows,
                                                arithmetic_task):
    # Like `gsm8k`, which accepts a number anywhere or only after `####`.
    arithmetic_task['filter_list'] = [{
        'name':
            name,
        'filter': [{
            'function': 'regex',
            'regex_pattern': pattern
        }, {
            'function': 'take_first'
        }]
    } for name, pattern in (('strict', r'#### (\d+)'), ('flexible', r'(\d+)'))]
    run_benchmark(arithmetic_task, ['2', '2', '2', '2...'], ['#### 2'] * 4)

    rows = {(row[0], row[1]): (row[3], row[5]) for row in get_rows()}

    operator = 'ProbabilityThreshold(min_probability=0.1)'
    assert rows == {
        ('arithmetic (strict)', 'baseline'): ('0.0%', '25.0%'),
        ('arithmetic (strict)', operator): ('25.0%', '0.0%'),
        ('arithmetic (flexible)', 'baseline'): ('25.0%', '25.0%'),
        ('arithmetic (flexible)', operator): ('25.0%', '0.0%'),
    }


def test_several_phases_raise(run_benchmark, get_rows, arithmetic_task):
    # Other seeds stand for other questions, so no answer appears twice.
    run_benchmark(arithmetic_task, ['2'] * 4, ['2'] * 4, model='tune/a')
    run_benchmark(arithmetic_task, ['2'] * 4, ['2'] * 4, 1, model='final/a')

    with pytest.raises(SystemExit, match='several phases: final, tune'):
        get_rows()


@pytest.mark.parametrize('directory', ['results/tune', 'results/tune/a'])
def test_single_phase_is_compared(run_benchmark, get_rows, arithmetic_task,
                                  directory):
    run_benchmark(arithmetic_task, ['2'] * 4, ['2'] * 4, model='tune/a')
    run_benchmark(arithmetic_task, ['x'] * 4, ['x'] * 4, model='final/a')

    assert [row[3] for row in get_rows(directory)] == ['25.0%', '25.0%']


def test_phase_names_match_benchmark_script(monkeypatch, script):
    monkeypatch.syspath_prepend(SCRIPT.parent)
    run_benchmarks = importlib.import_module('run_benchmarks')

    assert set(script.PHASES) == set(run_benchmarks.PHASES)


def test_repeated_answers_raise(run_benchmark, get_rows, arithmetic_task,
                                tmp_path):
    run_benchmark(arithmetic_task, ['2'] * 4, ['2'] * 4, model='model')
    shutil.copytree(tmp_path / 'results/model', tmp_path / 'results/other')

    with pytest.raises(SystemExit,
                       match='repeats an answer .*, '
                       'arithmetic, question 0, seed 0'):
        get_rows()


def test_official_scores_are_read(monkeypatch, run_benchmark, get_rows):
    documents = {
        'ifbench': [{
            'prompt': 'a '
        }, {
            'prompt': 'b'
        }],
        'livecodebench_v6': [{
            'question_id': name,
            'contest_date': '',
            'question_content': name,
            'starter_code': ''
        } for name in ('1', '2')]
    }
    for task, docs in documents.items():
        task_config = dict(tasks.EXPORTED_TASKS[task])
        task_config.pop('dataset_path', None)
        split = task_config['test_split']
        data = {split: datasets.Dataset.from_list(docs)}
        task_config['custom_dataset'] = lambda data=data, **_: data
        monkeypatch.setitem(tasks.EXPORTED_TASKS, task, task_config)
        output_dir = run_benchmark(task, ['x', 'y'], ['x', 'y'], model=task)

        assert [row[3] for row in get_rows()][-2:] == ['not scored'] * 2

        write_official_scores(output_dir / f'baseline_{task}', docs, False)
        write_official_scores(output_dir / f'ProbabilityThreshold_{task}', docs,
                              True)

        assert [row[3] for row in get_rows()][-2:] == ['0.0%', '100.0%']


def test_missing_runs_raise(get_rows, capsys):
    with pytest.raises(SystemExit):
        get_rows()

    assert 'no finished runs found' in capsys.readouterr().err
