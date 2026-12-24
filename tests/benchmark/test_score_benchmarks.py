"""Prepares and collects files for the official scorers."""

import importlib.util
import json
import pathlib

import huggingface_hub
import pytest

from backtracking_llm.benchmark import tasks

# pylint: disable=missing-function-docstring
# pylint: disable=redefined-outer-name

SCRIPT = pathlib.Path(__file__).parents[2] / 'scripts' / 'score_benchmarks.py'
IFBENCH_RESULTS = 'baseline_ifbench-eval_results_loose.jsonl'
LIVECODEBENCH_RESULTS = (
    'baseline_livecodebench_v6_codegeneration_output_eval_all.json')
# The fixture for all benchmark tests makes a temporary directory the current
# one.
JOBS = pathlib.Path('scoring')
RESULTS = pathlib.Path('results')


@pytest.fixture
def run(monkeypatch, tmp_path):
    """Runs one step of the script."""
    spec = importlib.util.spec_from_file_location('score_benchmarks', SCRIPT)
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    data = {'test.jsonl': ['1', '2'], 'test2.jsonl': ['3']}
    for name, question_ids in data.items():
        (tmp_path / name).write_text(
            '\n'.join(json.dumps({'question_id': i}) for i in question_ids),
            'utf-8')
    monkeypatch.setattr(tasks, 'LIVECODEBENCH_FILES', tuple(data))
    monkeypatch.setattr(huggingface_hub, 'hf_hub_download',
                        lambda _, name, **__: str(tmp_path / name))

    def run_script(step):
        monkeypatch.setattr('sys.argv', ['script', step, str(RESULTS)])
        script.main()

    return run_script


def add_responses(model):
    (RESULTS / model).mkdir(parents=True)
    (RESULTS / model / 'baseline_ifbench.jsonl').write_text(model, 'utf-8')
    answers = [{'question_id': i, 'code_list': ['']} for i in ('3', '1')]
    (RESULTS / model / 'baseline_livecodebench_v6.json').write_text(
        json.dumps(answers), 'utf-8')


def test_results_end_up_next_to_responses(run):
    add_responses('a')
    add_responses('b')

    run('prepare')

    problems = (JOBS / 'problems.jsonl').read_text('utf-8').splitlines()
    assert [json.loads(line)['question_id'] for line in problems] == ['1', '3']
    for model in ('a', 'b'):
        for name in ('baseline_ifbench.jsonl',
                     'baseline_livecodebench_v6.json'):
            assert ((JOBS / model /
                     name).read_text('utf-8') == (RESULTS / model /
                                                  name).read_text('utf-8'))
        for name in (IFBENCH_RESULTS, LIVECODEBENCH_RESULTS):
            (JOBS / model / name).write_text(f'{model} {name}', 'utf-8')

    run('collect')

    for model in ('a', 'b'):
        for name in (IFBENCH_RESULTS, LIVECODEBENCH_RESULTS):
            assert (RESULTS / model /
                    name).read_text('utf-8') == f'{model} {name}'


def test_scored_responses_are_skipped(run, capsys):
    add_responses('a')
    (RESULTS / 'a' / IFBENCH_RESULTS).write_text('', 'utf-8')
    (RESULTS / 'a' / LIVECODEBENCH_RESULTS).write_text('', 'utf-8')

    run('prepare')

    assert 'Nothing to score' in capsys.readouterr().out
    assert not JOBS.exists()


def test_missing_results_are_reported(run, capsys):
    add_responses('a')
    run('prepare')
    (JOBS / 'a' / IFBENCH_RESULTS).write_text('', 'utf-8')

    run('collect')

    output = capsys.readouterr().out
    assert 'Scored a/baseline_ifbench.jsonl' in output
    assert 'No results for a/baseline_livecodebench_v6.json' in output


def test_earlier_jobs_are_not_mixed_with_new_ones(run, capsys):
    add_responses('a')
    run('prepare')

    with pytest.raises(SystemExit):
        run('prepare')

    assert 'already exists' in capsys.readouterr().err
