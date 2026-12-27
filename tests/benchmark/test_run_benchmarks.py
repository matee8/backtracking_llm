"""Runs the script for the benchmarks with a tiny model on the CPU."""

import importlib
import json
import pathlib
import subprocess
import sys

import pytest

from backtracking_llm.benchmark import resolution
from backtracking_llm.benchmark.config import (BenchmarkingConfig,
                                               EvaluationConfig,
                                               GenerationConfig)

# pylint: disable=missing-function-docstring
# pylint: disable=redefined-outer-name

SCRIPTS = pathlib.Path(__file__).parents[2] / 'scripts'
CHOSEN = {
    'qwen3.5-0.8b': ['ProbabilityThreshold_0.05', 'WindowedSurprisal_2.0'],
    'qwen3.5-2b': ['ProbabilityThreshold_0.1', 'WindowedSurprisal_1.5'],
    'qwen3.5-4b': ['ProbabilityThreshold_0.05', 'WindowedSurprisal_1.5'],
}


@pytest.fixture
def script(monkeypatch):
    """Imports the script by name, so that new processes can import it too."""
    monkeypatch.syspath_prepend(SCRIPTS)
    module = importlib.import_module('run_benchmarks')
    monkeypatch.setattr(module, 'CHOSEN_CONFIGURATIONS', CHOSEN)
    monkeypatch.setenv('USE_HUB_KERNELS', 'YES')
    monkeypatch.setenv('PYTORCH_CUDA_ALLOC_CONF', '')
    return module


@pytest.fixture
def run(monkeypatch, capsys, script):
    """Runs the script and returns what it prints."""

    def run_script(*args):
        monkeypatch.setattr('sys.argv', ['run_benchmarks.py', *args])
        script.main()
        return capsys.readouterr().out

    return run_script


@pytest.fixture
def started(monkeypatch, script):
    """Replaces the processes, and returns the directories of started jobs."""
    directories = []

    def run_in_process(job):
        directories.append(job.evaluation.output_dir)
        finish(script, job)
        return True

    monkeypatch.setattr(script, 'run_in_process', run_in_process)
    return directories


@pytest.fixture
def tiny_job(monkeypatch, tmp_path, model_path):
    """Creates jobs that a new process can run without a download."""
    monkeypatch.setenv('HF_HUB_OFFLINE', '1')
    monkeypatch.setenv('HF_DATASETS_CACHE', str(tmp_path / 'cache'))
    questions = tmp_path / 'questions.jsonl'
    questions.write_text('\n'.join(
        json.dumps({
            'question': f'1 + {n} =',
            'answer': str(n + 1)
        }) for n in range(3)),
                         encoding='utf-8')
    task = {
        'dataset_path': 'json',
        'dataset_kwargs': {
            'data_files': {
                'test': str(questions)
            }
        },
        'output_type': 'generate_until',
        'test_split': 'test',
        'doc_to_text': '{{question}}',
        'doc_to_target': '{{answer}}',
        'metric_list': [{
            'metric': 'exact_match'
        }]
    }

    def create(name, operator=None, task_name='arithmetic'):
        return BenchmarkingConfig(model_name_or_path=model_path,
                                  run_baseline=operator is None,
                                  operator_to_tune=operator,
                                  generation=GenerationConfig(max_new_tokens=5),
                                  evaluation=EvaluationConfig(
                                      tasks=[{
                                          **task, 'task': task_name
                                      }],
                                      output_dir=f'benchmark_results/{name}'))

    return create


def finish(script, job):
    path = script.get_results_path(job)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('{}', encoding='utf-8')


def create_all_jobs(script):
    return [
        job for phase, models in script.PHASES.items()
        for job in script.create_jobs(phase, list(models))
    ]


def get_questions(script, phase, model):
    """Returns the MMLU-Pro questions of a model as (task, number) pairs."""
    samples = script.create_jobs(phase, [model])[0].evaluation.samples
    return [(task, n) for task, numbers in samples.items() for n in numbers]


def test_tuning_and_final_questions_do_not_overlap(script):
    tune = get_questions(script, 'tune', 'qwen3.5-2b')
    final = get_questions(script, 'final', 'qwen3.5-2b')
    nanbeige = get_questions(script, 'final', 'nanbeige4.3-3b')

    assert (len(tune), len(final), len(nanbeige)) == (280, 1008, 280)
    assert len(set(tune + final)) == 1288
    assert set(nanbeige) < set(final)
    assert all(0 <= n < script.MMLU_PRO_SIZES[task.removeprefix('mmlu_pro_')]
               for task, n in tune + final)


def test_questions_never_change(script):
    # Other questions would make saved results useless.
    assert script.MMLU_PRO_QUESTIONS['mmlu_pro_math'][:5] == [
        1209, 873, 0, 87, 46
    ]


@pytest.mark.parametrize('phase, model, n_jobs', [
    ('tune', 'qwen3.5-0.8b', 5),
    ('tune', 'qwen3.5-2b', 5),
    ('tune', 'qwen3.5-4b', 5),
    ('final', 'qwen3.5-0.8b', 6),
    ('final', 'qwen3.5-2b', 12),
    ('final', 'qwen3.5-4b', 15),
    ('final', 'nanbeige4.3-3b', 3),
    ('thinking', 'qwen3.5-0.8b', 2),
])
def test_phases_have_the_planned_jobs(script, phase, model, n_jobs):
    jobs = script.create_jobs(phase, [model])

    assert len(jobs) == n_jobs
    thinks = phase == 'thinking' or model == 'nanbeige4.3-3b'
    assert all(job.evaluation.enable_thinking is thinks for job in jobs)


def test_every_job_has_its_own_directory(script):
    directories = {job.evaluation.output_dir for job in create_all_jobs(script)}

    assert len(directories) == 53
    assert ('benchmark_results/final/qwen3.5-2b/ProbabilityThreshold_0.1/'
            'aime_seed1') in directories


def test_every_job_has_valid_operator_settings(script):
    for job in create_all_jobs(script):
        # A job without an operator must run the baseline, and only then.
        assert job.run_baseline is (job.operator_to_tune is None)
        if job.operator_to_tune:
            resolution.resolve_operator_class(
                job.operator_to_tune)(**job.operator_params)


def test_nanbeige_uses_the_settings_chosen_for_2b(script):
    params = [[
        job.operator_params for job in script.create_jobs('final', [model])[:3]
    ] for model in ('nanbeige4.3-3b', 'qwen3.5-2b')]

    assert params[0] == params[1]


def test_dry_run_lists_jobs(script, run, started):
    finish(script, script.create_jobs('thinking', ['qwen3.5-0.8b'])[0])

    output = run('thinking', '--dry-run')

    directory = 'benchmark_results/thinking/qwen3.5-0.8b'
    assert output.splitlines() == [
        f'[1/2] {directory}/baseline/ifbench_seed0: finished',
        f'[2/2] {directory}/CycleRepetition/ifbench_seed0: not finished',
    ]
    assert not started


def test_finished_jobs_are_skipped(script, run, started):
    jobs = script.create_jobs('tune', ['qwen3.5-2b'])
    finish(script, jobs[1])

    run('tune', '--model', 'qwen3.5-2b')

    assert started == [
        job.evaluation.output_dir for job in jobs if job is not jobs[1]
    ]


@pytest.mark.parametrize('model, missing', [
    ('qwen3.5-4b', 'qwen3.5-4b'),
    ('nanbeige4.3-3b', 'qwen3.5-2b'),
])
def test_final_needs_chosen_settings(monkeypatch, capsys, script, run, started,
                                     model, missing):
    monkeypatch.setattr(script, 'CHOSEN_CONFIGURATIONS', {
        k: v for k, v in CHOSEN.items() if k != missing
    })

    for options in ([], ['--model', model]):
        with pytest.raises(SystemExit):
            run('final', *options)
        assert f'settings chosen for {missing}' in capsys.readouterr().err
    assert not started


def test_model_without_jobs_raises(capsys, run, started):
    with pytest.raises(SystemExit):
        run('thinking', '--model', 'qwen3.5-4b')

    assert '`thinking` has no jobs for qwen3.5-4b' in capsys.readouterr().err
    assert not started


def test_failed_job_does_not_stop_the_others(monkeypatch, capsys, script, run,
                                             tiny_job):
    # The export for the IFBench scorer needs a prompt in every question, so
    # this job fails after it saved its results.
    jobs = [
        tiny_job('broken', task_name='ifbench'),
        tiny_job('operator', 'ProbabilityThreshold')
    ]
    monkeypatch.setattr(script, 'create_jobs', lambda *_: jobs)

    with pytest.raises(SystemExit) as error:
        run('tune')

    assert error.value.code == 1
    assert capsys.readouterr().out.endswith(
        '1 of 2 jobs failed:\nbenchmark_results/broken\n')
    # Without its results, the failed job runs again next time.
    assert [script.get_results_path(job).exists() for job in jobs
           ] == [False, True]
    assert pathlib.Path(
        'benchmark_results/broken/responses/baseline.jsonl').exists()


def test_comparison_reads_the_results(script, tiny_job):
    for job in (tiny_job('baseline'), tiny_job('op', 'ProbabilityThreshold')):
        script.run_job(job)
        assert script.get_results_path(job).exists()

    output = subprocess.run([
        sys.executable, SCRIPTS / 'compare_benchmarks.py', 'benchmark_results'
    ],
                            check=True,
                            capture_output=True,
                            text=True).stdout

    assert '| arithmetic | baseline | 3 |' in output
    assert '| arithmetic | ProbabilityThreshold | 3 |' in output
