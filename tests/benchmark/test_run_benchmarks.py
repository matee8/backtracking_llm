"""Runs the script for the benchmarks with a tiny model on the CPU."""

import hashlib
import importlib
import json
import os
import pathlib
import signal
import subprocess
import sys

import datasets
import pytest

from backtracking_llm.benchmark import resolution
from backtracking_llm.benchmark.config import (BenchmarkingConfig,
                                               EvaluationConfig,
                                               GenerationConfig)

SCRIPTS = pathlib.Path(__file__).parents[2] / 'scripts'
CHOSEN = {
    'qwen3.5-0.8b': ['ProbabilityThreshold_0.05', 'WindowedSurprisal_2.0'],
    'qwen3.5-2b': ['ProbabilityThreshold_0.1', 'WindowedSurprisal_1.5'],
    'qwen3.5-4b': ['ProbabilityThreshold_0.05', 'WindowedSurprisal_1.5'],
}
# Runs the script with jobs that last until the test closes their input.
WAITING_JOBS = """
import os

def wait(job):
    print(os.getpid(), flush=True)
    os.read(0, 1)

if __name__ == '__main__':
    import run_benchmarks
    run_benchmarks.run_job = wait
    run_benchmarks.main()
"""

# Runs a job without reading the task files of lm-eval, which takes seconds.
FAST_JOB = """
import functools
import lm_eval.evaluator
import run_benchmarks
from lm_eval.tasks import TaskManager

original_run_job = run_benchmarks.run_job

def run_job(job):
    lm_eval.evaluator.TaskManager = functools.partial(
        TaskManager, include_defaults=False)
    original_run_job(job)
"""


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

    handler = signal.getsignal(signal.SIGTERM)
    yield run_script
    signal.signal(signal.SIGTERM, handler)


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
    questions = json.dumps(script.MMLU_PRO_QUESTIONS).encode()
    assert hashlib.sha256(questions).hexdigest() == (
        'd622bcc6b9f361a1e94ee3172f7fd0fa1df3c0c1e4d85ac91fd135b65a71c4ad')


@pytest.mark.parametrize('phase, model, n_jobs', [
    ('tune', 'qwen3.5-0.8b', 5),
    ('tune', 'qwen3.5-2b', 5),
    ('tune', 'qwen3.5-4b', 5),
    ('final', 'qwen3.5-0.8b', 7),
    ('final', 'qwen3.5-2b', 7),
    ('final', 'qwen3.5-4b', 15),
    ('final', 'nanbeige4.3-3b', 3),
    ('aime', 'qwen3.5-2b', 6),
    ('thinking', 'qwen3.5-0.8b', 2),
    ('validate', 'qwen3.5-0.8b', 1),
    ('validate', 'qwen3.5-2b', 1),
])
def test_phases_have_the_planned_jobs(script, phase, model, n_jobs):
    jobs = script.create_jobs(phase, [model])

    assert len(jobs) == n_jobs
    thinks = phase == 'thinking' or model == 'nanbeige4.3-3b'
    assert all(job.evaluation.enable_thinking is thinks for job in jobs)


def test_every_job_has_its_own_directory(script):
    directories = {job.evaluation.output_dir for job in create_all_jobs(script)}

    assert len(directories) == 57
    assert ('benchmark_results/aime/qwen3.5-2b/ProbabilityThreshold_0.1/'
            'aime_seed1') in directories


def test_final_runs_cycle_repetition_only_on_ifbench(script):
    directories = [
        job.evaluation.output_dir
        for job in script.create_jobs('final', list(script.PHASES['final']))
        if job.operator_to_tune == 'CycleRepetition'
    ]

    assert directories == [
        f'benchmark_results/final/{model}/CycleRepetition/ifbench_seed0'
        for model in ('qwen3.5-0.8b', 'qwen3.5-2b')
    ]


def test_only_the_aime_phase_has_a_higher_token_limit(script):
    limits = {
        phase: {
            job.generation.max_new_tokens
            for job in script.create_jobs(phase, list(models))
        } for phase, models in script.PHASES.items()
    }

    assert limits.pop('aime') == {32768}
    assert all(limit == {8192} for limit in limits.values())


def test_qwen_uses_its_published_sampling_settings(script):
    for job in create_all_jobs(script):
        settings = job.generation
        used = (settings.temperature, settings.top_p, settings.top_k,
                settings.presence_penalty)
        is_qwen = job.model_name_or_path.startswith('Qwen/')
        assert used == ((1.0, 0.95, 20, 1.5) if is_qwen else
                        (0.6, 0.95, 20, 0.0))


def test_every_job_has_valid_operator_settings(script):
    for job in create_all_jobs(script):
        # A job without an operator must run the baseline, and only then.
        assert job.run_baseline is (job.operator_to_tune is None)
        if job.operator_to_tune:
            resolution.resolve_operator_class(
                job.operator_to_tune)(**job.operator_params)


def test_validation_runs_the_baseline_on_all_ifeval_questions(script):
    jobs = script.create_jobs('validate', list(script.PHASES['validate']))
    final_job = script.create_jobs('final', ['qwen3.5-2b'])[0]

    assert [job.evaluation.output_dir for job in jobs] == [
        'benchmark_results/validate/qwen3.5-0.8b/baseline/ifeval_seed0',
        'benchmark_results/validate/qwen3.5-2b/baseline/ifeval_seed0',
    ]
    for job in jobs:
        assert job.run_baseline
        assert job.evaluation.tasks == ['ifeval']
        assert job.evaluation.samples is None
        assert job.evaluation.limit is None
        assert job.evaluation.seed == 0
        assert job.generation == final_job.generation


@pytest.mark.parametrize('phase',
                         ['tune', 'final', 'aime', 'thinking', 'validate'])
def test_baseline_only_creates_the_same_baseline_jobs(script, phase):
    models = list(script.PHASES[phase])

    jobs = script.create_jobs(phase, models, baseline_only=True)

    assert jobs
    assert jobs == [
        job for job in script.create_jobs(phase, models) if job.run_baseline
    ]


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


def test_baseline_only_needs_no_chosen_settings(monkeypatch, script, run,
                                                started):
    monkeypatch.setattr(script, 'CHOSEN_CONFIGURATIONS', {})
    directory = 'benchmark_results/final/qwen3.5-0.8b/baseline'

    output = run('final', '--baseline-only', '--dry-run')
    assert len(output.splitlines()) == 10
    assert not started

    run('final', '--baseline-only', '--model', 'qwen3.5-0.8b')
    assert started == [
        f'{directory}/mmlu_pro_seed0', f'{directory}/ifbench_seed0'
    ]


def test_model_without_jobs_raises(capsys, run, started):
    with pytest.raises(SystemExit):
        run('thinking', '--model', 'qwen3.5-4b')

    assert '`thinking` has no jobs for qwen3.5-4b' in capsys.readouterr().err
    assert not started


def test_failed_job_does_not_stop_the_others(monkeypatch, tmp_path, capsys,
                                             script, run, tiny_job):
    (tmp_path / 'fast_job.py').write_text(FAST_JOB, encoding='utf-8')
    monkeypatch.syspath_prepend(tmp_path)
    monkeypatch.setattr(script, 'run_job',
                        importlib.import_module('fast_job').run_job)
    # The export for the IFBench scorer needs a prompt in every question, so
    # this job fails after it saved its answers.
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


def test_sigterm_stops_the_job_and_the_script(monkeypatch, tmp_path):
    monkeypatch.setenv('PYTHONPATH', str(SCRIPTS))
    path = tmp_path / 'waiting_jobs.py'
    path.write_text(WAITING_JOBS, encoding='utf-8')

    # Leaving the block closes the input, so no job outlives a failed test.
    with subprocess.Popen([sys.executable, path, 'tune'],
                          stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE,
                          text=True) as process:
        assert process.stdout.readline().startswith('[1/15] ')
        job_id = int(process.stdout.readline())
        process.send_signal(signal.SIGTERM)

        assert process.wait(timeout=30) == 143
        with pytest.raises(ProcessLookupError):
            os.kill(job_id, 0)
        # No other job was started.
        assert process.stdout.read() == ''


def test_jobs_ignore_dataset_descriptions_of_hugging_face(
        monkeypatch, script, tiny_job):
    # `datasets` 3 cannot read the one of IFEval.
    monkeypatch.setattr(datasets.config, 'USE_PARQUET_EXPORT', True)
    seen = []
    monkeypatch.setattr(
        script.BenchmarkRunner, 'run',
        lambda _: seen.append(datasets.config.USE_PARQUET_EXPORT))

    script.run_job(tiny_job('baseline'))

    assert seen == [False]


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
