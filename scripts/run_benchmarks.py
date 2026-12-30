"""Runs the benchmarks that compare operators with plain generation.

The results are saved in `benchmark_results`. Run the same command again to
continue after an interruption, or to retry failed jobs.

Examples:
    python scripts/run_benchmarks.py tune --dry-run
    python scripts/run_benchmarks.py final --model qwen3.5-2b
    python scripts/run_benchmarks.py final --baseline-only
"""

import argparse
import dataclasses
import multiprocessing
import pathlib
import random
import signal
import sys
from typing import Any, Dict, List, Optional, Tuple

import check_gpu
import datasets

from backtracking_llm.benchmark.config import (BenchmarkingConfig,
                                               EvaluationConfig,
                                               GenerationConfig)
from backtracking_llm.benchmark.runner import BenchmarkRunner

OUTPUT_DIR = pathlib.Path('benchmark_results')

# The settings that `final` and `aime` use for each Qwen model, as names from
# `CONFIGURATIONS`. Choose the best one of each operator after `tune`, e.g.
# 'qwen3.5-2b': ['ProbabilityThreshold_0.05', 'WindowedSurprisal_2.0'].
CHOSEN_CONFIGURATIONS: Dict[str, List[str]] = {}

# The operator and its parameters.
CONFIGURATIONS: Dict[str, Tuple[Optional[str], Dict[str, Any]]] = {
    'baseline': (None, {}),
    'ProbabilityThreshold_0.05': ('ProbabilityThreshold', {
        'min_probability': 0.05,
        'backtrack_count': 1
    }),
    'ProbabilityThreshold_0.1': ('ProbabilityThreshold', {
        'min_probability': 0.1,
        'backtrack_count': 1
    }),
    'WindowedSurprisal_2.0': ('WindowedSurprisal', {
        'max_surprisal': 2.0,
        'window_size': 8
    }),
    'WindowedSurprisal_1.5': ('WindowedSurprisal', {
        'max_surprisal': 1.5,
        'window_size': 8
    }),
    'CycleRepetition': ('CycleRepetition', {}),
}
TUNE_CONFIGURATIONS = [
    'baseline', 'ProbabilityThreshold_0.05', 'ProbabilityThreshold_0.1',
    'WindowedSurprisal_2.0', 'WindowedSurprisal_1.5'
]
THINKING_CONFIGURATIONS = ['baseline', 'CycleRepetition']

# The number of questions per subject.
MMLU_PRO_SIZES = {
    'biology': 717,
    'business': 789,
    'chemistry': 1132,
    'computer_science': 410,
    'economics': 844,
    'engineering': 969,
    'health': 818,
    'history': 381,
    'law': 1101,
    'math': 1351,
    'other': 924,
    'philosophy': 499,
    'physics': 1299,
    'psychology': 798,
}
# The questions are sorted by source, so the first ones are not representative.
MMLU_PRO_QUESTIONS = {
    f'mmlu_pro_{subject}': random.Random(subject).sample(range(size), 92)
    for subject, size in MMLU_PRO_SIZES.items()
}


@dataclasses.dataclass
class Benchmark:
    """Questions that are answered in one job per seed.

    Attributes:
        name: The name for the output directory.
        tasks: The names of the lm-eval tasks.
        samples: The question numbers of each task, or None for all questions.
        seeds: The seeds to answer the questions with.
        max_new_tokens: The token limit of an answer.
        extra_configurations: The names of configurations to run in addition to
            those of the phase.
    """
    name: str
    tasks: List[str]
    samples: Optional[Dict[str, List[int]]] = None
    seeds: Tuple[int, ...] = (0,)
    max_new_tokens: int = check_gpu.MAX_ANSWER_TOKENS
    extra_configurations: Tuple[str, ...] = ()


def select_mmlu_pro(start: int, stop: int) -> Benchmark:
    """Selects a range of the random questions of every subject."""
    return Benchmark('mmlu_pro', ['mmlu_pro'], {
        task: numbers[start:stop]
        for task, numbers in MMLU_PRO_QUESTIONS.items()
    })


MMLU_PRO_TUNE = select_mmlu_pro(0, 20)
MMLU_PRO_FINAL = select_mmlu_pro(20, 92)
MMLU_PRO_SHORT = select_mmlu_pro(20, 40)
IFBENCH = Benchmark('ifbench', ['ifbench'])
# Without `presence_penalty`, most unfinished answers of the two smallest models
# ended in an exact loop here.
IFBENCH_LOOPS = dataclasses.replace(IFBENCH,
                                    extra_configurations=('CycleRepetition',))
IFEVAL = Benchmark('ifeval', ['ifeval'])
AIME = Benchmark('aime', ['aime24', 'aime25'], seeds=(0, 1))
AIME_LONG = dataclasses.replace(AIME, max_new_tokens=32768)
# The newest questions come first.
LIVECODEBENCH = Benchmark('livecodebench_v6', ['livecodebench_v6'],
                          {'livecodebench_v6': list(range(175))})

# The benchmarks of each model. Those that a model mostly cannot finish within
# the token limit are left out.
PHASES: Dict[str, Dict[str, List[Benchmark]]] = {
    'tune': {
        'qwen3.5-0.8b': [MMLU_PRO_TUNE],
        'qwen3.5-2b': [MMLU_PRO_TUNE],
        'qwen3.5-4b': [MMLU_PRO_TUNE],
    },
    'final': {
        'qwen3.5-0.8b': [MMLU_PRO_FINAL, IFBENCH_LOOPS],
        'qwen3.5-2b': [MMLU_PRO_FINAL, IFBENCH_LOOPS],
        'qwen3.5-4b': [MMLU_PRO_FINAL, IFBENCH, AIME, LIVECODEBENCH],
        'nanbeige4.3-3b': [MMLU_PRO_SHORT],
    },
    # With the usual limit, 87% of these answers were unfinished. The higher one
    # needs a GPU with 16 GB.
    'aime': {
        'qwen3.5-2b': [AIME_LONG],
    },
    'thinking': {
        'qwen3.5-0.8b': [IFBENCH],
    },
    # Qwen published IFEval scores of these models without thinking.
    'validate': {
        'qwen3.5-0.8b': [IFEVAL],
        'qwen3.5-2b': [IFEVAL],
    },
}


def get_configurations(phase: str, model_name: str,
                       baseline_only: bool) -> List[str]:
    """Returns the names of the configurations to run on every benchmark.

    Raises:
        ValueError: If the settings for `final` and `aime` were not chosen yet.
    """
    if baseline_only or phase == 'validate':
        return ['baseline']
    if phase == 'tune':
        return TUNE_CONFIGURATIONS
    if phase == 'thinking':
        return THINKING_CONFIGURATIONS
    # Nanbeige is not tuned, because it is too slow.
    tuned_name = ('qwen3.5-2b'
                  if model_name == 'nanbeige4.3-3b' else model_name)
    if not CHOSEN_CONFIGURATIONS.get(tuned_name):
        raise ValueError(
            f'`{phase}` for {model_name} needs the settings chosen for '
            f'{tuned_name}. Run `tune`, compare the results, and add the best '
            'settings to `CHOSEN_CONFIGURATIONS` in this script')
    return ['baseline', *CHOSEN_CONFIGURATIONS[tuned_name]]


def create_job(phase: str, model_name: str, configuration: str,
               benchmark: Benchmark, seed: int) -> BenchmarkingConfig:
    """Creates the settings of one job, with its own output directory."""
    model = check_gpu.MODELS[model_name]
    operator, operator_params = CONFIGURATIONS[configuration]
    thinking = phase == 'thinking' or model_name == 'nanbeige4.3-3b'
    output_dir = (OUTPUT_DIR / phase / model_name / configuration /
                  f'{benchmark.name}_seed{seed}')
    return BenchmarkingConfig(
        model_name_or_path=model['path'],
        model_kwargs=model['model_kwargs'],
        device=check_gpu.DEVICE,
        run_baseline=operator is None,
        operator_to_tune=operator,
        operator_params=operator_params,
        generation=GenerationConfig(max_new_tokens=benchmark.max_new_tokens,
                                    temperature=model['temperature'],
                                    top_k=check_gpu.TOP_K,
                                    top_p=check_gpu.TOP_P,
                                    presence_penalty=model['presence_penalty']),
        evaluation=EvaluationConfig(
            tasks=benchmark.tasks,
            samples=benchmark.samples,
            output_dir=str(output_dir),
            apply_chat_template=True,
            enable_thinking=thinking,
            think_end_token=check_gpu.THINK_END_TOKEN if thinking else None,
            batch_size=model['answer_batch_size'],
            seed=seed))


def create_jobs(phase: str,
                model_names: List[str],
                baseline_only: bool = False) -> List[BenchmarkingConfig]:
    """Creates all jobs of a phase for the given models, or only those that run
    the baseline.

    Raises:
        ValueError: If the settings for `final` and `aime` were not chosen yet.
    """
    jobs = []
    for model_name in model_names:
        configurations = get_configurations(phase, model_name, baseline_only)
        for benchmark in PHASES[phase][model_name]:
            extra = () if baseline_only else benchmark.extra_configurations
            jobs += [
                create_job(phase, model_name, configuration, benchmark, seed)
                for seed in benchmark.seeds
                for configuration in [*configurations, *extra]
            ]
    return jobs


def get_results_path(job: BenchmarkingConfig) -> pathlib.Path:
    """Returns the file that `BenchmarkRunner` writes after all answers."""
    name = 'baseline_results.json'
    if job.operator_to_tune:
        name = f'{job.operator_to_tune}_eval.json'
    return pathlib.Path(job.evaluation.output_dir) / name


def run_job(job: BenchmarkingConfig) -> None:
    """Runs a job in the current process."""
    # Hugging Face describes IFEval with a data type that `datasets` 3 does not
    # know. Without this extra description, the questions load normally.
    datasets.config.USE_PARQUET_EXPORT = False
    BenchmarkRunner(job).run()


def run_in_process(job: BenchmarkingConfig) -> bool:
    """Runs a job in its own process and returns whether it succeeded.

    Its memory is freed even if it crashes or runs out of memory.
    """
    process = multiprocessing.get_context('spawn').Process(target=run_job,
                                                           args=(job,))
    process.start()
    try:
        process.join()
    finally:
        # Only has an effect after Ctrl+C or SIGTERM.
        process.terminate()
        process.join()
    return process.exitcode == 0


def run_jobs(jobs: List[BenchmarkingConfig]) -> List[BenchmarkingConfig]:
    """Runs all jobs that are not finished, and returns those that failed."""
    failed = []
    for number, job in enumerate(jobs, start=1):
        print(describe_job(number, len(jobs), job), flush=True)
        if not get_results_path(job).exists() and not run_in_process(job):
            failed.append(job)
    return failed


def describe_job(number: int, n_jobs: int, job: BenchmarkingConfig) -> str:
    """Returns a line with the directory of a job and if it is finished."""
    state = 'finished' if get_results_path(job).exists() else 'not finished'
    return f'[{number}/{n_jobs}] {job.evaluation.output_dir}: {state}'


def main() -> None:
    """Runs or lists the jobs that the command line selects."""
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('phase', choices=PHASES)
    parser.add_argument('--model',
                        choices=check_gpu.MODELS,
                        help='only run the jobs of this model')
    parser.add_argument('--baseline-only',
                        action='store_true',
                        help='only run the jobs without an operator')
    parser.add_argument('--dry-run',
                        action='store_true',
                        help='only list the jobs and whether they are finished')
    args = parser.parse_args()

    model_names = list(PHASES[args.phase])
    if args.model:
        if args.model not in model_names:
            parser.error(f'`{args.phase}` has no jobs for {args.model}, only '
                         f"for {', '.join(model_names)}")
        model_names = [args.model]
    try:
        jobs = create_jobs(args.phase, model_names, args.baseline_only)
    except ValueError as e:
        parser.error(str(e))

    if args.dry_run:
        for number, job in enumerate(jobs, start=1):
            print(describe_job(number, len(jobs), job))
        return

    check_gpu.set_environment()
    # By default, SIGTERM ends this process at once and leaves the job running.
    # An exception stops the job first, like Ctrl+C. 143 means SIGTERM.
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    failed = run_jobs(jobs)
    if failed:
        print(f'\n{len(failed)} of {len(jobs)} jobs failed:')
        for job in failed:
            print(job.evaluation.output_dir)
        sys.exit(1)


if __name__ == '__main__':
    main()
