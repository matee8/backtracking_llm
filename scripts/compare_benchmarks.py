"""Compares benchmark runs with the baseline of the same model.

Reads every finished run below a directory and prints one table per model. The
output files of the official IFBench and LiveCodeBench scorers must be next to
the responses that they belong to. Phases of `run_benchmarks.py` cannot be
combined, because they use other questions or another thinking mode.

Example: python scripts/compare_benchmarks.py benchmark_results/final
"""

import argparse
import collections
import dataclasses
import json
import pathlib
import sys
from typing import Any, DefaultDict, Dict, List, Optional, Tuple

import numpy as np

# Tasks that start with one of these names are reported together.
TASK_GROUPS = ('mmlu_pro', 'aime')
N_RESAMPLES = 10_000
# The directories that `run_benchmarks.py` creates. Importing them from there
# would load PyTorch.
PHASES = ('tune', 'final', 'aime', 'thinking', 'validate')

# The task, the number of the question and the seed.
Key = Tuple[str, int, int]


@dataclasses.dataclass
class Run:
    """The answers of one operator, or of the baseline, to one benchmark.

    Attributes:
        scores: The score of each answer. Empty until the official scorer ran.
        is_unfinished: Whether each answer was cut off by the token limit.
    """
    scores: Dict[Key, float] = dataclasses.field(default_factory=dict)
    is_unfinished: Dict[Key, bool] = dataclasses.field(default_factory=dict)


# The runs by benchmark and name.
Runs = DefaultDict[str, DefaultDict[str, Run]]


def read_runs(directory: pathlib.Path) -> Dict[str, Runs]:
    """Reads all finished runs below a directory.

    Returns:
        The runs of each model. Runs with other model settings, such as a
        quantized model, count as another model.

    Raises:
        SystemExit: If the runs belong to several phases, or if two runs contain
            the same answer.
    """
    models: Dict[str, Runs] = {}
    phases = set()
    paths = [
        *directory.rglob('baseline_results.json'),
        *directory.rglob('*_eval.json')
    ]
    for path in sorted(paths):
        file_name = path.stem.removesuffix('_results').removesuffix('_eval')
        log_path = path.parent / 'responses' / f'{file_name}.jsonl'
        if not log_path.exists():
            continue  # The LiveCodeBench scorer uses the same ending.
        phases.update(set(path.relative_to(directory).parts) & set(PHASES))
        if len(phases) > 1:
            sys.exit(f"'{directory}' contains several phases: "
                     f"{', '.join(sorted(phases))}. Pass the directory of one.")
        settings, is_unfinished = read_responses(log_path)
        seed = settings.pop('seed')
        name = settings.pop('operator', 'baseline')
        params = settings.pop('operator_params', None)
        if params:
            values = ', '.join(f'{k}={v}' for k, v in sorted(params.items()))
            name = f'{name}({values})'

        runs = models.setdefault(
            json.dumps(settings, sort_keys=True),
            collections.defaultdict(lambda: collections.defaultdict(Run)))
        samples = json.loads(path.read_text(encoding='utf-8'))['samples']
        for task, task_samples in samples.items():
            benchmark = next((g for g in TASK_GROUPS if task.startswith(g)),
                             task)
            official_scores = read_official_scores(path.parent, file_name, task)
            # Some tasks, such as `gsm8k`, score each answer in several ways.
            has_filters = len({sample['filter'] for sample in task_samples}) > 1
            reached_limits: Dict[int, bool] = {}
            for sample in task_samples:
                number = sample['doc_id']
                if number not in reached_limits:
                    prompt = sample['arguments'][0][0]
                    reached_limits[number] = is_unfinished[prompt].pop(0)
                label = (f"{benchmark} ({sample['filter']})"
                         if has_filters else benchmark)
                run = runs[label][name]
                key = (task, number, seed)
                if key in run.is_unfinished:
                    sys.exit(f"'{path}' repeats an answer of another run: "
                             f'{name}, {task}, question {number}, seed {seed}. '
                             'Pass a directory that contains only one of them.')
                run.is_unfinished[key] = reached_limits[number]
                score = get_score(sample, official_scores)
                if score is not None:
                    run.scores[key] = score
    return models


def read_responses(
        path: pathlib.Path) -> Tuple[Dict[str, Any], Dict[str, List[bool]]]:
    """Reads the file with all responses of a run.

    Returns:
        The settings of the run, and whether the responses to each prompt were
        cut off by the token limit. Repeated prompts are in their usual order.
        If a run was continued with other request settings, only the newest
        response counts.
    """
    with open(path, 'r', encoding='utf-8') as f:
        settings, *entries = map(json.loads, f)
    newest = {
        (entry['request']['sample'], entry['request']['prompt']):
            entry['reached_limit'] for entry in entries
    }
    is_unfinished = collections.defaultdict(list)
    for (_, prompt), reached_limit in sorted(newest.items()):
        is_unfinished[prompt].append(reached_limit)
    return settings, is_unfinished


def read_official_scores(directory: pathlib.Path, file_name: str,
                         task: str) -> Dict[str, float]:
    """Reads what an official scorer wrote, by prompt or question ID."""
    path = directory / f'{file_name}_{task}'
    if task == 'ifbench':
        path = path.with_name(f'{path.name}-eval_results_loose.jsonl')
        if path.exists():
            with open(path, 'r', encoding='utf-8') as f:
                results = [json.loads(line) for line in f]
            return {
                result['prompt'].strip():
                    float(result['follow_all_instructions'])
                for result in results
            }
    if task == 'livecodebench_v6':
        path = path.with_name(
            f'{path.name}_codegeneration_output_eval_all.json')
        if path.exists():
            return {
                result['question_id']: float(result['graded_list'][0])
                for result in json.loads(path.read_text(encoding='utf-8'))
            }
    return {}


def get_score(sample: Dict[str, Any],
              official_scores: Dict[str, float]) -> Optional[float]:
    """Returns the score of an answer, or None if it was not scored yet."""
    if sample['metrics'] != ['bypass']:
        return float(sample[sample['metrics'][0]])
    doc = sample['doc']
    # Some prompts of the scorer differ in the spaces at the end.
    return official_scores.get(doc.get('question_id') or doc['prompt'].strip())


def compare(run: Run, baseline: Run) -> Optional[Tuple[float, float, float]]:
    """Compares the answers to the questions that both runs answered.

    Whole questions are resampled, because answers to the same question with
    different seeds are not independent.

    Returns:
        The mean difference and the bounds of its 95% interval, or None without
        shared questions.
    """
    differences: DefaultDict[Tuple[str, int],
                             List[float]] = collections.defaultdict(list)
    for (task, number, seed), score in run.scores.items():
        if (task, number, seed) in baseline.scores:
            differences[task,
                        number].append(score -
                                       baseline.scores[task, number, seed])
    if not differences:
        return None
    means = np.array([np.mean(values) for values in differences.values()])
    resampled = np.random.default_rng(0).choice(means,
                                                (N_RESAMPLES, len(means)))
    low, high = np.percentile(resampled.mean(axis=1), [2.5, 97.5])
    return means.mean(), low, high


def print_table(runs: Runs) -> None:
    """Prints the runs of one model as a Markdown table, in percent."""
    print('| Benchmark | Run | Answers | Score | Difference (95% interval) | '
          'Unfinished |')
    print('|---|---|---|---|---|---|')
    for benchmark, runs_by_name in sorted(runs.items()):
        baseline = runs_by_name.get('baseline', Run())
        for name, run in sorted(runs_by_name.items(),
                                key=lambda item:
                                (item[0] != 'baseline', item[0])):
            score = 'not scored'
            difference = ''
            result = None
            if len(run.scores) == len(run.is_unfinished):
                score = f'{np.mean(list(run.scores.values())):.1%}'
                if name != 'baseline':
                    result = compare(run, baseline)
            if result:
                mean, low, high = (100 * value for value in result)
                difference = f'{mean:+.1f} ({low:+.1f} to {high:+.1f})'
            n_shared = len(run.is_unfinished.keys() &
                           baseline.is_unfinished.keys())
            n_answers = str(len(run.is_unfinished))
            if n_shared < len(run.is_unfinished):
                n_answers += f' ({n_shared} shared)'
            unfinished = f'{np.mean(list(run.is_unfinished.values())):.1%}'
            print(f'| {benchmark} | {name} | {n_answers} | {score} | '
                  f'{difference} | {unfinished} |')


def main() -> None:
    """Prints the comparison for the directory from the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=pathlib.Path)
    models = read_runs(parser.parse_args().directory)
    if not models:
        parser.error('no finished runs found')
    for settings, runs in models.items():
        other_settings = json.loads(settings)
        print(f"\n## {other_settings.pop('model')}\n\n{other_settings}\n")
        print_table(runs)


if __name__ == '__main__':
    main()
