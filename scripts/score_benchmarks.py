"""Prepares responses for the official IFBench and LiveCodeBench scorers, and
collects the results.

The scorers run in a container, because LiveCodeBench executes code that a model
wrote. The README shows the commands to run between the two steps.

Example: python scripts/score_benchmarks.py prepare benchmark_results
"""

import argparse
import json
import pathlib
import shutil
from typing import Dict, List

import huggingface_hub

from backtracking_llm.benchmark import tasks

JOBS_DIR = pathlib.Path('scoring')
# The endings of the responses, and those that the scorers use for the results.
RESULT_ENDINGS = {
    '_ifbench.jsonl':
        '_ifbench-eval_results_loose.jsonl',
    '_livecodebench_v6.json':
        '_livecodebench_v6_codegeneration_output_eval_all.json',
}


def find_unscored(directory: pathlib.Path) -> Dict[pathlib.Path, pathlib.Path]:
    """Finds responses without results.

    Returns:
        The path for the results of each file with responses. All paths are
        relative to the directory.
    """
    unscored = {}
    for ending, result_ending in RESULT_ENDINGS.items():
        for path in sorted(directory.rglob(f'*{ending}')):
            results_path = path.with_name(
                path.name.removesuffix(ending) + result_ending)
            if not results_path.exists():
                unscored[path.relative_to(
                    directory)] = results_path.relative_to(directory)
    return unscored


def prepare(directory: pathlib.Path) -> None:
    """Copies all unscored responses and their test cases to `JOBS_DIR`."""
    paths = list(find_unscored(directory))
    if not paths:
        print('Nothing to score.')
        return
    JOBS_DIR.mkdir()
    for path in paths:
        (JOBS_DIR / path).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(directory / path, JOBS_DIR / path)
        print(f'Prepared {path}')
    write_problems([
        directory / path
        for path in paths
        if path.name.endswith('_livecodebench_v6.json')
    ])


def write_problems(paths: List[pathlib.Path]) -> None:
    """Writes the LiveCodeBench problems that were answered.

    All problems with their test cases take up gigabytes.
    """
    question_ids = {
        answer['question_id']
        for path in paths
        for answer in json.loads(path.read_text(encoding='utf-8'))
    }
    if not question_ids:
        return
    with open(JOBS_DIR / 'problems.jsonl', 'w', encoding='utf-8') as output:
        for name in tasks.LIVECODEBENCH_FILES:
            data_path = huggingface_hub.hf_hub_download(
                'livecodebench/code_generation_lite', name, repo_type='dataset')
            with open(data_path, 'r', encoding='utf-8') as f:
                for line in f:
                    if json.loads(line)['question_id'] in question_ids:
                        output.write(line.rstrip('\n') + '\n')


def collect(directory: pathlib.Path) -> None:
    """Copies the results from `JOBS_DIR` next to the responses."""
    for path, results_path in find_unscored(directory).items():
        if (JOBS_DIR / results_path).exists():
            shutil.copy(JOBS_DIR / results_path, directory / results_path)
            print(f'Scored {path}')
        else:
            print(f'No results for {path}')


def main() -> None:
    """Runs the step from the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('step', choices=['prepare', 'collect'])
    parser.add_argument('directory', type=pathlib.Path)
    args = parser.parse_args()
    if args.step == 'collect':
        collect(args.directory)
    elif JOBS_DIR.exists():
        parser.error(f"'{JOBS_DIR}' already exists. Collect its results, then "
                     'delete it')
    else:
        prepare(args.directory)


if __name__ == '__main__':
    main()
