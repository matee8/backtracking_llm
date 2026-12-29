"""Scores responses with the official IFBench and LiveCodeBench code.

Runs inside the container, because LiveCodeBench executes code that a model
wrote. Reads the files that `scripts/score_benchmarks.py` prepared, and writes
the results next to them.
"""

import base64
import json
import os
import pathlib
import pickle
import subprocess
import sys
import zlib

import evaluation_lib
from lcb_runner.evaluation import compute_code_generation_metrics
from lcb_runner.evaluation import pass_k_utils

IFBENCH_DIR = pathlib.Path(evaluation_lib.__file__).parent


def score_ifbench(path):
    """Writes whether each response follows all instructions of its prompt."""
    subprocess.run([
        sys.executable, IFBENCH_DIR / 'run_eval.py',
        f"--input_data={IFBENCH_DIR / 'data' / 'IFBench_test.jsonl'}",
        f'--input_response_data={path}', f'--output_dir={path.parent}'
    ],
                   check=True)


def score_livecodebench(path, tests):
    """Writes whether the program for each problem passes all tests."""
    answers = json.loads(path.read_text(encoding='utf-8'))
    # More processes than cores would make correct programs time out.
    _, results, _ = compute_code_generation_metrics.codegen_metrics(
        [tests[answer['question_id']] for answer in answers],
        [answer['code_list'] for answer in answers],
        num_process_evaluate=min(8,
                                 os.cpu_count() or 1))
    grades = pass_k_utils.extract_instance_results(results)
    output = [{
        'question_id': answer['question_id'],
        'graded_list': grade
    } for answer, grade in zip(answers, grades)]
    path.with_name(
        f'{path.stem}_codegeneration_output_eval_all.json').write_text(
            json.dumps(output), encoding='utf-8')


def read_tests(problem):
    """Converts a problem to the input of the grading function, like
    `CodeGenerationProblem` in LiveCodeBench.
    """
    tests = json.loads(problem['public_test_cases'])
    private_tests = problem['private_test_cases']
    try:
        tests += json.loads(private_tests)
    except json.JSONDecodeError:
        tests += json.loads(
            pickle.loads(zlib.decompress(base64.b64decode(private_tests))))
    return {
        'input_output':
            json.dumps({
                'inputs': [test['input'] for test in tests],
                'outputs': [test['output'] for test in tests],
                'fn_name': json.loads(problem['metadata']).get('func_name')
            })
    }


def main():
    """Scores all responses in the directory from the command line."""
    directory = pathlib.Path(sys.argv[1])
    for path in sorted(directory.rglob('*_ifbench.jsonl')):
        print(f'Scoring {path}', flush=True)
        score_ifbench(path)

    tests = {}
    if (directory / 'problems.jsonl').exists():
        with open(directory / 'problems.jsonl', 'r', encoding='utf-8') as f:
            for line in f:
                problem = json.loads(line)
                tests[problem['question_id']] = read_tests(problem)
    for path in sorted(directory.rglob('*_livecodebench_v6.json')):
        print(f'Scoring {path}', flush=True)
        score_livecodebench(path, tests)


if __name__ == '__main__':
    main()
