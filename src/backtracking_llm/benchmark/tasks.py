"""Benchmarks that lm-eval does not define, or not in a form that works.

lm-eval scores the AIME tasks. The responses of the others are scored by their
official tools.
"""

import json
import logging
from pathlib import Path
from typing import Any, Dict

import datasets
import huggingface_hub
from lm_eval.tasks.aime import utils as aime_utils

logger = logging.getLogger(__name__)

LIVECODEBENCH_FILES = ('test.jsonl', 'test2.jsonl', 'test3.jsonl',
                       'test4.jsonl', 'test5.jsonl', 'test6.jsonl')


def _load_livecodebench(**_: Any) -> Dict[str, datasets.Dataset]:
    """Loads the problems of release 6, starting with the newest.

    The official loading script does not work with current versions of
    `datasets`. The test cases are left out, because they take up gigabytes and
    only the scorer needs them.
    """
    problems = []
    for name in LIVECODEBENCH_FILES:
        path = huggingface_hub.hf_hub_download(
            'livecodebench/code_generation_lite', name, repo_type='dataset')
        with open(path, 'r', encoding='utf-8') as f:
            for line in f:
                problem = json.loads(line)
                problems.append({
                    key: problem[key]
                    for key in ('question_id', 'contest_date',
                                'question_content', 'starter_code')
                })
    problems.sort(key=lambda p: (p['contest_date'], p['question_id']),
                  reverse=True)
    return {'test': datasets.Dataset.from_list(problems)}


def _format_livecodebench_problem(problem: Dict[str, Any]) -> str:
    """Builds the prompt that LiveCodeBench uses for chat models."""
    if problem['starter_code']:
        instruction = ('You will use the following starter code to write the '
                       'solution to the problem and enclose your code within '
                       'delimiters.')
        code = problem['starter_code']
    else:
        instruction = (
            'Read the inputs from stdin solve the problem and write the answer '
            'to stdout (do not directly test on the sample inputs). Enclose '
            'your code within delimiters as follows. Ensure that when the '
            'python program runs, it reads the inputs, runs the algorithm and '
            'writes output to STDOUT.')
        code = '# YOUR CODE HERE'
    return (f"### Question:\n{problem['question_content']}\n\n"
            f'### Format: {instruction}\n```python\n{code}\n```\n\n'
            '### Answer: (use the provided format with backticks)\n\n')


def _extract_code(response: str) -> str:
    """Returns the last code block, like LiveCodeBench does for its models."""
    lines = response.split('\n')
    fences = [i for i, line in enumerate(lines) if '```' in line]
    if len(fences) < 2:
        return ''
    return '\n'.join(lines[fences[-2] + 1:fences[-1]])


EXPORTED_TASKS: Dict[str, Dict[str, Any]] = {
    'ifbench': {
        'task': 'ifbench',
        'dataset_path': 'allenai/IFBench_test',
        'test_split': 'train',
        'output_type': 'generate_until',
        'num_fewshot': 0,
        'doc_to_text': '{{prompt}}',
        'doc_to_target': '',
        'generation_kwargs': {
            'until': []
        },
        'metric_list': [{
            'metric': 'bypass'
        }],
    },
    'livecodebench_v6': {
        'task': 'livecodebench_v6',
        'custom_dataset': _load_livecodebench,
        'test_split': 'test',
        'output_type': 'generate_until',
        'num_fewshot': 0,
        'description': 'You are an expert Python programmer. You will be given '
                       'a question (problem specification) and will generate a '
                       'correct Python program that matches the specification '
                       'and passes all tests.',
        'doc_to_text': _format_livecodebench_problem,
        'doc_to_target': '',
        'generation_kwargs': {
            'until': []
        },
        'metric_list': [{
            'metric': 'bypass'
        }],
    },
}


def _build_aime_task(name: str, dataset_path: str, split: str, problem: str,
                     answer: str) -> Dict[str, Any]:
    """Builds an AIME task that asks for the format that its scorer expects.

    The definition is complete, because lm-eval does not add the missing
    settings of its own task with the same name.
    """
    return {
        'task': name,
        'dataset_path': dataset_path,
        'test_split': split,
        'output_type': 'generate_until',
        'num_fewshot': 0,
        'doc_to_text':
            f'{problem}\n\nPlease reason step by step, and put your final '
            'answer within \\boxed{}.',
        'doc_to_target': answer,
        'process_results': aime_utils.process_results,
        'generation_kwargs': {
            'until': []
        },
        'metric_list': [{
            'metric': 'exact_match'
        }],
    }


# Replace the tasks of lm-eval when a chat template is used. Their scorer looks
# for `\boxed{}`, but their prompts do not ask for it.
CHAT_TASKS: Dict[str, Dict[str, Any]] = {
    'aime24':
        _build_aime_task('aime24', 'Maxwell-Jia/AIME_2024', 'train',
                         '{{Problem}}', '{{Answer}}'),
    'aime25':
        _build_aime_task('aime25', 'math-ai/aime25', 'test', '{{problem}}',
                         '{{answer}}'),
}


def export_responses(results: Dict[str, Any], output_dir: Path,
                     run_name: str) -> None:
    """Writes the files that the official scorers read.

    Args:
        results: The results of `Evaluator.run`. Tasks that lm-eval scores are
            ignored.
        output_dir: The directory to write to.
        run_name: The start of the file names.
    """
    samples = results.get('samples', {})
    output_dir.mkdir(parents=True, exist_ok=True)

    if 'ifbench' in samples:
        path = output_dir / f'{run_name}_ifbench.jsonl'
        with open(path, 'w', encoding='utf-8') as f:
            for sample in samples['ifbench']:
                f.write(
                    json.dumps({
                        'prompt': sample['doc']['prompt'],
                        'response': sample['filtered_resps'][0]
                    }) + '\n')
        logger.info('IFBench responses saved to %s', path)

    if 'livecodebench_v6' in samples:
        path = output_dir / f'{run_name}_livecodebench_v6.json'
        with open(path, 'w', encoding='utf-8') as f:
            json.dump([{
                'question_id': sample['doc']['question_id'],
                'code_list': [_extract_code(sample['filtered_resps'][0])]
            } for sample in samples['livecodebench_v6']], f)
        logger.info('LiveCodeBench responses saved to %s', path)
