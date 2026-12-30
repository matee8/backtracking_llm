"""Measures how fast a model runs on this GPU, how much memory it needs, and how
long its answers are, to plan the benchmarks.

The answers and their scores are saved in `logs`.

Examples:
    python scripts/check_gpu.py qwen3.5-2b
    python scripts/check_gpu.py qwen3.5-2b --benchmarks ifbench --no-thinking
"""

import argparse
import copy
import datetime
import gc
import json
import os
import pathlib
import time
from typing import Any, Dict, List, Optional

import torch

from backtracking_llm.benchmark.config import EvaluationConfig, GenerationConfig
from backtracking_llm.benchmark.evaluator import Evaluator
from backtracking_llm.benchmark.responses import ResponseLog
from backtracking_llm.decision import CycleRepetition, Operator
from backtracking_llm.generation import Generator

FOUR_BIT = {
    'quant_method': 'bitsandbytes',
    'load_in_4bit': True,
    'bnb_4bit_compute_dtype': 'bfloat16',
}
# Answers of thousands of tokens need much more memory than the speed test, so
# `answer_batch_size` is how many of them are generated at the same time.
MODELS: Dict[str, Dict[str, Any]] = {
    'qwen3.5-0.8b': {
        'path': 'Qwen/Qwen3.5-0.8B',
        'model_kwargs': {
            'dtype': 'bfloat16'
        },
        'temperature': 1.0,
        'presence_penalty': 1.5,
        'answer_batch_size': 16,
    },
    'qwen3.5-2b': {
        'path': 'Qwen/Qwen3.5-2B',
        'model_kwargs': {
            'dtype': 'bfloat16'
        },
        'temperature': 1.0,
        'presence_penalty': 1.5,
        'answer_batch_size': 8,
    },
    'qwen3.5-4b': {
        'path': 'Qwen/Qwen3.5-4B',
        'model_kwargs': {
            'dtype': 'bfloat16',
            'quantization_config': FOUR_BIT
        },
        'temperature': 1.0,
        'presence_penalty': 1.5,
        'answer_batch_size': 4,
    },
    'nanbeige4.3-3b': {
        'path': 'Nanbeige/Nanbeige4.3-3B',
        'model_kwargs': {
            'dtype': 'bfloat16',
            'quantization_config': FOUR_BIT,
            'trust_remote_code': True
        },
        'temperature': 0.6,
        'presence_penalty': 0.0,
        'answer_batch_size': 2,
    },
}
# The number of questions per task. MMLU-Pro consists of 14 tasks.
BENCHMARKS = {'mmlu_pro': 1, 'aime25': 8, 'ifbench': 8, 'livecodebench_v6': 8}
BATCH_SIZES = (1, 2, 4, 8, 16, 32)
MAX_ANSWER_TOKENS = 8192
TOP_K = 20
TOP_P = 0.95
THINK_END_TOKEN = '</think>'
DEVICE = 'cuda'
OUTPUT_DIR = pathlib.Path('logs')


class CountTokens:
    """Counts the tokens of every prompt, and passes them to an operator.

    Copies share the lists, which have one entry for each prompt.

    Attributes:
        operator: The operator that decides when to backtrack, if any.
        n_generated: The number of generated tokens, including removed ones.
        n_removed: The number of removed tokens.
        start_times: When the prompt was started.
    """

    def __init__(self, operator: Optional[Operator] = None) -> None:
        self.operator = operator
        self.n_generated: List[int] = []
        self.n_removed: List[int] = []
        self.start_times: List[float] = []
        self._index = 0

    def __deepcopy__(self, memo: Dict[int, Any]) -> 'CountTokens':
        other = copy.copy(self)
        other.operator = copy.deepcopy(self.operator, memo)
        return other

    def reset(self) -> None:
        self._index = len(self.n_generated)
        self.n_generated.append(0)
        self.n_removed.append(0)
        self.start_times.append(time.perf_counter())
        if self.operator is not None:
            self.operator.reset()

    def __call__(self, logits: torch.Tensor, probabilities: torch.Tensor,
                 position: int, token: str) -> int:
        self.n_generated[self._index] += 1
        if self.operator is None:
            return 0
        return self.operator(logits, probabilities, position, token)

    def backtrack(self, n_tokens: int) -> None:
        self.n_removed[self._index] += n_tokens
        if self.operator is not None:
            self.operator.backtrack(n_tokens)


class RemoveOnce:
    """Removes 30 tokens once, after 60 tokens."""

    def __init__(self) -> None:
        self._n_tokens = 0

    def reset(self) -> None:
        self._n_tokens = 0

    def __call__(self, logits: torch.Tensor, probabilities: torch.Tensor,
                 position: int, token: str) -> int:
        self._n_tokens += 1
        return 30 if self._n_tokens == 60 else 0

    def backtrack(self, n_tokens: int) -> None:
        pass


def set_environment() -> None:
    """Sets what the models need, for this process and the ones it starts."""
    # The optimized kernels that transformers downloads by default need a newer
    # version of triton than torch 2.8 installs.
    os.environ['USE_HUB_KERNELS'] = 'NO'
    # The cache grows with every token, which splits the free memory into pieces
    # that are too small to use. This lets PyTorch join them.
    os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')


def describe_memory() -> str:
    """Returns the peak memory that was in use, and that PyTorch reserved.

    A large difference means that free memory is split into unusable pieces.
    """
    used = torch.cuda.max_memory_allocated() / 2**30
    reserved = torch.cuda.max_memory_reserved() / 2**30
    return f'{used:.1f} GiB ({reserved:.1f} GiB reserved)'


def get_prompts(n_prompts: int) -> List[str]:
    """Returns different prompts of similar length."""
    return [f'Write a story about {n + 2} dragons.\n' for n in range(n_prompts)]


def measure_speed(generator: Generator, batch_size: int) -> None:
    """Prints the speed and peak memory of short answers."""
    operator = CountTokens()
    torch.cuda.reset_peak_memory_stats()
    generator.generate_batch(get_prompts(batch_size),
                             batch_size,
                             operator,
                             range(batch_size),
                             max_new_tokens=256)
    seconds = time.perf_counter() - operator.start_times[0]
    print(
        f'batch size {batch_size}: {sum(operator.n_generated) / seconds:.0f} '
        f'tokens/s, {describe_memory()}',
        flush=True)


def compare_batch_with_single(generator: Generator) -> None:
    """Prints how often a batch gives other greedy texts than single prompts.

    Rounding only changes the choice between tokens with nearly equal logits. A
    larger gap points to a bug.
    """
    prompts = get_prompts(4)
    settings: Dict[str, Any] = {
        'operator': RemoveOnce(),
        'temperature': 0.0,
        'max_new_tokens': 128
    }
    batch = generator.generate_batch(prompts, len(prompts), **settings)
    gaps = []
    for prompt, batch_text in zip(prompts, batch):
        text = generator.generate(prompt, **settings)
        if text != batch_text:
            gaps.append(
                get_logit_gap(generator, prompt + text, prompt + batch_text))
    print(
        f'same text in batch and single: {len(prompts) - len(gaps)} of '
        f'{len(prompts)}, logit gaps where they split: {gaps}',
        flush=True)


def get_logit_gap(generator: Generator, text: str,
                  other_text: str) -> Optional[float]:
    """Returns how far apart the logits of the first different tokens are, or
    None if one text is the start of the other.
    """
    ids, other_ids = (
        generator.tokenizer(t).input_ids for t in (text, other_text))
    for i, (token_id, other_id) in enumerate(zip(ids, other_ids)):
        if token_id != other_id:
            with torch.inference_mode():
                logits = generator.model(torch.tensor([ids[:i]], device=DEVICE),
                                         use_cache=False).logits[0, -1]
            return abs(logits[token_id] - logits[other_id]).item()
    return None


def count_correct(results: Dict[str, Any]) -> str:
    """Describes how many answers are correct.

    The official tools score the tasks that have the metric `bypass`.
    """
    # MMLU-Pro has samples for each of its tasks. None of the benchmarks has
    # several filters, for which lm-eval would repeat every question.
    samples = [s for task in results['samples'].values() for s in task]
    if samples[0]['metrics'] == ['bypass']:
        return 'not scored'
    n_correct = sum(sample[sample['metrics'][0]] == 1 for sample in samples)
    return f'{n_correct} of {len(samples)} correct'


def measure_answers(generator: Generator, model: Dict[str, Any], task: Any,
                    n_questions: int, thinking: bool,
                    operator: Optional[Operator], output_dir: pathlib.Path,
                    batch_size: int) -> None:
    """Saves real answers and their scores, and prints a summary."""
    counter = CountTokens(operator)
    path = output_dir / f'{task}_batch{batch_size}.jsonl'
    response_log = ResponseLog(path, {
        'thinking': thinking,
        'operator': repr(operator)
    })
    torch.cuda.reset_peak_memory_stats()
    results = Evaluator(
        EvaluationConfig(tasks=[task],
                         limit=n_questions,
                         apply_chat_template=True,
                         enable_thinking=thinking,
                         think_end_token=THINK_END_TOKEN if thinking else None,
                         batch_size=batch_size)).run(
                             generator,
                             GenerationConfig(
                                 max_new_tokens=MAX_ANSWER_TOKENS,
                                 temperature=model['temperature'],
                                 top_k=TOP_K,
                                 top_p=TOP_P,
                                 presence_penalty=model['presence_penalty']),
                             counter, response_log)
    # Loading the questions can take minutes, so it is not counted.
    seconds = time.perf_counter() - counter.start_times[0]
    results_path = path.with_name(f'{path.stem}_results.json')
    with open(results_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=4, default=str)
    lengths = [
        generated - removed
        for generated, removed in zip(counter.n_generated, counter.n_removed)
    ]
    n_unfinished = sum(n >= MAX_ANSWER_TOKENS for n in lengths)
    # There can be fewer questions than places in the batch.
    print(
        f'{task}, batch size {min(batch_size, len(lengths))}: '
        f'{len(lengths)} answers, '
        f'{sum(lengths) / len(lengths):.0f} tokens on average, '
        f'{n_unfinished} unfinished, {sum(counter.n_removed)} tokens removed, '
        f'{sum(counter.n_generated) / seconds:.0f} tokens/s, '
        f'{describe_memory()}, {count_correct(results)}',
        flush=True)


def fits(measure, *args) -> bool:
    """Runs a measurement and returns whether the memory was sufficient."""
    try:
        measure(*args)
        return True
    except torch.OutOfMemoryError:
        print(f'out of memory at batch size {args[-1]}', flush=True)
    gc.collect()
    torch.cuda.empty_cache()
    return False


def main() -> None:
    """Checks a model with the options from the command line."""
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('model', choices=MODELS)
    parser.add_argument('--benchmarks',
                        nargs='+',
                        choices=BENCHMARKS,
                        help='only answer questions from these benchmarks, and '
                        'skip the speed test')
    parser.add_argument('--no-thinking',
                        action='store_true',
                        help='answer without thinking first')
    parser.add_argument('--cycle-repetition',
                        action='store_true',
                        help='answer with the CycleRepetition operator')
    args = parser.parse_args()
    model = MODELS[args.model]

    set_environment()
    generator = Generator.from_pretrained(model['path'],
                                          device_map=DEVICE,
                                          **model['model_kwargs'])

    if not args.benchmarks:
        compare_batch_with_single(generator)
        for batch_size in BATCH_SIZES:
            if not fits(measure_speed, generator, batch_size):
                break

    started = datetime.datetime.now().strftime('%Y-%m-%d_%H-%M-%S')
    output_dir = OUTPUT_DIR / f'{args.model}_{started}'
    operator = CycleRepetition() if args.cycle_repetition else None
    batch_size = model['answer_batch_size']
    for task in args.benchmarks or BENCHMARKS:
        while batch_size and not fits(measure_answers, generator, model, task,
                                      BENCHMARKS[task], not args.no_thinking,
                                      operator, output_dir, batch_size):
            batch_size //= 2


if __name__ == '__main__':
    main()
