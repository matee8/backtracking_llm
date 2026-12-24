"""Measures how fast a model runs on this GPU, how much memory it needs, and how
long its answers are, to plan the benchmarks.

Example: python scripts/check_gpu.py qwen3.5-2b
"""

import argparse
import gc
import os
import time
from typing import Any, Dict, List, Optional

import torch

from backtracking_llm.benchmark.config import EvaluationConfig, GenerationConfig
from backtracking_llm.benchmark.evaluator import Evaluator
from backtracking_llm.generation import Generator

FOUR_BIT = {
    'quant_method': 'bitsandbytes',
    'load_in_4bit': True,
    'bnb_4bit_compute_dtype': 'bfloat16',
}
MODELS: Dict[str, Dict[str, Any]] = {
    'qwen3.5-0.8b': {
        'path': 'Qwen/Qwen3.5-0.8B',
        'model_kwargs': {
            'dtype': 'bfloat16'
        },
        'temperature': 1.0,
    },
    'qwen3.5-2b': {
        'path': 'Qwen/Qwen3.5-2B',
        'model_kwargs': {
            'dtype': 'bfloat16'
        },
        'temperature': 1.0,
    },
    'qwen3.5-4b': {
        'path': 'Qwen/Qwen3.5-4B',
        'model_kwargs': {
            'dtype': 'bfloat16',
            'quantization_config': FOUR_BIT
        },
        'temperature': 1.0,
    },
    'nanbeige4.3-3b': {
        'path': 'Nanbeige/Nanbeige4.3-3B',
        'model_kwargs': {
            'dtype': 'bfloat16',
            'quantization_config': FOUR_BIT,
            'trust_remote_code': True
        },
        'temperature': 0.6,
    },
}
# The number of questions per task. MMLU-Pro consists of 14 tasks.
BENCHMARKS = {'mmlu_pro': 1, 'aime25': 8, 'ifbench': 8, 'livecodebench_v6': 8}
BATCH_SIZES = (1, 2, 4, 8, 16, 32)
MAX_ANSWER_TOKENS = 8192
THINK_END_TOKEN = '</think>'
DEVICE = 'cuda'


class CountTokens:
    """Counts the tokens chosen for every prompt.

    Copies of the operator share the lists.

    Attributes:
        lengths: The number of tokens for each prompt.
        start_times: When each prompt was started.
        n_removed: How many tokens to remove once, after 60 tokens.
    """

    def __init__(self,
                 n_removed: int = 0,
                 lengths: Optional[List[int]] = None,
                 start_times: Optional[List[float]] = None) -> None:
        self.n_removed = n_removed
        self.lengths = [] if lengths is None else lengths
        self.start_times = [] if start_times is None else start_times
        self._index = 0

    def __deepcopy__(self, _: Dict[int, Any]) -> 'CountTokens':
        return CountTokens(self.n_removed, self.lengths, self.start_times)

    def reset(self) -> None:
        self._index = len(self.lengths)
        self.lengths.append(0)
        self.start_times.append(time.perf_counter())

    def __call__(self, logits: torch.Tensor, probabilities: torch.Tensor,
                 position: int, token: str) -> int:
        self.lengths[self._index] += 1
        return self.n_removed if self.lengths[self._index] == 60 else 0

    def backtrack(self, n_tokens: int) -> None:
        pass


def get_prompts(n_prompts: int) -> List[str]:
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
    memory = torch.cuda.max_memory_allocated() / 2**30
    print(
        f'batch size {batch_size}: {sum(operator.lengths) / seconds:.0f} '
        f'tokens/s, {memory:.1f} GiB',
        flush=True)


def compare_batch_with_single(generator: Generator) -> None:
    """Prints how often a batch gives other greedy texts than single prompts.

    Rounding only changes the choice between tokens with nearly equal logits. A
    larger gap points to a bug.
    """
    prompts = get_prompts(4)
    settings: Dict[str, Any] = {
        'operator': CountTokens(n_removed=30),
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


def measure_answers(generator: Generator, temperature: float, task: Any,
                    n_questions: int, batch_size: int) -> None:
    """Prints the length of real answers, and their speed and peak memory."""
    operator = CountTokens()
    torch.cuda.reset_peak_memory_stats()
    Evaluator(
        EvaluationConfig(tasks=[task],
                         limit=n_questions,
                         apply_chat_template=True,
                         enable_thinking=True,
                         think_end_token=THINK_END_TOKEN,
                         batch_size=batch_size)).run(
                             generator,
                             GenerationConfig(max_new_tokens=MAX_ANSWER_TOKENS,
                                              temperature=temperature,
                                              top_k=20,
                                              top_p=0.95), operator)
    # Loading the questions can take minutes, so it is not counted.
    seconds = time.perf_counter() - operator.start_times[0]
    memory = torch.cuda.max_memory_allocated() / 2**30
    lengths = operator.lengths
    n_unfinished = sum(n >= MAX_ANSWER_TOKENS for n in lengths)
    print(
        f'{task}, batch size {batch_size}: {len(lengths)} answers, '
        f'{sum(lengths) / len(lengths):.0f} tokens on average, '
        f'{n_unfinished} unfinished, {sum(lengths) / seconds:.0f} tokens/s, '
        f'{memory:.1f} GiB',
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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', choices=MODELS)
    model = MODELS[parser.parse_args().model]

    # The optimized kernels that transformers downloads by default need a newer
    # version of triton than torch 2.8 installs.
    os.environ['USE_HUB_KERNELS'] = 'NO'
    generator = Generator.from_pretrained(model['path'],
                                          device_map=DEVICE,
                                          **model['model_kwargs'])

    compare_batch_with_single(generator)

    batch_sizes = []
    for batch_size in BATCH_SIZES:
        if not fits(measure_speed, generator, batch_size):
            break
        batch_sizes.append(batch_size)

    # Long answers need more memory, so the batch size may have to shrink.
    for task, n_questions in BENCHMARKS.items():
        while batch_sizes and not fits(measure_answers, generator,
                                       model['temperature'], task, n_questions,
                                       batch_sizes[-1]):
            batch_sizes.pop()


if __name__ == '__main__':
    main()
