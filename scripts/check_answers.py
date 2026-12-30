"""Checks whether a model could have generated saved answers.

Every answer is processed once by the plain `transformers` model, without the
cache and the sampling code of this library. Two things are checked:

- Impossible tokens, which `top_k` and `top_p` should have excluded.
- How likely the chosen tokens are, compared with what correct sampling gives on
  average. The difference is a z-score, which should be near 0.

A file passes despite a few impossible tokens or a tiny difference per token,
because rounding and text that can be split into other tokens cause those too.

The exit status is 1 if a file fails.

Examples:
    python scripts/check_answers.py qwen3.5-2b logs/qwen3.5-2b_*/*.jsonl
    python scripts/check_answers.py qwen3.5-2b baseline.jsonl --limit 200
"""

import argparse
import dataclasses
import json
import math
import pathlib
import random
import sys
from typing import Any, Dict, Iterator, List, Optional, Tuple

import check_gpu
import torch
from torch import Tensor
from transformers import AutoModelForCausalLM, AutoTokenizer

# At 16-bit, logits between 16 and 32 are multiples of 0.125, and larger ones of
# 0.25. Batches and the cache also change the rounding inside the model. Tokens
# whose logits are closer than this can therefore trade places.
LOGIT_MARGIN = 1.0
# The same rounding changes the probability of the tokens before the chosen one.
# If the logits on both sides of a `top_p` of 0.95 move apart by `LOGIT_MARGIN`,
# the probability becomes 0.98.
MASS_MARGIN = 0.03
# A file fails the sampling check only if it is above both limits. The z-score
# shows that a difference is not random, but it grows with the number of tokens,
# so harmless rounding can move it far away from 0 as well. The largest
# difference per token in correct answers was 0.012, and a temperature of 1.25
# instead of 1.0 gave 0.3.
MAX_Z_SCORE = 4.0
MAX_DIFFERENCE = 0.02
# One impossible token is allowed for every started group of this many tokens.
# The same text can consist of other tokens of the same number, such as `/` and
# `ma` or `/m` and `a`, so a token that was never generated may be checked. This
# most likely happened once in the first 514,000 tokens.
TOKENS_PER_IMPOSSIBLE = 100_000
# The logits of all positions do not fit into memory. For a vocabulary of
# 248,000 tokens, this many positions need 0.24 GiB at 32-bit.
CHUNK_SIZE = 256


@dataclasses.dataclass
class Answer:
    """A saved answer.

    Attributes:
        line: Its line number in the file, starting at 1.
        prompt: The text before the answer.
        text: The answer with its special tokens.
        n_tokens: The number of tokens that were generated.
        settings: The generation settings.
        max_banned: How many tokens can have been banned at one position.
    """
    line: int
    prompt: str
    text: str
    n_tokens: int
    settings: Dict[str, Any]
    max_banned: int


@dataclasses.dataclass
class TokenStatistics:
    """One value for each token of an answer.

    Attributes:
        n_before: How many tokens are clearly more likely than the chosen one.
        mass_before: Their probability after bans and top-k filtering.
        is_impossible: Whether the token should have been excluded.
        deviation: The log probability minus its expected value.
        variance: The variance of the log probability.
    """
    n_before: Tensor
    mass_before: Tensor
    is_impossible: Tensor
    deviation: Tensor
    variance: Tensor


def read_answers(path: pathlib.Path,
                 limit: int) -> Tuple[bool, List[Answer], int]:
    """Reads random answers from a file of `ResponseLog`.

    The first answers of a file are not representative, since short ones finish
    first.

    Returns:
        Whether the run used an operator, the chosen answers, and the number of
        answers in the file.

    Raises:
        ValueError: If the file has no answers, or if tokens were not sampled.
    """
    with open(path, encoding='utf-8') as f:
        # The last line is incomplete while a run is still writing it.
        run_settings, *entries = [
            json.loads(line) for line in f if line.endswith('\n')
        ] or [{}]
    if not entries:
        raise ValueError(f"'{path}' contains no answers")
    # `check_gpu.py` saves the text 'None'.
    has_operator = run_settings.get('operator') not in (None, 'None')

    indices = range(len(entries))
    if len(entries) > limit:
        indices = sorted(random.Random(0).sample(indices, limit))
    answers = []
    for index in indices:
        entry = entries[index]
        settings = entry['request']['settings']
        if settings['temperature'] <= 0:
            raise ValueError(f"'{path}' has a temperature of 0, which chooses "
                             'the most likely token instead of sampling')
        # Every backtrack bans one token. Older files do not count them.
        max_banned = settings['max_backtracks_per_position']
        n_backtracks = entry.get('n_backtracks',
                                 max_banned if has_operator else 0)
        answers.append(
            Answer(line=index + 2,
                   prompt=entry['request']['prompt'],
                   text=entry['full_text'],
                   n_tokens=entry['n_tokens'],
                   settings=settings,
                   max_banned=min(n_backtracks, max_banned)))
    return has_operator, answers, len(entries)


def tokenize(tokenizer: Any, answer: Answer) -> Optional[Tuple[Tensor, Tensor]]:
    """Returns the token IDs of the prompt and of the answer.

    Different tokens can form the same text. If the number of tokens shows that
    the original ones are lost, None is returned.
    """
    # An incomplete character was replaced, so its tokens are unknown.
    if '\ufffd' in answer.text:
        return None
    text_ids = tokenizer(answer.text,
                         add_special_tokens=False,
                         return_tensors='pt').input_ids[0]
    if len(text_ids) != answer.n_tokens:
        return None

    # Chat templates already add the BOS token.
    bos_token = tokenizer.bos_token
    has_bos = bos_token is not None and answer.prompt.startswith(bos_token)
    prompt_ids = tokenizer(answer.prompt,
                           add_special_tokens=not has_bos,
                           return_tensors='pt').input_ids[0]
    return prompt_ids, text_ids


def compute_logits(model: Any, prompt_ids: Tensor,
                   text_ids: Tensor) -> Iterator[Tensor]:
    """Yields the logits from which each token of the answer was chosen.

    Args:
        model: The model.
        prompt_ids: The token IDs of the prompt, of shape (n_prompt,).
        text_ids: The token IDs of the answer, of shape (n_tokens,).

    Yields:
        The logits of up to `CHUNK_SIZE` tokens, of shape (n, vocab_size).
    """
    input_ids = torch.cat([prompt_ids, text_ids])[None, :-1]
    hidden_states = model.base_model(input_ids=input_ids.to(model.device),
                                     use_cache=False).last_hidden_state
    # The first token is predicted by the last one of the prompt.
    for chunk in hidden_states[0, len(prompt_ids) - 1:].split(CHUNK_SIZE):
        yield model.get_output_embeddings()(chunk).float()


def apply_presence_penalty(logits: Tensor, text_ids: Tensor, start: int,
                           penalty: float) -> None:
    """Lowers the logits of the tokens that the answer already contained.

    Args:
        logits: The logits from which the tokens after the first `start` ones
            were chosen, of shape (n, vocab_size). They are changed in place.
        text_ids: The token IDs of the answer.
        start: The number of tokens before the first row of `logits`.
        penalty: The value to subtract, once for each distinct token.
    """
    for i, row in enumerate(logits):
        row[text_ids[:start + i]] -= penalty


def check_tokens(logits: Tensor, token_ids: Tensor, settings: Dict[str, Any],
                 max_banned: int) -> TokenStatistics:
    """Compares chosen tokens with the logits they were chosen from.

    Args:
        logits: The logits, of shape (n, vocab_size).
        token_ids: The chosen tokens, of shape (n,).
        settings: The generation settings.
        max_banned: How many tokens can have been banned at each position.
    """
    temperature, top_p = settings['temperature'], settings['top_p']
    top_k = min(settings['top_k'], logits.shape[-1])
    chosen = logits.gather(-1, token_ids[:, None])
    top = logits.topk(min(top_k + max_banned, logits.shape[-1])).values

    # It is unknown which tokens were banned. The most later tokens become
    # possible if it was the most likely ones, so those are left out.
    n_before = (logits > chosen + LOGIT_MARGIN).sum(-1)
    unbanned = top[:, max_banned:]
    mass_before = ((unbanned / temperature).softmax(-1) *
                   (unbanned > chosen + LOGIT_MARGIN)).sum(-1)
    is_impossible = ((n_before >= top_k + max_banned) |
                     (mass_before >= top_p + MASS_MARGIN))

    # `top_p` divides the probabilities of the kept tokens by the same number.
    # This does not change the deviation, so it is left out of the logarithms.
    # Tokens that are not kept then have a finite log probability as well, and
    # those just outside the limit because of rounding hardly matter.
    scaled = top[:, :top_k] / temperature
    log_probs = scaled.log_softmax(-1)
    probs = log_probs.exp()
    probs = probs * (probs.cumsum(-1) - probs < top_p)
    probs = probs / probs.sum(-1, keepdim=True)
    expected = (probs * log_probs).sum(-1, keepdim=True)
    chosen_log_probs = chosen / temperature - scaled.logsumexp(-1, keepdim=True)
    return TokenStatistics(n_before=n_before,
                           mass_before=mass_before,
                           is_impossible=is_impossible,
                           deviation=(chosen_log_probs - expected)[:, 0],
                           variance=(probs * (log_probs - expected)**2).sum(-1))


@torch.inference_mode()
def check_answer(model: Any, answer: Answer, prompt_ids: Tensor,
                 text_ids: Tensor) -> TokenStatistics:
    """Checks every token of an answer."""
    text_ids = text_ids.to(model.device)
    prompt_ids = prompt_ids.to(model.device)
    # Older files do not contain this setting.
    penalty = answer.settings.get('presence_penalty', 0.0)
    chunks = []
    start = 0
    for logits, chosen in zip(compute_logits(model, prompt_ids, text_ids),
                              text_ids.split(CHUNK_SIZE)):
        if penalty != 0:
            apply_presence_penalty(logits, text_ids, start, penalty)
        chunks.append(
            check_tokens(logits, chosen, answer.settings, answer.max_banned))
        start += len(chosen)
    return TokenStatistics(
        *(torch.cat([getattr(chunk, field.name)
                     for chunk in chunks]).cpu()
          for field in dataclasses.fields(TokenStatistics)))


def find_problems(n_tokens: int, n_impossible: int, z_score: float,
                  difference: float) -> List[str]:
    """Returns the reasons why a file fails, or an empty list if it passes.

    Args:
        n_tokens: The number of checked tokens.
        n_impossible: How many of them are impossible.
        z_score: The z-score of the log probabilities.
        difference: Their mean difference from the expected value per token.
    """
    problems = []
    n_allowed = math.ceil(n_tokens / TOKENS_PER_IMPOSSIBLE)
    if n_impossible > n_allowed:
        problems.append(f'more than {n_allowed} impossible')
    if abs(z_score) > MAX_Z_SCORE and abs(difference) > MAX_DIFFERENCE:
        problems.append(f'z-score beyond {MAX_Z_SCORE} and more than '
                        f'{MAX_DIFFERENCE} per token')
    return problems


def check_file(model: Any, tokenizer: Any, path: pathlib.Path,
               limit: int) -> bool:
    """Prints a summary of a file and returns whether it passes."""
    has_operator, answers, n_total = read_answers(path, limit)
    n_checked = n_tokens = n_impossible = 0
    deviation = variance = 0.0
    # The number and probability of more likely tokens, and a description.
    worst: Tuple[int, float, str] = (-1, 0.0, '')
    for answer in answers:
        token_ids = tokenize(tokenizer, answer)
        if token_ids is None:
            continue
        statistics = check_answer(model, answer, *token_ids)
        n_checked += 1
        n_tokens += answer.n_tokens
        deviation += statistics.deviation.double().sum().item()
        variance += statistics.variance.double().sum().item()
        for i in statistics.is_impossible.nonzero()[:, 0].tolist():
            n_impossible += 1
            token = tokenizer.decode(token_ids[1][i])
            worst = max(
                worst,
                (int(statistics.n_before[i]), float(statistics.mass_before[i]),
                 f'line {answer.line}, token {i + 1} of '
                 f'{answer.n_tokens} {token!r}'))

    print(f'{path}\n'
          f'  answers: {n_checked} checked, {len(answers) - n_checked} skipped '
          f'because their tokens are unknown, {n_total} in the file\n'
          f'  tokens: {n_tokens} checked, {n_impossible} impossible')
    if n_impossible:
        n_before, mass_before, description = worst
        print(f'  worst: {description}, after {n_before} more likely tokens '
              f'with a probability of {mass_before:.4f}')
    if not n_checked:
        print('  FAILED: nothing was checked', flush=True)
        return False

    # Without any choice between tokens, there is nothing to compare.
    z_score = deviation / math.sqrt(variance) if variance else 0.0
    difference = deviation / n_tokens
    note = ''
    if has_operator:
        note = ', not judged because operators change which tokens remain'
    elif abs(z_score) > MAX_Z_SCORE and abs(difference) <= MAX_DIFFERENCE:
        note = f', allowed because it is at most {MAX_DIFFERENCE} per token'
    print(f'  sampling: z-score {z_score:.2f}, log probability '
          f'{difference:+.4f} per token compared with the expected '
          f'value{note}')
    problems = find_problems(n_tokens, n_impossible,
                             0.0 if has_operator else z_score, difference)
    if problems:
        print(f"  FAILED: {', '.join(problems)}", flush=True)
    elif n_impossible:
        print(f'  passed, because {n_impossible} impossible can be chance',
              flush=True)
    else:
        print('  passed', flush=True)
    return not problems


def main() -> None:
    """Checks saved answers with the options from the command line."""
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('model', choices=check_gpu.MODELS)
    parser.add_argument('files', nargs='+', type=pathlib.Path, metavar='file')
    parser.add_argument('--limit',
                        type=int,
                        default=50,
                        help='how many random answers to check in each file '
                        '(default: %(default)s)')
    args = parser.parse_args()
    if args.limit < 1:
        parser.error('`--limit` must be a positive integer')
    model_settings = check_gpu.MODELS[args.model]
    if model_settings['model_kwargs'].get('trust_remote_code'):
        parser.error(f'{args.model} is not supported, because its custom code '
                     'may compute logits in another way')
    try:
        for path in args.files:
            read_answers(path, args.limit)
    except (OSError, ValueError) as e:
        parser.error(str(e))

    check_gpu.set_environment()
    model = AutoModelForCausalLM.from_pretrained(
        model_settings['path'],
        device_map=check_gpu.DEVICE,
        **model_settings['model_kwargs'])
    tokenizer = AutoTokenizer.from_pretrained(model_settings['path'])
    results = [
        check_file(model, tokenizer, path, args.limit) for path in args.files
    ]
    if not all(results):
        sys.exit(1)


if __name__ == '__main__':
    main()
