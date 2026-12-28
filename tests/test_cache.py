# pylint: disable=missing-module-docstring
# pylint: disable=missing-function-docstring
# pylint: disable=redefined-outer-name
# pylint: disable=protected-access
# pylint: disable=unexpected-keyword-arg

import random
from unittest.mock import MagicMock

import pytest
import torch
from transformers import (AutoModelForCausalLM, Gemma4TextConfig, Lfm2Config,
                          LlamaConfig, MistralConfig, Qwen3_5TextConfig)

from backtracking_llm import cache as cache_lib
from backtracking_llm.decision import NGramOverlap, ProbabilityThreshold
from backtracking_llm.generation import GenerationSession, Generator

PROMPT_IDS = (1, 2, 3, 4, 5, 6)

COMMON = {
    'vocab_size': 32,
    'hidden_size': 16,
    'intermediate_size': 32,
    'num_attention_heads': 2,
    'num_key_value_heads': 1,
    'head_dim': 8,
    'max_position_embeddings': 128,
    'num_hidden_layers': 2,
    'eos_token_id': None,
    'bos_token_id': None,
    'pad_token_id': 0,
    'initializer_range': 0.5,
}

CONFIGS = {
    'full':
        lambda: LlamaConfig(**COMMON),
    'sliding':
        lambda: MistralConfig(**COMMON, sliding_window=4),
    'sliding_and_full_with_shared_layers':
        lambda: Gemma4TextConfig(**{
            **COMMON, 'num_hidden_layers': 4
        },
                                 sliding_window=4,
                                 layer_types=[
                                     'sliding_attention', 'full_attention',
                                     'sliding_attention', 'full_attention'
                                 ],
                                 num_kv_shared_layers=2,
                                 global_head_dim=8,
                                 vocab_size_per_layer_input=32,
                                 hidden_size_per_layer_input=8),
    'recurrent':
        lambda: Qwen3_5TextConfig(**COMMON,
                                  layer_types=
                                  ['linear_attention', 'full_attention'],
                                  linear_num_key_heads=2,
                                  linear_num_value_heads=2,
                                  linear_key_head_dim=8,
                                  linear_value_head_dim=8),
    'convolutional':
        lambda: Lfm2Config(**COMMON, layer_types=['conv', 'full_attention']),
}


@pytest.fixture(scope='module', params=CONFIGS)
def model(request):
    torch.manual_seed(0)
    return AutoModelForCausalLM.from_config(CONFIGS[request.param]()).eval()


@pytest.fixture
def make_session():

    def factory(model, prompt_ids=PROMPT_IDS):
        tokenizer = MagicMock()
        tokenizer.eos_token_id = None
        tokenizer.bos_token = None
        tokenizer.return_value.to.return_value.input_ids = torch.tensor(
            [prompt_ids])
        return GenerationSession(model, tokenizer, prompt='hi', top_k=32)

    return factory


def play(session, rounds):
    """Alternates generating and removing the given numbers of tokens."""
    for n_steps, n_backtrack in rounds:
        for _ in range(n_steps):
            session.step()
        session.backtrack(n_backtrack)


def assert_next_step_matches_uncached_model(session):
    context = session.token_ids
    with torch.no_grad():
        logits = session.model(input_ids=context, use_cache=False).logits[0, -1]
    banned = session._banned_token_ids.get(context.shape[1], ())
    allowed = [i for i in range(32) if i not in banned]
    expected = logits[allowed].softmax(dim=-1).sort(descending=True).values

    torch.testing.assert_close(session.step().probabilities,
                               expected,
                               rtol=0,
                               atol=1e-4)


@pytest.fixture(params=[(1, 3), (4, 64)], ids=str)
def snapshot_limits(monkeypatch, request):
    """Also keeps so few snapshots that most backtracks need an older one."""
    n_recent, spacing = request.param
    monkeypatch.setattr(cache_lib, 'N_RECENT_SNAPSHOTS', n_recent)
    monkeypatch.setattr(cache_lib, 'SNAPSHOT_SPACING', spacing)


@pytest.mark.usefixtures('snapshot_limits')
@pytest.mark.parametrize('rounds', [
    [(1, 1)],
    [(8, 1)],
    [(8, 5)],
    [(8, 8)],
    [(8, 2), (1, 2), (1, 3), (6, 1)],
    [(8, 3), (1, 1), (2, 2)],
])
def test_generation_after_backtrack_matches_uncached_model(
        model, make_session, rounds):
    session = make_session(model)

    play(session, rounds)

    for _ in range(3):
        assert_next_step_matches_uncached_model(session)


@pytest.mark.parametrize('n_tokens', [1, 3])
def test_backtrack_to_one_token_prompt_matches_uncached_model(
        model, make_session, n_tokens):
    session = make_session(model, prompt_ids=(1,))

    play(session, [(n_tokens, n_tokens)])

    assert_next_step_matches_uncached_model(session)


def test_backtrack_does_not_process_kept_tokens_again(model, make_session):
    session = make_session(model)
    play(session, [(8, 2), (1, 2)])
    lengths = []
    hook = model.register_forward_pre_hook(
        lambda _, args, kwargs: lengths.append(kwargs['input_ids'].shape[1]),
        with_kwargs=True)

    session.step()
    session.step()
    hook.remove()

    assert lengths == [1, 1]


def test_long_backtrack_only_processes_tokens_after_snapshot(
        monkeypatch, model, make_session):
    monkeypatch.setattr(cache_lib, 'SNAPSHOT_SPACING', 8)
    session = make_session(model)
    play(session, [(40, 20)])
    lengths = []
    hook = model.register_forward_pre_hook(
        lambda _, args, kwargs: lengths.append(kwargs['input_ids'].shape[1]),
        with_kwargs=True)

    session.step()
    session.step()
    hook.remove()

    # 26 tokens are left, and the newest snapshot has 24 of them.
    is_recurrent = bool(cache_lib._recurrent(session._cache.layers))
    assert lengths == [2 if is_recurrent else 1, 1]


def test_number_of_snapshots_is_limited(monkeypatch, model, make_session):
    monkeypatch.setattr(cache_lib, 'SNAPSHOT_SPACING', 4)
    session = make_session(model)

    play(session, [(60, 0)])

    lengths = [length for length, _ in session._cache._snapshots]
    if cache_lib._recurrent(session._cache.layers):
        assert lengths == [6, 48, 52, 56, 60, 62, 63, 64, 65]
    else:
        assert not lengths


@pytest.mark.parametrize('n_steps', [0, 3])
def test_step_can_be_retried_after_model_fails(model, make_session, n_steps):
    session = make_session(model)
    play(session, [(n_steps, 0)])

    def fail(*_):
        raise RuntimeError('out of memory')

    hook = model.lm_head.register_forward_pre_hook(fail)
    with pytest.raises(RuntimeError, match='out of memory'):
        session.step()
    hook.remove()

    assert_next_step_matches_uncached_model(session)


def test_rollback_fails_for_layers_it_cannot_restore(monkeypatch):
    cache = cache_lib.RollbackCache(CONFIGS['full']())
    cache.save(8)
    monkeypatch.setattr(cache, 'layers', [MagicMock()])

    assert not cache.rollback(2)


PROMPTS = [
    '1 2 3 4 5 6', '7', '8 9', '3 1 4 1 5 9 2 6 5 3 5 8', '10 11', '7 7 7'
]


@pytest.fixture
def generator(model):
    """Uses prompts and outputs that are lists of token IDs."""

    def tokenize(text, **_):
        inputs = MagicMock()
        inputs.to.return_value.input_ids = torch.tensor(
            [[int(token_id) for token_id in text.split()]])
        return inputs

    tokenizer = MagicMock(side_effect=tokenize,
                          eos_token_id=None,
                          bos_token=None)
    tokenizer.decode.side_effect = lambda ids, **_: ' '.join(
        str(int(token_id)) for token_id in torch.as_tensor(ids).view(-1))
    return Generator(model, tokenizer)


@pytest.mark.usefixtures('snapshot_limits')
@pytest.mark.parametrize('batch_size', [3, 10])
@pytest.mark.parametrize('operator', [
    ProbabilityThreshold(0.3, backtrack_count=1),
    ProbabilityThreshold(0.2, backtrack_count=4),
    NGramOverlap(2, backtrack_count=3),
],
                         ids=str)
def test_batch_matches_single_generation(generator, operator, batch_size):
    settings = {
        'operator': operator,
        'temperature': 0.0,
        'max_new_tokens': 25,
        'stop_sequences': [' 3', ' 17'],
    }
    expected = [generator.generate(prompt, **settings) for prompt in PROMPTS]

    outputs = generator.generate_batch(PROMPTS, batch_size, **settings)

    assert outputs == expected


@pytest.mark.parametrize('backtrack_count', [3, 9])
def test_random_batch_matches_generation_without_rollback(
        monkeypatch, generator, backtrack_count):
    monkeypatch.setattr(cache_lib, 'N_RECENT_SNAPSHOTS', 1)
    monkeypatch.setattr(cache_lib, 'SNAPSHOT_SPACING', 3)
    choices = random.Random(backtrack_count)
    prompts = [
        ' '.join(
            str(choices.randrange(32))
            for _ in range(choices.randint(1, 14)))
        for _ in range(8)
    ]
    settings = {
        'operator': ProbabilityThreshold(0.05, backtrack_count),
        'temperature': 0.7,
        'max_new_tokens': 20,
    }

    outputs = generator.generate_batch(prompts, 3, seeds=range(8), **settings)

    monkeypatch.setattr(cache_lib.RollbackCache, 'rollback', lambda *_: False)
    assert outputs == [
        generator.generate(prompt, seed=seed, **settings)
        for seed, prompt in enumerate(prompts)
    ]


def test_batch_processes_prompts_together(generator):
    batch_sizes = []
    hook = generator.model.register_forward_pre_hook(
        lambda _, args, kwargs: batch_sizes.append(kwargs['input_ids'].shape[0]
                                                  ),
        with_kwargs=True)

    generator.generate_batch(PROMPTS[:3], batch_size=3, max_new_tokens=5)
    hook.remove()

    assert batch_sizes == [1, 1, 1, 3, 3, 3, 3]


def test_batch_does_not_process_kept_tokens_again(generator):
    lengths = []
    hook = generator.model.register_forward_pre_hook(
        lambda _, args, kwargs: lengths.append(kwargs['input_ids'].shape),
        with_kwargs=True)

    generator.generate_batch(PROMPTS[:2],
                             batch_size=2,
                             operator=BacktrackOnce(at_token=6, n_tokens=3),
                             max_new_tokens=8)
    hook.remove()

    assert lengths == [(1, 6), (1, 1)] + [(2, 1)] * 10


def test_batch_saves_no_snapshots_without_operator(monkeypatch, generator):
    save_snapshot = MagicMock()
    monkeypatch.setattr(cache_lib, '_add_snapshot', save_snapshot)

    generator.generate_batch(PROMPTS[:2], batch_size=2, max_new_tokens=8)

    # Each prompt is processed alone before it joins the batch.
    assert save_snapshot.call_count <= 2


class BacktrackOnce:
    """Requests one backtrack after a number of tokens."""

    def __init__(self, at_token, n_tokens):
        self.at_token = at_token
        self.n_tokens = n_tokens
        self.n_calls = 0

    def __call__(self, logits, probabilities, position, token):
        self.n_calls += 1
        return self.n_tokens if self.n_calls == self.at_token else 0

    def backtrack(self, n_tokens):
        pass

    def reset(self):
        self.n_calls = 0


def test_batch_can_remove_everything_after_one_token_prompt(generator):
    settings = {
        'operator': BacktrackOnce(at_token=3, n_tokens=3),
        'temperature': 0.0,
        'max_new_tokens': 8,
    }
    expected = [generator.generate(prompt, **settings) for prompt in ('7', '8')]

    assert generator.generate_batch(['7', '8'], 2, **settings) == expected


@torch.inference_mode()
def test_batch_snapshots_do_not_keep_other_rows(monkeypatch, model):
    monkeypatch.setattr(cache_lib, 'SNAPSHOT_SPACING', 4)
    batch = cache_lib.BatchCache(model.config, keep_snapshots=True)
    for _ in range(3):
        cache = cache_lib.RollbackCache(model.config)
        model(input_ids=torch.tensor([PROMPT_IDS]), past_key_values=cache)
        cache.save(len(PROMPT_IDS))
        batch.add_row(cache)

    for _ in range(12):
        model(input_ids=torch.ones(3, 1, dtype=torch.long),
              attention_mask=batch.attention_mask(),
              past_key_values=batch)
        batch.save()
    batch.rollback(0, 2)

    # Only the newest snapshots of rows without a rollback may share memory.
    kept = batch._rows[0].snapshots + [
        snapshot for row in batch._rows[1:]
        for snapshot in row.snapshots[:-cache_lib.N_RECENT_SNAPSHOTS]
    ]
    assert len(kept) == (11 if cache_lib._recurrent(batch.layers) else 0)
    assert all(state.untyped_storage().nbytes() == state.nbytes
               for _, layers in kept
               for layer in layers
               for states in layer
               for state in states.values()
               if state is not None)


def test_batch_without_prompts_returns_nothing(generator):
    assert not generator.generate_batch([], batch_size=2)


def test_batch_raises_for_invalid_batch_size(generator):
    with pytest.raises(ValueError, match='`batch_size` must be'):
        generator.generate_batch(PROMPTS, batch_size=0)


def test_batch_raises_for_single_seed(generator):
    with pytest.raises(ValueError, match='Use `seeds`'):
        generator.generate_batch(PROMPTS, batch_size=2, seed=0)


def test_batch_copies_operator_at_most_once_per_prompt(generator):
    n_copies = 0

    class CountCopies(BacktrackOnce):

        def __deepcopy__(self, _):
            nonlocal n_copies
            n_copies += 1
            return CountCopies(self.at_token, self.n_tokens)

    generator.generate_batch(PROMPTS[:2],
                             batch_size=16,
                             operator=CountCopies(at_token=6, n_tokens=3),
                             max_new_tokens=8)

    assert n_copies == 2


def test_batch_raises_for_layers_it_cannot_restore(monkeypatch, generator):
    monkeypatch.setattr(cache_lib.RollbackCache, '_can_restore_layers',
                        lambda _: False)

    with pytest.raises(ValueError, match='does not support batches'):
        generator.generate_batch(PROMPTS, batch_size=2)


def test_batch_supports_thinking(generator):
    generator.tokenizer.encode.side_effect = lambda text, **_: [int(text)]
    settings = {
        'think_end_token': '5',
        'temperature': 0.0,
        'max_new_tokens': 25,
        'operator': ProbabilityThreshold(0.3),
    }
    expected = [generator.generate(prompt, **settings) for prompt in PROMPTS]

    assert generator.generate_batch(PROMPTS, 3, **settings) == expected


def test_seeded_text_does_not_depend_on_batch(generator):
    settings = {
        'max_new_tokens': 25,
        'operator': ProbabilityThreshold(0.03, backtrack_count=2),
    }
    seeds = list(range(len(PROMPTS)))
    expected = [
        generator.generate(prompt, seed=seed, **settings)
        for prompt, seed in zip(PROMPTS, seeds)
    ]
    torch.manual_seed(123)

    assert generator.generate_batch(PROMPTS, 3, seeds=seeds,
                                    **settings) == expected
    assert generator.generate(PROMPTS[0], seed=99, **settings) != expected[0]


def test_stream_yields_result_as_soon_as_it_is_finished(generator):
    stream = generator.stream_batch(PROMPTS, 2, max_new_tokens=5)
    n_calls = 0

    def count_calls(*_):
        nonlocal n_calls
        n_calls += 1

    hook = generator.model.register_forward_hook(count_calls)
    next(stream)
    n_calls_first = n_calls
    remaining = list(stream)
    hook.remove()

    assert len(remaining) == len(PROMPTS) - 1
    assert all(result.n_tokens == 5 and result.reached_limit
               for _, result in remaining)
    assert n_calls_first < n_calls


def test_batch_raises_when_seeds_are_missing(generator):
    with pytest.raises(ValueError, match='`seeds` must contain one seed'):
        generator.generate_batch(PROMPTS, 2, seeds=[1])
