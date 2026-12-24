# pylint: disable=missing-module-docstring
# pylint: disable=missing-function-docstring
# pylint: disable=redefined-outer-name
# pylint: disable=protected-access
# pylint: disable=unexpected-keyword-arg

from unittest.mock import MagicMock

import pytest
import torch
from transformers import (AutoModelForCausalLM, Gemma4TextConfig, Lfm2Config,
                          LlamaConfig, MistralConfig, Qwen3_5TextConfig)

from backtracking_llm import cache as cache_lib
from backtracking_llm.generation import GenerationSession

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


@pytest.mark.parametrize('max_snapshots', [2, 16])
@pytest.mark.parametrize('rounds', [
    [(1, 1)],
    [(8, 1)],
    [(8, 5)],
    [(8, 8)],
    [(8, 2), (1, 2), (1, 3), (6, 1)],
    [(8, 3), (1, 1), (2, 2)],
])
def test_generation_after_backtrack_matches_uncached_model(
        monkeypatch, model, make_session, rounds, max_snapshots):
    monkeypatch.setattr(cache_lib, 'MAX_SNAPSHOTS', max_snapshots)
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
