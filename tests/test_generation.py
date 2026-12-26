# pylint: disable=missing-module-docstring

import json
from unittest.mock import MagicMock, Mock, patch

import pytest
import torch
from tokenizers import Tokenizer, decoders, models
from transformers import (LlamaConfig, LlamaForCausalLM, PreTrainedModel,
                          PreTrainedTokenizer, PreTrainedTokenizerFast,
                          TopPLogitsWarper)

from backtracking_llm.generation import (GenerationResult, Generator,
                                         GenerationSession)
from backtracking_llm.decision import (CycleRepetition, EntropyThreshold,
                                       LogitThreshold, NGramOverlap, Operator,
                                       ProbabilityDrop, ProbabilityMargin,
                                       ProbabilityThreshold, ProbabilityTrend,
                                       Repetition, WindowedSurprisal)

# pylint: disable=redefined-outer-name
# pylint: disable=protected-access
# pylint: disable=missing-function-docstring


@pytest.fixture
def mock_model():
    model = MagicMock()
    model.device = 'cpu'
    model.return_value.logits = torch.randn(1, 1, 10)
    model.generation_config.eos_token_id = None
    return model


@pytest.fixture
def mock_tokenizer():
    tokenizer = MagicMock()
    tokenizer.eos_token_id = 9
    tokenizer.bos_token = None

    mock_inputs = MagicMock()
    mock_inputs.input_ids = torch.tensor([[1, 2, 3]])
    mock_inputs.to.return_value = mock_inputs

    tokenizer.return_value = mock_inputs
    tokenizer.decode.return_value = 'decoded text'

    return tokenizer


@pytest.fixture(scope='module')
def tiny_model():
    torch.manual_seed(0)
    # pylint: disable-next=unexpected-keyword-arg
    config = LlamaConfig(vocab_size=32,
                         hidden_size=16,
                         intermediate_size=32,
                         num_hidden_layers=2,
                         num_attention_heads=2,
                         max_position_embeddings=64,
                         eos_token_id=None)
    return LlamaForCausalLM(config).eval()


def test_generator_init(mock_model, mock_tokenizer):
    generator = Generator(mock_model, mock_tokenizer)
    assert generator.model is mock_model
    assert generator.tokenizer is mock_tokenizer


def test_generate_raises_for_invalid_backtrack_every_n(mock_model,
                                                       mock_tokenizer):
    generator = Generator(mock_model, mock_tokenizer)
    with pytest.raises(ValueError, match='must be a positive integer'):
        generator.generate('prompt', backtrack_every_n=0)


def test_generate_stops_at_max_new_tokens(mock_model, mock_tokenizer):
    mock_model.return_value.logits = torch.full((1, 1, 10), -10.0)
    mock_model.return_value.logits[0, 0, 5] = 10.0

    generator = Generator(mock_model, mock_tokenizer)
    generator.generate('prompt', max_new_tokens=5, top_k=10)

    final_call_args = mock_tokenizer.decode.call_args[0][0]
    assert final_call_args.shape[0] == 5


def test_generate_stops_at_eos_token(mock_model, mock_tokenizer):
    logits_first = torch.full((1, 1, 10), -10.0)
    logits_first[0, 0, 5] = 10.0
    logits_second = torch.full((1, 1, 10), -10.0)
    logits_second[0, 0, 9] = 10.0
    mock_model.return_value.logits = logits_second
    mock_model.side_effect = [
        MagicMock(logits=logits_first),
        MagicMock(logits=logits_second),
    ]

    generator = Generator(mock_model, mock_tokenizer)
    generator.generate('prompt', max_new_tokens=10, top_k=10)

    final_call_args = mock_tokenizer.decode.call_args[0][0]
    assert final_call_args.shape[0] == 2


def test_generate_uses_kv_cache(mock_model, mock_tokenizer):
    mock_model.return_value.logits = torch.full((1, 1, 10), -10.0)
    mock_model.return_value.logits[0, 0, 5] = 10.0

    generator = Generator(mock_model, mock_tokenizer)
    generator.generate('prompt', max_new_tokens=3, top_k=3)
    first_call_input_ids = mock_model.call_args_list[0].kwargs['input_ids']
    assert first_call_input_ids.shape[1] == 3

    second_call_input_ids = mock_model.call_args_list[1].kwargs['input_ids']
    assert second_call_input_ids.shape[1] == 1


def test_generate_applies_backtracking(mock_model, mock_tokenizer):
    mock_tokenizer.eos_token_id = None
    mock_model.return_value.logits = torch.full((1, 1, 10), -10.0)
    mock_model.return_value.logits[0, 0, 5] = 10.0

    mock_operator = Mock(spec=Operator)
    mock_operator.side_effect = [0, 1, 0, 0, 0]

    generator = Generator(mock_model, mock_tokenizer)
    generator.generate('prompt',
                       operator=mock_operator,
                       max_new_tokens=4,
                       backtrack_every_n=1,
                       top_k=5)

    assert mock_operator.call_count == 5
    final_call_args = mock_tokenizer.decode.call_args[0][0]
    assert final_call_args.shape[0] == 4


def test_generate_discards_token_on_clipped_backtrack(mock_model,
                                                      mock_tokenizer):
    mock_model.return_value.logits = torch.full((1, 1, 10), -10.0)
    mock_model.return_value.logits[0, 0, 5] = 10.0

    mock_operator = Mock(spec=Operator)
    mock_operator.side_effect = [2, 0]

    generator = Generator(mock_model, mock_tokenizer)
    generator.generate('prompt',
                       operator=mock_operator,
                       max_new_tokens=1,
                       backtrack_every_n=1,
                       top_k=5)

    assert mock_model.call_count == 2
    assert mock_operator.call_count == 2

    final_call_args = mock_tokenizer.decode.call_args[0][0]
    assert final_call_args.shape[0] == 1


def test_only_computes_logits_of_last_token(tiny_model, mock_tokenizer):
    n_positions = []
    tiny_model.lm_head.register_forward_hook(
        lambda _, __, logits: n_positions.append(logits.shape[1]))

    Generator(tiny_model, mock_tokenizer).generate('test', max_new_tokens=1)

    assert n_positions == [1]


def test_generator_repr_with_name_attributes(mock_model, mock_tokenizer):
    mock_model.config._name_or_path = 'test-model'
    mock_tokenizer.name_or_path = 'test-tokenizer'

    generator = Generator(mock_model, mock_tokenizer)
    expected_repr = "<Generator model='test-model', tokenizer='test-tokenizer'>"

    assert repr(generator) == expected_repr


def test_generator_repr_fallback_on_missing_attributes():
    mock_model = MagicMock(spec=PreTrainedModel)
    del mock_model.config

    mock_tokenizer = MagicMock(spec=PreTrainedTokenizer)
    del mock_tokenizer.name_or_path

    generator = Generator(mock_model, mock_tokenizer)

    model_class_name = mock_model.__class__.__name__
    tokenizer_class_name = mock_tokenizer.__class__.__name__
    expected_repr = (f"<Generator model='{model_class_name}', "
                     f"tokenizer='{tokenizer_class_name}'>")

    assert repr(generator) == expected_repr


@patch('backtracking_llm.generation.AutoTokenizer.from_pretrained')
@patch('backtracking_llm.generation.AutoModelForCausalLM.from_pretrained')
def test_from_pretrained_calls_dependencies_correctly(
        mock_model_from_pretrained, mock_tokenizer_from_pretrained):
    mock_model = Mock()
    mock_tokenizer = Mock()
    mock_model_from_pretrained.return_value = mock_model
    mock_tokenizer_from_pretrained.return_value = mock_tokenizer

    model_name = 'gpt2'

    generator = Generator.from_pretrained(model_name)

    mock_model_from_pretrained.assert_called_once_with(model_name)
    mock_tokenizer_from_pretrained.assert_called_once_with(
        model_name, trust_remote_code=None)

    assert isinstance(generator, Generator)
    assert generator.model is mock_model
    assert generator.tokenizer is mock_tokenizer


@patch('backtracking_llm.generation.AutoTokenizer.from_pretrained')
@patch('backtracking_llm.generation.AutoModelForCausalLM.from_pretrained')
def test_from_pretrained_passes_model_kwargs(mock_model_from_pretrained,
                                             mock_tokenizer_from_pretrained):
    model_name = 'gpt2'
    model_kwargs = {'device_map': 'auto', 'torch_dtype': torch.bfloat16}

    Generator.from_pretrained(model_name, **model_kwargs)

    mock_model_from_pretrained.assert_called_once_with(model_name,
                                                       **model_kwargs)
    mock_tokenizer_from_pretrained.assert_called_once_with(
        model_name, trust_remote_code=None)


def test_from_pretrained_loads_tokenizer_with_custom_code(
        tiny_model, tmp_path, monkeypatch):
    # Transformers copies custom code here before it runs it.
    monkeypatch.setattr('transformers.dynamic_module_utils.HF_MODULES_CACHE',
                        str(tmp_path / 'modules'))
    monkeypatch.syspath_prepend(tmp_path / 'modules')
    path = tmp_path / 'model'
    tiny_model.save_pretrained(path)
    PreTrainedTokenizerFast(tokenizer_object=Tokenizer(
        models.WordLevel({'a': 0}, unk_token='a'))).save_pretrained(path)
    (path / 'custom.py').write_text(
        'from transformers import PreTrainedTokenizerFast\n'
        'class CustomTokenizer(PreTrainedTokenizerFast):\n'
        '    pass\n')
    config_path = path / 'tokenizer_config.json'
    config = json.loads(config_path.read_text())
    config['tokenizer_class'] = 'CustomTokenizer'
    config['auto_map'] = {'AutoTokenizer': [None, 'custom.CustomTokenizer']}
    config_path.write_text(json.dumps(config))

    generator = Generator.from_pretrained(str(path), trust_remote_code=True)

    assert type(generator.tokenizer).__name__ == 'CustomTokenizer'


def test_call_is_alias_for_generate(mock_model, mock_tokenizer):
    generator = Generator(mock_model, mock_tokenizer)

    assert generator.__call__ == generator.generate


@patch('backtracking_llm.generation.torch.topk')
def test_generate_caps_top_k_at_vocab_size(mock_topk, mock_model,
                                           mock_tokenizer):
    vocab_size = 30

    requested_top_k = 100

    mock_topk.return_value = (torch.tensor([[1.0]]), torch.tensor([[5]]))
    mock_model.return_value.logits = torch.randn(1, 1, vocab_size)

    generator = Generator(mock_model, mock_tokenizer)

    generator.generate('prompt', max_new_tokens=1, top_k=requested_top_k)

    called_k = mock_topk.call_args[0][1]
    assert called_k == vocab_size
    assert called_k != requested_top_k


def test_generate_stops_on_single_token_stop_sequence(mock_model,
                                                      mock_tokenizer):
    token_sequence = [5, 6, 7, 8]
    side_effects = []
    for token_id in token_sequence:
        logits = torch.full((1, 1, 10), -10.0)
        logits[0, 0, token_id] = 10.0
        side_effects.append(MagicMock(logits=logits))

    mock_model.side_effect = side_effects

    def decode_side_effect(ids, skip_special_tokens=True):
        _ = skip_special_tokens
        text = ''.join([f'<{i}>' for i in ids.tolist()])
        return text.replace('<7>', ' STOP')

    mock_tokenizer.decode.side_effect = decode_side_effect
    stop_sequences = [' STOP']

    generator = Generator(mock_model, mock_tokenizer)

    generator.generate('prompt',
                       max_new_tokens=10,
                       stop_sequences=stop_sequences)

    assert mock_model.call_count == 3


def test_generate_stops_on_multi_token_stop_sequence(mock_model,
                                                     mock_tokenizer):
    token_sequence = [5, 6, 7]
    side_effects = []
    for token_id in token_sequence:
        logits = torch.full((1, 1, 10), -10.0)
        logits[0, 0, token_id] = 10.0
        side_effects.append(MagicMock(logits=logits))

    mock_model.side_effect = side_effects

    decode_outputs = ['token5', 'token5 User:', 'token5 User: t7']
    mock_tokenizer.decode.side_effect = decode_outputs

    stop_sequences = ['User:']
    generator = Generator(mock_model, mock_tokenizer)

    generator.generate('prompt',
                       max_new_tokens=10,
                       top_k=5,
                       stop_sequences=stop_sequences)

    assert mock_model.call_count == 2


@patch('backtracking_llm.generation.torch.topk')
def test_generate_applies_temperature_scaling_to_logits(mock_topk, mock_model,
                                                        mock_tokenizer):
    original_logits = torch.tensor([[[0.0, 2.0, 4.0]]])
    mock_model.return_value.logits = original_logits

    mock_topk.return_value = (torch.tensor([[1.0]]), torch.tensor([[2]]))

    temperature = 2.0
    expected_scaled_logits = original_logits / temperature

    generator = Generator(mock_model, mock_tokenizer)

    generator.generate('prompt', temperature=temperature, max_new_tokens=1)

    actual_logits_passed_to_topk = mock_topk.call_args[0][0]
    assert torch.allclose(actual_logits_passed_to_topk, expected_scaled_logits)


@patch('backtracking_llm.generation.torch.topk')
def test_generate_skips_temperature_scaling_when_zero(mock_topk, mock_model,
                                                      mock_tokenizer):
    original_logits = torch.tensor([[[0.0, 2.0, 4.0]]])
    mock_model.return_value.logits = original_logits
    mock_topk.return_value = (torch.tensor([[1.0]]), torch.tensor([[2]]))

    temperature = 0.0

    generator = Generator(mock_model, mock_tokenizer)

    generator.generate('prompt', temperature=temperature, max_new_tokens=1)

    actual_logits_passed_to_topk = mock_topk.call_args[0][0]
    assert torch.allclose(actual_logits_passed_to_topk, original_logits)


def test_generation_session_exists_and_is_callable():
    assert callable(GenerationSession)


def test_generation_session_backtrack_method(mock_model, mock_tokenizer):
    original_logits = torch.tensor([[[0.0, 2.0, 4.0]]])
    mock_model.return_value.logits = original_logits
    session = GenerationSession(mock_model,
                                mock_tokenizer,
                                prompt='hi',
                                top_k=10)
    session.step()
    session.step()

    assert session._input_ids.shape[1] == 5

    session.backtrack(10)

    assert session._input_ids.shape[1] == 3
    assert session._generated_token_count == 0


def test_generation_session_done_persists_after_backtrack(
        mock_model, mock_tokenizer):
    session = GenerationSession(mock_model,
                                mock_tokenizer,
                                prompt='hi',
                                max_new_tokens=1,
                                top_k=10)

    session.step()
    assert session.done

    session.backtrack(1)
    assert not session.done


def test_generation_session_raises_after_done(mock_model, mock_tokenizer):
    session = GenerationSession(mock_model, mock_tokenizer, prompt='hi')
    session._done = True

    with pytest.raises(RuntimeError, match='done'):
        session.step()


def test_generation_backtrack_returns_on_negative(mock_model, mock_tokenizer,
                                                  caplog):
    session = GenerationSession(mock_model, mock_tokenizer, prompt='hi')

    shape_before = session._input_ids.shape

    session.backtrack(-1)

    shape_after = session._input_ids.shape

    assert 'negative' in caplog.text
    assert shape_before == shape_after


def test_generation_backtrack_returns_on_no_tokens(mock_model, mock_tokenizer,
                                                   caplog):
    session = GenerationSession(mock_model, mock_tokenizer, prompt='hi')

    shape_before = session._input_ids.shape

    session.backtrack(1)

    shape_after = session._input_ids.shape

    assert 'No tokens' in caplog.text
    assert shape_before == shape_after


def test_generation_backtrack_returns_on_0_tokens(mock_model, mock_tokenizer,
                                                  caplog):
    session = GenerationSession(mock_model,
                                mock_tokenizer,
                                prompt='hi',
                                top_k=10)
    session.step()

    shape_before = session._input_ids.shape

    session.backtrack(0)

    shape_after = session._input_ids.shape

    assert '0 tokens' in caplog.text
    assert shape_before == shape_after


def test_generation_is_greedy_when_temperature_is_zero(tiny_model,
                                                       mock_tokenizer):
    mock_tokenizer.eos_token_id = -1
    session = GenerationSession(tiny_model,
                                mock_tokenizer,
                                prompt='hi',
                                temperature=0.0,
                                top_k=32)

    for _ in range(10):
        with torch.no_grad():
            logits = tiny_model(input_ids=session.token_ids,
                                use_cache=False).logits[0, -1]
        assert session.step().token_id == logits.argmax().item()


def test_generation_session_raises_for_negative_temperature(
        mock_model, mock_tokenizer):
    with pytest.raises(ValueError, match='`temperature` must be non-negative'):
        GenerationSession(mock_model,
                          mock_tokenizer,
                          prompt='hi',
                          temperature=-0.1)


def test_generate_passes_1d_tensors_to_operator_when_top_k_is_one(
        tiny_model, mock_tokenizer):
    mock_tokenizer.eos_token_id = -1
    generator = Generator(tiny_model, mock_tokenizer)

    generator.generate('prompt',
                       operator=ProbabilityThreshold(),
                       max_new_tokens=3,
                       top_k=1)

    assert mock_tokenizer.decode.call_args[0][0].shape[0] == 3


@pytest.mark.parametrize('model_eos, tokenizer_eos', [
    ([4, 5], 9),
    (5, 9),
    (None, 5),
    (5, None),
])
def test_generation_stops_on_any_eos_token(mock_model, mock_tokenizer,
                                           model_eos, tokenizer_eos):
    mock_model.return_value.logits = torch.full((1, 1, 10), -100.0)
    mock_model.return_value.logits[0, 0, 5] = 100.0
    mock_model.generation_config.eos_token_id = model_eos
    mock_tokenizer.eos_token_id = tokenizer_eos
    session = GenerationSession(mock_model,
                                mock_tokenizer,
                                prompt='hi',
                                top_k=10)

    session.step()

    assert session.done


def ranked_tokens(model, context):
    with torch.no_grad():
        logits = model(input_ids=context, use_cache=False).logits[0, -1]
    return logits.argsort(descending=True).tolist()


@pytest.fixture
def greedy_session(tiny_model, mock_tokenizer):
    mock_tokenizer.eos_token_id = -1
    return GenerationSession(tiny_model,
                             mock_tokenizer,
                             prompt='hi',
                             temperature=0.0,
                             top_k=32,
                             max_backtracks_per_position=2)


def test_rejected_tokens_are_not_chosen_again(tiny_model, greedy_session):
    ranking = ranked_tokens(tiny_model, greedy_session.token_ids)

    chosen = [greedy_session.step().token_id]
    for _ in range(2):
        greedy_session.backtrack(1)
        chosen.append(greedy_session.step().token_id)

    assert chosen == ranking[:3]


def test_backtrack_bans_first_removed_token(tiny_model, greedy_session):
    ranking = ranked_tokens(tiny_model, greedy_session.token_ids)
    for _ in range(3):
        greedy_session.step()

    greedy_session.backtrack(3)

    assert greedy_session.step().token_id == ranking[1]


def test_bans_are_lifted_when_earlier_tokens_change(tiny_model, greedy_session):
    greedy_session.step()
    greedy_session.step()
    greedy_session.backtrack(1)
    greedy_session.step()
    greedy_session.backtrack(2)
    greedy_session.step()

    ranking = ranked_tokens(tiny_model, greedy_session.token_ids)

    assert greedy_session.step().token_id == ranking[0]


def test_backtrack_is_ignored_when_position_limit_is_reached(greedy_session):
    greedy_session.operator = Mock(spec=Operator, return_value=0)
    for _ in range(2):
        greedy_session.step()
        greedy_session.backtrack(1)
    greedy_session.step()
    token_ids = greedy_session.token_ids
    greedy_session.operator.backtrack.reset_mock()

    greedy_session.backtrack(1)

    assert torch.equal(greedy_session.token_ids, token_ids)
    assert greedy_session.generated_token_count == 1
    greedy_session.operator.backtrack.assert_not_called()


def test_ignored_backtrack_keeps_session_done(tiny_model, mock_tokenizer):
    session = GenerationSession(tiny_model,
                                mock_tokenizer,
                                prompt='hi',
                                max_new_tokens=1,
                                max_backtracks_per_position=1)
    session.step()
    session.backtrack(1)
    session.step()

    session.backtrack(1)

    assert session.done


def test_generation_session_raises_for_invalid_backtrack_limit(
        mock_model, mock_tokenizer):
    with pytest.raises(ValueError, match='`max_backtracks_per_position`'):
        GenerationSession(mock_model,
                          mock_tokenizer,
                          prompt='hi',
                          max_backtracks_per_position=0)


@pytest.mark.parametrize('temperature', [0.0, 1.0])
@pytest.mark.parametrize('operator', [
    ProbabilityThreshold(0.99, backtrack_count=3),
    EntropyThreshold(0.0, backtrack_count=3),
    ProbabilityMargin(1.0, backtrack_count=3),
    ProbabilityDrop(0.0, backtrack_count=3),
    ProbabilityTrend(2, 0.99, backtrack_count=3),
    LogitThreshold(1e9, backtrack_count=3),
    Repetition(1),
    NGramOverlap(2, backtrack_count=3),
    CycleRepetition(1, min_loop_length=1),
    WindowedSurprisal(0.01, window_size=3),
],
                         ids=lambda operator: type(operator).__name__)
def test_generate_terminates_with_aggressive_operator(tiny_model,
                                                      mock_tokenizer, operator,
                                                      temperature):
    mock_tokenizer.eos_token_id = -1
    mock_tokenizer.decode.side_effect = lambda ids, **_: str(ids)
    generator = Generator(tiny_model, mock_tokenizer)

    generator.generate('prompt',
                       operator=operator,
                       max_new_tokens=10,
                       temperature=temperature,
                       max_backtracks_per_position=2)

    assert mock_tokenizer.decode.call_args[0][0].shape[0] == 10


def test_generate_resets_operator_between_generations(tiny_model,
                                                      mock_tokenizer):
    mock_tokenizer.eos_token_id = -1
    mock_tokenizer.decode.side_effect = lambda ids, **_: str(ids)
    generator = Generator(tiny_model, mock_tokenizer)
    operator = NGramOverlap(2)

    outputs = [
        generator.generate('prompt',
                           operator=operator,
                           max_new_tokens=15,
                           temperature=0.0) for _ in range(2)
    ]

    assert outputs[0] == outputs[1]


def test_operator_sees_every_token_but_acts_on_every_nth(
        tiny_model, mock_tokenizer):
    mock_tokenizer.eos_token_id = -1
    operator = Mock(spec=Operator, return_value=1)
    session = GenerationSession(tiny_model,
                                mock_tokenizer,
                                prompt='hi',
                                operator=operator,
                                backtrack_every_n=3)

    requests = [session.step().backtrack_count for _ in range(6)]

    assert operator.call_count == 6
    assert requests == [0, 0, 1, 0, 0, 1]


def sampled_tokens(model, tokenizer, **kwargs):
    """Samples the first token many times and returns the distinct results."""
    torch.manual_seed(0)
    return {
        GenerationSession(model, tokenizer, prompt='hi',
                          **kwargs).step().token_id for _ in range(300)
    }


@pytest.mark.parametrize('top_p', [0.01, 0.3, 0.5, 0.7, 0.9, 1.0])
def test_top_p_samples_same_tokens_as_transformers(mock_model, mock_tokenizer,
                                                   top_p):
    probabilities = torch.tensor([0.11, 0.42, 0.06, 0.24, 0.17])
    logits = probabilities.log()
    mock_model.return_value.logits = logits.view(1, 1, -1)
    kept = TopPLogitsWarper(top_p)(None, logits.view(1, -1)).isfinite()
    expected = set(kept[0].nonzero().flatten().tolist())

    assert sampled_tokens(mock_model, mock_tokenizer, top_p=top_p) == expected


def test_top_p_applies_after_top_k(mock_model, mock_tokenizer):
    probabilities = torch.tensor([0.4, 0.3, 0.2, 0.1])
    mock_model.return_value.logits = probabilities.log().view(1, 1, -1)

    # Top-k raises the first probability to 0.4 / 0.7, which exceeds 0.5.
    assert sampled_tokens(mock_model, mock_tokenizer, top_k=2, top_p=0.5) == {0}


def test_top_p_applies_after_bans(mock_model, mock_tokenizer):
    probabilities = torch.tensor([0.9, 0.06, 0.03, 0.01])
    mock_model.return_value.logits = probabilities.log().view(1, 1, -1)
    session = GenerationSession(mock_model,
                                mock_tokenizer,
                                prompt='hi',
                                top_p=0.5)

    chosen = []
    for _ in range(4):
        chosen.append(session.step().token_id)
        session.backtrack(1)

    assert chosen == [0, 1, 2, 3]


def test_top_p_does_not_change_what_operators_see(mock_model, mock_tokenizer):
    probabilities = torch.tensor([0.9, 0.06, 0.03, 0.01])
    mock_model.return_value.logits = probabilities.log().view(1, 1, -1)
    operator = Mock(spec=Operator, return_value=0)
    session = GenerationSession(mock_model,
                                mock_tokenizer,
                                prompt='hi',
                                operator=operator,
                                top_p=0.5)

    result = session.step()

    torch.testing.assert_close(operator.call_args.args[1], probabilities)
    torch.testing.assert_close(result.probabilities, probabilities)


def test_top_p_keeps_zero_temperature_greedy(tiny_model, mock_tokenizer):
    mock_tokenizer.eos_token_id = -1
    sessions = [
        GenerationSession(tiny_model,
                          mock_tokenizer,
                          prompt='hi',
                          temperature=0.0,
                          top_p=top_p) for top_p in (0.1, 1.0)
    ]

    outputs = [[s.step().token_id for _ in range(10)] for s in sessions]

    assert outputs[0] == outputs[1]


@pytest.mark.parametrize('top_k', [-1, 0])
def test_generate_raises_for_invalid_top_k(mock_model, mock_tokenizer, top_k):
    generator = Generator(mock_model, mock_tokenizer)

    with pytest.raises(ValueError, match='`top_k` must be'):
        generator.generate('prompt', top_k=top_k)


@pytest.mark.parametrize('top_p', [-0.1, 0.0, 1.1, float('nan')])
def test_generate_raises_for_invalid_top_p(mock_model, mock_tokenizer, top_p):
    generator = Generator(mock_model, mock_tokenizer)

    with pytest.raises(ValueError, match='`top_p` must be'):
        generator.generate('prompt', top_p=top_p)


def test_generate_applies_top_p(mock_model, mock_tokenizer):
    mock_tokenizer.eos_token_id = None
    probabilities = torch.tensor([0.4, 0.3, 0.2, 0.1])
    mock_model.return_value.logits = probabilities.log().view(1, 1, -1)
    torch.manual_seed(0)
    generator = Generator(mock_model, mock_tokenizer)

    generator.generate('prompt', max_new_tokens=50, top_p=0.3)

    generated_ids = mock_tokenizer.decode.call_args[0][0]
    assert generated_ids.tolist() == [0] * 50


def make_byte_tokenizer(decoder, byte_tokens, words):
    """Builds a tokenizer with 256 byte tokens, some words and one special."""
    vocab = {token: i for i, token in enumerate([*byte_tokens, *words])}
    tokenizer = Tokenizer(models.BPE(vocab, []))
    tokenizer.decoder = decoder
    fast = PreTrainedTokenizerFast(tokenizer_object=tokenizer)
    fast.add_special_tokens({'additional_special_tokens': ['<special>']})
    return fast


def byte_level_tokenizer():
    """Imitates GPT-2 and Qwen, which map every byte to a character."""
    printable = [*range(33, 127), *range(161, 173), *range(174, 256)]
    others = [b for b in range(256) if b not in printable]
    characters = {b: chr(b) for b in printable}
    characters.update({b: chr(256 + i) for i, b in enumerate(others)})
    return make_byte_tokenizer(decoders.ByteLevel(),
                               [characters[b] for b in range(256)],
                               ['User', '\u0120User', 'er:'])


def byte_fallback_tokenizer():
    """Imitates Llama, which drops the first space of a decoded text."""
    decoder = decoders.Sequence([
        decoders.Replace('\u2581', ' '),
        decoders.ByteFallback(),
        decoders.Fuse(),
        decoders.Strip(' ', 1, 0),
    ])
    return make_byte_tokenizer(decoder, [f'<0x{b:02X}>' for b in range(256)],
                               ['User', '\u2581User', 'er:'])


WORD, SPACE_WORD, SUFFIX, SPECIAL = range(256, 260)


def scripted_session(mock_model, tokenizer, token_ids, stop_sequences,
                     **kwargs):
    """Creates a session in which the model generates the given tokens."""
    mock_model.side_effect = [
        MagicMock(logits=torch.eye(260)[token_id].view(1, 1, -1))
        for token_id in token_ids
    ]
    session_tokenizer = MagicMock(eos_token_id=None, bos_token=None)
    session_tokenizer.encode.side_effect = tokenizer.encode
    session_tokenizer.decode.side_effect = tokenizer.decode
    session_tokenizer.return_value.to.return_value.input_ids = torch.tensor(
        [[WORD]])
    return GenerationSession(mock_model,
                             session_tokenizer,
                             prompt='hi',
                             top_k=1,
                             max_new_tokens=len(token_ids),
                             stop_sequences=stop_sequences,
                             **kwargs)


@pytest.mark.parametrize('make_tokenizer',
                         [byte_level_tokenizer, byte_fallback_tokenizer])
@pytest.mark.parametrize('stop_sequences, token_ids', [
    (['User:'], [WORD, SPACE_WORD, *b':']),
    ([' User:'], [SPACE_WORD, SPACE_WORD, *b':']),
    ([':', 'a much longer stop sequence'], [WORD, SUFFIX]),
    (['User:'], [WORD, *[SPECIAL] * 20, *b':']),
    (['\U0001f600'], list('\U0001f600'.encode())),
    (['\u00e9\U0001f600!'], list('\u00e9\U0001f600!'.encode())),
    ([''], [WORD]),
    (['missing'], [WORD, SUFFIX, SPECIAL, *'\u00e9'.encode()]),
])
@pytest.mark.parametrize(
    'prefix',
    [[], [WORD] * 50, list('\U0001f600'.encode()) * 20])
def test_stop_sequences_match_full_decoding(mock_model, make_tokenizer,
                                            stop_sequences, token_ids, prefix):
    tokenizer = make_tokenizer()
    generated = prefix + token_ids + [WORD]
    session = scripted_session(mock_model, tokenizer, generated, stop_sequences)

    n_steps = 0
    while not session.done:
        session.step()
        n_steps += 1

    texts = (tokenizer.decode(generated[:end], skip_special_tokens=True)
             for end in range(1, len(generated)))
    expected = next((i for i, text in enumerate(texts, 1) if any(
        text.endswith(s) for s in stop_sequences)), len(generated))
    assert n_steps == expected


def test_stop_sequences_decode_only_the_end(mock_model):
    generated = [WORD] * 200
    session = scripted_session(mock_model, byte_level_tokenizer(), generated,
                               ['User:'])

    for _ in generated:
        session.step()

    decoded_lengths = [
        len(call.args[0]) for call in session.tokenizer.decode.call_args_list
    ]
    assert max(decoded_lengths) <= 10


def thinking_session(mock_model, token_ids, **kwargs):
    """Creates a session whose thinking ends with a token that decoding drops,
    like that of Gemma 4.
    """
    return scripted_session(mock_model,
                            byte_level_tokenizer(),
                            token_ids,
                            stop_sequences=['User'],
                            think_end_token='<special>',
                            **kwargs)


def test_stop_sequences_only_apply_after_thinking(mock_model):
    session = thinking_session(mock_model,
                               [WORD, *b'a', SPECIAL, *b' b', WORD, *b'c'])

    while not session.done:
        session.step()

    assert session.generated_token_count == 6
    assert session.get_decoded_text() == 'bUser'


def test_text_is_empty_while_thinking(mock_model):
    session = thinking_session(mock_model, [WORD, *b'abc'])

    while not session.done:
        session.step()

    assert session.get_decoded_text() == ''


def test_backtracking_into_thinking_continues_thinking(mock_model):
    session = thinking_session(mock_model,
                               [*b'a', SPECIAL, *b'b', WORD, SPECIAL, *b'c'])
    for _ in range(3):
        session.step()
    assert session.get_decoded_text() == 'b'

    session.backtrack(2)
    session.step()
    assert session.get_decoded_text() == ''
    assert not session.done

    session.step()
    session.step()
    assert session.get_decoded_text() == 'c'


def test_backtracking_after_thinking_keeps_answer(mock_model):
    session = thinking_session(mock_model,
                               [*b'a', SPECIAL, *b'b', *b'c', *b'd'])
    for _ in range(4):
        session.step()

    session.backtrack(2)
    session.step()

    assert session.get_decoded_text() == 'd'


def test_result_contains_thinking(mock_model):
    session = thinking_session(mock_model,
                               [*b'a', *b'x', SPECIAL, *b' b', WORD])
    session.step()
    session.step()
    session.backtrack(1)
    while not session.done:
        session.step()

    assert session.get_result() == GenerationResult(
        text='bUser',
        full_text='a<special> bUser',
        n_tokens=5,
        reached_limit=False,
        n_backtracks=1)


def test_ignored_backtracks_are_not_counted(mock_model):
    session = scripted_session(mock_model,
                               byte_level_tokenizer(), [*b'abc'],
                               stop_sequences=[],
                               max_backtracks_per_position=1)
    session.backtrack(1)
    for _ in range(2):
        session.step()
        session.backtrack(1)

    assert session.get_result().n_backtracks == 1


@pytest.mark.parametrize('token_ids, reached_limit', [
    ([*b'ab'], True),
    ([*b'a', SUFFIX], False),
    ([*b'a', WORD], False),
])
def test_result_shows_whether_text_was_cut_off(mock_model, token_ids,
                                               reached_limit):
    # All texts are as long as the limit, but the last two end there anyway.
    mock_model.generation_config.eos_token_id = SUFFIX
    session = scripted_session(mock_model,
                               byte_level_tokenizer(),
                               token_ids,
                               stop_sequences=['User'])
    while not session.done:
        session.step()

    assert session.get_result().reached_limit is reached_limit


def test_raises_when_thinking_does_not_end_with_single_token(mock_model):
    with pytest.raises(ValueError, match='`think_end_token` must be a single'):
        scripted_session(mock_model,
                         byte_level_tokenizer(), [WORD],
                         stop_sequences=[],
                         think_end_token='User:')


@pytest.mark.parametrize('bos_token, prompt, adds_special_tokens', [
    ('<bos>', '<bos>Hello', False),
    ('<bos>', 'Hello', True),
    (None, 'Hello', True),
])
def test_prompt_gets_only_one_bos_token(mock_model, mock_tokenizer, bos_token,
                                        prompt, adds_special_tokens):
    mock_tokenizer.bos_token = bos_token

    GenerationSession(mock_model, mock_tokenizer, prompt=prompt)

    mock_tokenizer.assert_called_once_with(
        prompt, add_special_tokens=adds_special_tokens, return_tensors='pt')


def test_step_result_contains_position_of_generated_token(
        mock_model, mock_tokenizer):
    mock_tokenizer.eos_token_id = None
    logits = torch.tensor([0.1, 0.4, 0.2, 0.3]).log()
    mock_model.return_value.logits = logits.view(1, 1, -1)
    session = GenerationSession(mock_model, mock_tokenizer, 'prompt', seed=0)
    by_probability = [1, 3, 2, 0]

    results = [session.step() for _ in range(30)]

    assert {result.token_id for result in results} == {0, 1, 2, 3}
    for result in results:
        assert by_probability[result.position] == result.token_id
