"""Checks answers of tiny models on the CPU, with and without mistakes."""

import importlib
import json
import pathlib
import re

import pytest
import torch
from tokenizers import Tokenizer, decoders, models, pre_tokenizers
from transformers import (AutoModelForCausalLM, LlamaConfig,
                          PreTrainedTokenizerFast, Qwen3_5TextConfig)

from backtracking_llm.benchmark.responses import ResponseLog
from backtracking_llm.generation import Generator

SCRIPTS = pathlib.Path(__file__).parents[2] / 'scripts'
PATH = pathlib.Path('answers.jsonl')
# Printable ASCII characters, so that every answer can be tokenized again.
CHARACTERS = [chr(i) for i in range(ord('!'), ord('~') + 1)]
SETTINGS = {
    'max_new_tokens': 200,
    'temperature': 1.0,
    'top_k': 20,
    'top_p': 0.95,
    'max_backtracks_per_position': 5
}
COMMON = {
    'vocab_size': len(CHARACTERS) + 1,
    'hidden_size': 32,
    'intermediate_size': 32,
    'num_attention_heads': 2,
    'num_key_value_heads': 1,
    'head_dim': 16,
    'num_hidden_layers': 2,
    'max_position_embeddings': 512,
    'bos_token_id': None,
    'eos_token_id': len(CHARACTERS),
    'pad_token_id': None,
    'initializer_range': 0.8,
}
CONFIGS = {
    'full':
        lambda: LlamaConfig(**COMMON),
    'recurrent':
        lambda: Qwen3_5TextConfig(**COMMON,
                                  layer_types=
                                  ['linear_attention', 'full_attention'],
                                  linear_num_key_heads=2,
                                  linear_num_value_heads=2,
                                  linear_key_head_dim=8,
                                  linear_value_head_dim=8),
}


class RemoveThree:
    """Removes three tokens if the probability of the last one is in a range."""

    def __init__(self, low, high):
        self._low = low
        self._high = high

    def __repr__(self):
        return f'RemoveThree({self._low}, {self._high})'

    def reset(self):
        pass

    def __call__(self, logits, probabilities, position, token):
        is_in_range = self._low <= probabilities[position] <= self._high
        return 3 if is_in_range else 0

    def backtrack(self, n_tokens):
        pass


def save_model(path, layers, seed):
    tokenizer = Tokenizer(
        models.BPE({
            character: i for i, character in enumerate(CHARACTERS)
        }, []))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    PreTrainedTokenizerFast(tokenizer_object=tokenizer,
                            eos_token='<eos>').save_pretrained(path)
    torch.manual_seed(seed)
    AutoModelForCausalLM.from_config(CONFIGS[layers]()).save_pretrained(path)
    return str(path)


@pytest.fixture(scope='module', params=CONFIGS)
def model_path(request, tmp_path_factory):
    return save_model(tmp_path_factory.mktemp('model'), request.param, 0)


@pytest.fixture
def script(monkeypatch, model_path):
    monkeypatch.syspath_prepend(SCRIPTS)
    module = importlib.import_module('check_answers')
    monkeypatch.setattr(module.check_gpu, 'DEVICE', 'cpu')
    monkeypatch.setattr(
        module.check_gpu, 'MODELS', {
            'tiny': {
                'path': model_path,
                'model_kwargs': {}
            },
            'custom': {
                'path': model_path,
                'model_kwargs': {
                    'trust_remote_code': True
                }
            }
        })
    monkeypatch.setenv('USE_HUB_KERNELS', 'YES')
    monkeypatch.setenv('PYTORCH_CUDA_ALLOC_CONF', '')
    return module


@pytest.fixture
def run(monkeypatch, capsys, script):
    """Runs the script and returns its exit status and what it prints."""

    def run_script(*options, model='tiny'):
        monkeypatch.setattr('sys.argv',
                            ['check_answers.py', model,
                             str(PATH), *options])
        status = 0
        try:
            script.main()
        except SystemExit as e:
            status = e.code
        captured = capsys.readouterr()
        return status, captured.out + captured.err

    return run_script


def save_answers(model_path, operator=None, n_answers=24, **changes):
    """Generates answers, optionally with other settings than are saved."""
    prompts = [f'Question{n}:' for n in range(n_answers)]
    log = ResponseLog(PATH, {'operator': repr(operator)})
    for i, result in Generator.from_pretrained(model_path).stream_batch(
            prompts, 8, operator, range(n_answers), **{
                **SETTINGS,
                **changes
            }):
        log.add({'prompt': prompts[i], 'settings': SETTINGS}, result)


def edit_answers(edit):
    """Changes the saved answers with a function."""
    settings, *entries = map(json.loads,
                             PATH.read_text(encoding='utf-8').splitlines())
    for number, entry in enumerate(entries):
        edit(number, entry)
    PATH.write_text(''.join(
        json.dumps(line) + '\n' for line in [settings, *entries]),
                    encoding='utf-8')


def get_z_score(output):
    return float(re.search(r'z-score (-?[\d.]+)', output).group(1))


def test_correct_answers_pass(run, model_path):
    save_answers(model_path)
    texts = PATH.read_text(encoding='utf-8')

    status, output = run()

    assert status == 0, output
    assert '24 checked, 0 skipped' in output
    assert ' 0 impossible' in output
    assert abs(get_z_score(output)) < 3
    # The sample has both kinds of endings.
    assert '<eos>' in texts and '"reached_limit": true' in texts


def test_operators_may_change_how_likely_tokens_are(run, model_path):
    save_answers(model_path, RemoveThree(0.0, 0.2), n_answers=16)

    status, output = run()

    assert status == 0, output
    assert ' 0 impossible' in output
    assert abs(get_z_score(output)) > 4
    assert 'not judged' in output


def test_backtracks_widen_the_limits(run, model_path):
    # Banning the likely tokens leaves those that are normally impossible.
    save_answers(model_path, RemoveThree(0.1, 1.0), n_answers=8)
    assert run()[0] == 0

    # Older files do not count backtracks, but have the name of the operator.
    edit_answers(lambda _, entry: entry.pop('n_backtracks'))
    assert run()[0] == 0

    edit_answers(lambda _, entry: entry.update(n_backtracks=0))
    status, output = run()

    assert status == 1
    assert ' 0 impossible' not in output


@pytest.mark.parametrize('saved, expected_status', [(1.5, 0), (0.0, 1)])
def test_answers_must_match_the_saved_presence_penalty(run, model_path, saved,
                                                       expected_status):
    save_answers(model_path, presence_penalty=1.5)
    edit_answers(lambda _, entry: entry['request']['settings'].update(
        presence_penalty=saved))

    status, output = run()

    assert status == expected_status, output
    assert (abs(get_z_score(output)) > 4) == (expected_status == 1)


@pytest.mark.parametrize('temperature', [0.8, 1.25])
def test_other_temperature_fails(run, model_path, temperature):
    save_answers(model_path, temperature=temperature)

    status, output = run()

    assert status == 1
    assert abs(get_z_score(output)) > 6
    assert 'FAILED: ' in output
    assert 'z-score beyond 4.0 and more than 0.02 per token' in output


def test_tiny_difference_per_token_passes(monkeypatch, run, script, model_path):
    # Every z-score is too large, as if there were many more tokens. With so few
    # tokens, chance alone gives differences above the normal limit.
    monkeypatch.setattr(script, 'MAX_Z_SCORE', 0.0)
    monkeypatch.setattr(script, 'MAX_DIFFERENCE', 0.1)
    save_answers(model_path)

    status, output = run()

    assert status == 0, output
    assert 'allowed because it is at most 0.1 per token' in output


@pytest.mark.parametrize(
    'n_tokens, n_impossible, z_score, difference, n_problems', [
        (1_000_000, 0, -9.0, -0.019, 0),
        (1_000_000, 0, -9.0, -0.021, 1),
        (1_000_000, 0, 9.0, 0.021, 1),
        (100, 0, 3.9, 0.3, 0),
        (100_000, 1, 0.0, 0.0, 0),
        (100_000, 2, 0.0, 0.0, 1),
        (100_001, 2, 0.0, 0.0, 0),
        (100_001, 3, 0.0, 0.0, 1),
        (100, 2, 9.0, 0.3, 2),
    ])
def test_limits(script, n_tokens, n_impossible, z_score, difference,
                n_problems):
    assert len(script.find_problems(n_tokens, n_impossible, z_score,
                                    difference)) == n_problems


def test_other_model_fails(run, tmp_path):
    other_path = save_model(tmp_path / 'other', 'full', seed=1)
    save_answers(other_path)

    status, output = run()

    assert status == 1
    assert ' 0 impossible' not in output
    assert get_z_score(output) < -6


@pytest.mark.parametrize('changed, expected_status', [([2], 0), ([1, 2], 1)])
def test_one_impossible_token_is_allowed_but_printed(run, model_path, changed,
                                                     expected_status):
    save_answers(model_path, n_answers=4)
    generator = Generator.from_pretrained(model_path)

    def replace_last_token(number, entry):
        if number not in changed:
            return
        # Only the last token changes, so all others stay possible.
        text = entry['full_text'].removesuffix('<eos>')[:50]
        context = generator.tokenizer(entry['request']['prompt'] + text,
                                      return_tensors='pt').input_ids
        with torch.inference_mode():
            logits = generator.model(context, use_cache=False).logits[0, -1]
        entry['full_text'] = text + CHARACTERS[int(logits[:-1].argmin())]
        entry['n_tokens'] = len(entry['full_text'])

    edit_answers(replace_last_token)

    status, output = run()

    assert status == expected_status, output
    assert f', {len(changed)} impossible' in output
    # Line 1 has the settings of the run.
    lines = PATH.read_text(encoding='utf-8').splitlines()
    lengths = {
        n + 2: len(json.loads(lines[n + 1])['full_text']) for n in changed
    }
    assert any(f'worst: line {line}, token {length} of {length} ' in output
               for line, length in lengths.items())
    assert ('FAILED: more than 1 impossible' in output) == (status == 1)


def test_answers_with_unknown_tokens_are_skipped(run, model_path):
    save_answers(model_path, n_answers=4)

    def lose_tokens(number, entry):
        if number == 0:
            entry['n_tokens'] += 1
        if number == 1:
            entry['full_text'] = '\ufffd' + entry['full_text'][1:]

    edit_answers(lose_tokens)

    status, output = run()

    assert status == 0, output
    assert '2 checked, 2 skipped' in output


def test_fails_if_every_answer_is_skipped(run, model_path):
    save_answers(model_path, n_answers=2)
    edit_answers(lambda _, entry: entry.update(n_tokens=1000))

    status, output = run()

    assert status == 1
    assert 'nothing was checked' in output


def test_limit_does_not_take_the_first_answers(script, model_path):
    save_answers(model_path, n_answers=12, max_new_tokens=5)

    _, answers, n_total = script.read_answers(PATH, 4)

    lines = [answer.line for answer in answers]
    assert n_total == 12
    assert len(lines) == 4
    assert lines != [2, 3, 4, 5]
    assert lines == [a.line for a in script.read_answers(PATH, 4)[1]]


def test_unfinished_last_line_is_ignored(script, model_path):
    save_answers(model_path, n_answers=2, max_new_tokens=5)
    with open(PATH, 'a', encoding='utf-8') as f:
        f.write('{"request": ')

    assert script.read_answers(PATH, 50)[2] == 2


def test_chunks_give_the_logits_of_the_model(monkeypatch, script, model_path):
    monkeypatch.setattr(script, 'CHUNK_SIZE', 7)
    model = AutoModelForCausalLM.from_pretrained(model_path)
    prompt_ids, text_ids = torch.arange(5), torch.arange(10, 40)

    with torch.inference_mode():
        chunks = list(script.compute_logits(model, prompt_ids, text_ids))
        expected = model(torch.cat([prompt_ids, text_ids])[None],
                         use_cache=False).logits[0, 4:-1]

    assert [len(chunk) for chunk in chunks] == [7, 7, 7, 7, 2]
    torch.testing.assert_close(torch.cat(chunks), expected)


def test_top_p_limit_moves_with_banned_tokens(script):
    # Clearly separate logits, so that the margin for rounding has no effect.
    logits = torch.tensor([[12.0, 8.0, 4.0, 0.0, -4.0]]).expand(5, -1)
    settings = {'temperature': 1.0, 'top_k': 2, 'top_p': 0.95}

    def get_impossible(max_banned):
        return script.check_tokens(logits, torch.arange(5), settings,
                                   max_banned).is_impossible.tolist()

    # The first remaining token has a probability of 0.98.
    assert get_impossible(0) == [False, True, True, True, True]
    assert get_impossible(1) == [False, False, True, True, True]
    assert get_impossible(2) == [False, False, False, True, True]


def test_temperature_of_zero_is_rejected(run, model_path):
    save_answers(model_path, n_answers=1, max_new_tokens=5)
    edit_answers(
        lambda _, entry: entry['request']['settings'].update(temperature=0.0))

    status, output = run()

    assert status == 2
    assert 'temperature of 0' in output


def test_model_with_custom_code_is_rejected(run):
    status, output = run(model='custom')

    assert status == 2
    assert 'custom is not supported' in output
