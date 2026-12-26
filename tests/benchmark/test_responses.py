# pylint: disable=missing-module-docstring
# pylint: disable=missing-function-docstring

import json

import pytest

from backtracking_llm.benchmark.responses import ResponseLog
from backtracking_llm.generation import GenerationResult

SETTINGS = {'model': 'a', 'operator_params': {'n': 1}}


def test_responses_can_be_read_again(tmp_path, make_result):
    path = tmp_path / 'new' / 'log.jsonl'
    log = ResponseLog(path, SETTINGS)
    assert log.get({'prompt': 'x'}) is None

    log.add({
        'prompt': 'x',
        'sample': 0
    }, make_result('line 1\nline 2 \u2028 \u00e9'))
    log.add({'prompt': 'x', 'sample': 1}, make_result(''))

    log = ResponseLog(path, SETTINGS)
    assert log.get({
        'sample': 0,
        'prompt': 'x'
    }) == 'line 1\nline 2 \u2028 \u00e9'
    assert log.get({'prompt': 'x', 'sample': 1}) == ''
    assert log.get({'prompt': 'x', 'sample': 2}) is None


@pytest.mark.parametrize('n_lost_bytes', [1, 12])
def test_partly_written_line_is_removed(tmp_path, make_result, n_lost_bytes):
    path = tmp_path / 'log.jsonl'
    log = ResponseLog(path, SETTINGS)
    log.add({'prompt': 'x'}, make_result('first'))
    log.add({'prompt': 'y'}, make_result('second'))
    path.write_bytes(path.read_bytes()[:-n_lost_bytes])

    log = ResponseLog(path, SETTINGS)
    assert log.get({'prompt': 'x'}) == 'first'
    assert log.get({'prompt': 'y'}) is None
    log.add({'prompt': 'y'}, make_result('again'))

    assert ResponseLog(path, SETTINGS).get({'prompt': 'y'}) == 'again'


def test_file_with_partly_written_settings_starts_again(tmp_path, make_result):
    path = tmp_path / 'log.jsonl'
    path.write_text('{"mod', encoding='utf-8')

    ResponseLog(path, SETTINGS).add({'prompt': 'x'}, make_result('first'))

    assert ResponseLog(path, SETTINGS).get({'prompt': 'x'}) == 'first'


def test_unfinished_thinking_is_saved(tmp_path):
    path = tmp_path / 'log.jsonl'
    log = ResponseLog(path, SETTINGS)

    log.add({'prompt': 'x'}, GenerationResult('', '<think>Wait', 2, True, 3))

    assert json.loads(path.read_text(encoding='utf-8').splitlines()[1]) == {
        'request': {
            'prompt': 'x'
        },
        'response': '',
        'full_text': '<think>Wait',
        'n_tokens': 2,
        'reached_limit': True,
        'n_backtracks': 3
    }
    assert log.get({'prompt': 'x'}) == ''


def test_raises_for_file_with_other_settings(tmp_path):
    path = tmp_path / 'log.jsonl'
    ResponseLog(path, SETTINGS)

    with pytest.raises(ValueError, match='created with other settings'):
        ResponseLog(path, {**SETTINGS, 'operator_params': {'n': 2}})
