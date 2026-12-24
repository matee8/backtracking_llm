# pylint: disable=missing-module-docstring

from unittest.mock import MagicMock, call

import pytest
from lm_eval.api.instance import Instance

from backtracking_llm.benchmark.model import BacktrackingLM
from backtracking_llm.decision import Never

# pylint: disable=redefined-outer-name
# pylint: disable=protected-access
# pylint: disable=missing-function-docstring


def make_request(prompt, gen_kwargs):
    return Instance(request_type='generate_until',
                    doc={},
                    arguments=(prompt, gen_kwargs),
                    idx=0)


class TestBacktrackingLM:
    """Tests the BacktrackingLM class."""

    def test_initialization(self, mock_generator: MagicMock):
        operator = Never()
        model = BacktrackingLM(generator=mock_generator, operator=operator)

        assert model._generator is mock_generator
        assert model._operator is operator
        assert model.model is mock_generator.model
        assert model.tokenizer is mock_generator.tokenizer

    def test_generate_until_passes_request_settings(self,
                                                    mock_generator: MagicMock):
        operator = Never()
        model = BacktrackingLM(generator=mock_generator, operator=operator)

        results = model.generate_until([
            make_request(
                'prompt1', {
                    'until': ['stop1'],
                    'max_gen_toks': 100,
                    'temperature': 0.7,
                    'top_p': 0.9
                }),
            make_request('prompt2', {
                'until': None,
                'max_gen_toks': 50,
                'do_sample': False
            })
        ])

        assert results == [' a generated response.', ' a generated response.']
        assert mock_generator.generate.call_args_list == [
            call(prompt='prompt1',
                 operator=operator,
                 max_new_tokens=100,
                 stop_sequences=['stop1'],
                 think_end_token=None,
                 temperature=0.7,
                 top_p=0.9),
            call(prompt='prompt2',
                 operator=operator,
                 max_new_tokens=50,
                 stop_sequences=[],
                 think_end_token=None,
                 temperature=0.0)
        ]

    def test_generate_until_accepts_single_stop_string(
            self, mock_generator: MagicMock):
        model = BacktrackingLM(generator=mock_generator)

        model.generate_until([make_request('prompt', {'until': 'Question:'})])

        assert mock_generator.generate.call_args.kwargs['stop_sequences'] == [
            'Question:'
        ]

    def test_generate_until_removes_stop_sequence(self,
                                                  mock_generator: MagicMock):
        mock_generator.generate.return_value = 'The answer is 2. Question:'
        model = BacktrackingLM(generator=mock_generator)

        results = model.generate_until(
            [make_request('prompt', {'until': 'Question:'})])

        assert results == ['The answer is 2. ']

    @pytest.mark.parametrize('enable_thinking, expected', [(True, '</think>'),
                                                           (False, None)])
    def test_generate_until_looks_for_thinking_only_when_enabled(
            self, mock_generator: MagicMock, enable_thinking, expected):
        model = BacktrackingLM(generator=mock_generator,
                               enable_thinking=enable_thinking,
                               think_end_token='</think>')

        model.generate_until([make_request('prompt', {'until': []})])

        think_end_token = mock_generator.generate.call_args.kwargs[
            'think_end_token']
        assert think_end_token == expected

    @pytest.mark.parametrize('method',
                             ['loglikelihood', 'loglikelihood_rolling'])
    def test_rejects_tasks_without_generation(self, mock_generator: MagicMock,
                                              method):
        model = BacktrackingLM(generator=mock_generator)

        with pytest.raises(NotImplementedError, match='do not generate text'):
            getattr(model, method)([])

    def test_generate_until_with_no_requests(self, mock_generator: MagicMock):
        model = BacktrackingLM(generator=mock_generator)
        results = model.generate_until([])
        assert not results
        mock_generator.generate.assert_not_called()

    def test_generate_until_does_not_hide_generation_errors(
            self, mock_generator: MagicMock):
        mock_generator.generate.side_effect = RuntimeError('out of memory')
        model = BacktrackingLM(generator=mock_generator)

        with pytest.raises(RuntimeError, match='out of memory'):
            model.generate_until([make_request('prompt', {'until': None})])
