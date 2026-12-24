# pylint: disable=missing-module-docstring

import dataclasses
from unittest.mock import MagicMock, patch

import datasets
import pytest

from backtracking_llm.benchmark.config import EvaluationConfig, GenerationConfig
from backtracking_llm.benchmark.evaluator import Evaluator
from backtracking_llm.decision import Never

# pylint: disable=protected-access
# pylint: disable=unused-argument


@patch('lm_eval.simple_evaluate')
class TestEvaluator:
    """Tests the Evaluator class."""

    def test_initialization(self, mock_simple_evaluate: MagicMock):
        eval_config = EvaluationConfig(tasks=['task1'])
        evaluator = Evaluator(eval_config)
        assert evaluator.config is eval_config

    def test_run_calls_simple_evaluate_correctly(
            self, mock_simple_evaluate: MagicMock, mock_generator: MagicMock):
        operator = Never()
        eval_config = EvaluationConfig(tasks=['gsm8k'], num_fewshot=5, limit=10)
        gen_config = GenerationConfig(max_new_tokens=50,
                                      temperature=0.7,
                                      top_k=40)
        evaluator = Evaluator(eval_config)

        evaluator.run(mock_generator, gen_config, operator)

        mock_simple_evaluate.assert_called_once()
        _, call_kwargs = mock_simple_evaluate.call_args

        assert 'model' in call_kwargs
        model_instance = call_kwargs['model']
        assert model_instance._generator is mock_generator
        assert model_instance._operator is operator

        assert call_kwargs['tasks'] == ['gsm8k']
        assert call_kwargs['num_fewshot'] == 5
        assert call_kwargs['limit'] == 10

    def test_extract_primary_score_finds_metric(
            self, mock_simple_evaluate: MagicMock):
        results = {
            'results': {
                'task1': {
                    'acc,none': 0.5,
                    'some_other_metric': 0.9
                }
            }
        }
        score = Evaluator.extract_primary_score(results, 'task1')
        assert score == 0.5

    def test_extract_primary_score_finds_normalized_metric(
            self, mock_simple_evaluate: MagicMock):
        results = {
            'results': {
                'task1': {
                    'acc,none': 0.5,
                    'acc_norm,none': 0.45
                }
            }
        }
        score = Evaluator.extract_primary_score(results, 'task1')
        assert score == 0.45

    def test_extract_primary_score_finds_mmlu_pro_metric(
            self, mock_simple_evaluate: MagicMock):
        results = {
            'results': {
                'mmlu_pro': {
                    'alias': 'mmlu_pro',
                    'exact_match,custom-extract': 0.6
                }
            }
        }
        assert Evaluator.extract_primary_score(results, 'mmlu_pro') == 0.6

    def test_extract_primary_score_raises_error_on_missing_task(
            self, mock_simple_evaluate: MagicMock):
        results = {'results': {'other_task': {}}}
        with pytest.raises(ValueError, match="'task1' not found"):
            Evaluator.extract_primary_score(results, 'task1')

    def test_extract_primary_score_raises_error_on_missing_metric(
            self, mock_simple_evaluate: MagicMock):
        results = {'results': {'task1': {'non_standard_metric': 0.1}}}
        with pytest.raises(KeyError, match='No standard primary metric'):
            Evaluator.extract_primary_score(results, 'task1')

    def test_run_handles_none_result_from_lm_eval(
            self, mock_simple_evaluate: MagicMock, mock_generator: MagicMock):
        mock_simple_evaluate.return_value = None

        eval_config = EvaluationConfig(tasks=['task'])
        evaluator = Evaluator(eval_config)

        results = evaluator.run(mock_generator, GenerationConfig())

        assert results == {}
        mock_simple_evaluate.assert_called_once()


def arithmetic_task():
    """Builds an lm-eval task that needs no download and asks for greedy
    decoding, like the real AIME and MMLU-Pro tasks.
    """

    def load(**_):
        return {
            'test':
                datasets.Dataset.from_list([{
                    'question': '1 + 1 =',
                    'answer': '2'
                }, {
                    'question': '1 + 2 =',
                    'answer': '3'
                }])
        }

    return {
        'task': 'arithmetic',
        'custom_dataset': load,
        'output_type': 'generate_until',
        'test_split': 'test',
        'doc_to_text': '{{question}}',
        'doc_to_target': '{{answer}}',
        'generation_kwargs': {
            'until': ['Question:'],
            'do_sample': False,
            'temperature': 0.0,
            'max_gen_toks': 2048
        },
        'metric_list': [{
            'metric': 'exact_match'
        }]
    }


@pytest.mark.parametrize('gen_config', [
    GenerationConfig(max_new_tokens=50,
                     temperature=0.7,
                     top_k=40,
                     backtrack_every_n=3,
                     top_p=0.9,
                     max_backtracks_per_position=2),
    GenerationConfig(temperature=0.0),
])
def test_every_generation_setting_reaches_generator(mock_generator: MagicMock,
                                                    gen_config):
    mock_generator.generate.return_value = '2'
    operator = Never()

    results = Evaluator(EvaluationConfig(tasks=[arithmetic_task()])).run(
        mock_generator, gen_config, operator)

    assert results['results']['arithmetic']['exact_match,none'] == 0.5
    assert mock_generator.generate.call_count == 2
    for call in mock_generator.generate.call_args_list:
        settings = dict(call.kwargs)
        assert settings.pop('prompt') in ('1 + 1 =', '1 + 2 =')
        assert settings.pop('operator') is operator
        assert settings.pop('stop_sequences') == ['Question:']
        assert settings.pop('think_end_token') is None
        assert settings == dataclasses.asdict(gen_config)


def test_chat_template_and_thinking_are_applied(mock_generator: MagicMock):
    mock_generator.generate.return_value = '2'

    def apply_chat_template(messages, enable_thinking, **_):
        question = messages[-1]['content']
        return f'<user>{question}<thinking={enable_thinking}>'

    mock_generator.tokenizer.apply_chat_template.side_effect = (
        apply_chat_template)
    mock_generator.tokenizer.chat_template = 'template'
    mock_generator.tokenizer.name_or_path = 'tokenizer'
    eval_config = EvaluationConfig(tasks=[arithmetic_task()],
                                   apply_chat_template=True,
                                   enable_thinking=True,
                                   think_end_token='</think>')

    Evaluator(eval_config).run(mock_generator, GenerationConfig())

    calls = [call.kwargs for call in mock_generator.generate.call_args_list]
    assert [call['prompt'] for call in calls] == [
        '<user>1 + 1 =<thinking=True>', '<user>1 + 2 =<thinking=True>'
    ]
    assert all(call['think_end_token'] == '</think>' for call in calls)
