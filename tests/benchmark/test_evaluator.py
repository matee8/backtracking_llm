# pylint: disable=missing-module-docstring

import dataclasses
from unittest.mock import MagicMock

import pytest

from backtracking_llm.benchmark.config import EvaluationConfig, GenerationConfig
from backtracking_llm.benchmark.evaluator import Evaluator
from backtracking_llm.decision import Never


class TestExtractPrimaryScore:
    """Tests `Evaluator.extract_primary_score`."""

    def test_finds_metric(self):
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

    def test_finds_normalized_metric(self):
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

    def test_finds_mmlu_pro_metric(self):
        results = {
            'results': {
                'mmlu_pro': {
                    'alias': 'mmlu_pro',
                    'exact_match,custom-extract': 0.6
                }
            }
        }
        assert Evaluator.extract_primary_score(results, 'mmlu_pro') == 0.6

    def test_raises_error_on_missing_task(self):
        results = {'results': {'other_task': {}}}
        with pytest.raises(ValueError, match="'task1' not found"):
            Evaluator.extract_primary_score(results, 'task1')

    def test_raises_error_on_missing_metric(self):
        results = {'results': {'task1': {'non_standard_metric': 0.1}}}
        with pytest.raises(KeyError, match='No standard primary metric'):
            Evaluator.extract_primary_score(results, 'task1')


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
                                                    arithmetic_task,
                                                    gen_config):
    operator = Never()

    results = Evaluator(
        EvaluationConfig(tasks=[arithmetic_task], batch_size=8,
                         seed=3)).run(mock_generator, gen_config, operator)

    mock_generator.stream_batch.assert_called_once()
    settings = dict(mock_generator.stream_batch.call_args.kwargs)
    assert len(set(settings.pop('seeds'))) == 4
    assert settings.pop('operator') is operator
    assert settings.pop('batch_size') == 8
    assert settings.pop('stop_sequences') == ['Question:']
    assert settings.pop('think_end_token') is None
    assert settings == dataclasses.asdict(gen_config)
    assert results['config']['batch_size'] == 8
    assert results['config']['torch_seed'] == 3


def test_limit_and_few_shot_examples_are_applied(mock_generator: MagicMock,
                                                 arithmetic_task):
    eval_config = EvaluationConfig(tasks=[arithmetic_task],
                                   num_fewshot=1,
                                   limit=2)

    Evaluator(eval_config).run(mock_generator, GenerationConfig())

    prompts = mock_generator.stream_batch.call_args.args[0]
    assert len(prompts) == 2
    for prompt, question in zip(prompts, ('1 + 1 =', '1 + 2 =')):
        assert prompt.endswith(question)
        assert prompt.count('=') == 2


def test_only_selected_questions_are_used(mock_generator: MagicMock,
                                          arithmetic_task):
    eval_config = EvaluationConfig(tasks=[arithmetic_task],
                                   samples={'arithmetic': [3, 1]})

    results = Evaluator(eval_config).run(mock_generator, GenerationConfig())

    prompts = mock_generator.stream_batch.call_args.args[0]
    assert prompts == ['1 + 2 =', '1 + 4 =']
    assert [(sample['doc_id'], sample['doc']['question'])
            for sample in results['samples']['arithmetic']] == [(1, '1 + 2 ='),
                                                                (3, '1 + 4 =')]


def test_task_without_selected_questions_raises(mock_generator: MagicMock,
                                                arithmetic_task):
    eval_config = EvaluationConfig(tasks=[arithmetic_task],
                                   samples={'arithmetics': [1]})

    with pytest.raises(ValueError, match="`samples` .* 'arithmetic'"):
        Evaluator(eval_config).run(mock_generator, GenerationConfig())

    mock_generator.stream_batch.assert_not_called()


def test_chat_template_and_thinking_are_applied(mock_generator: MagicMock,
                                                arithmetic_task):

    def apply_chat_template(messages, enable_thinking, **_):
        question = messages[-1]['content']
        return f'<user>{question}<thinking={enable_thinking}>'

    mock_generator.tokenizer.apply_chat_template.side_effect = (
        apply_chat_template)
    mock_generator.tokenizer.chat_template = 'template'
    mock_generator.tokenizer.name_or_path = 'tokenizer'
    eval_config = EvaluationConfig(tasks=[arithmetic_task],
                                   apply_chat_template=True,
                                   enable_thinking=True,
                                   think_end_token='</think>')

    Evaluator(eval_config).run(mock_generator, GenerationConfig())

    prompts = mock_generator.stream_batch.call_args.args[0]
    settings = mock_generator.stream_batch.call_args.kwargs
    assert prompts == [
        f'<user>{question}<thinking=True>' for question in ('1 + 1 =',
                                                            '1 + 2 =',
                                                            '1 + 3 =',
                                                            '1 + 4 =')
    ]
    assert settings['think_end_token'] == '</think>'
