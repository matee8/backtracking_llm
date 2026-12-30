import copy
import dataclasses
import functools
from pathlib import Path
from unittest.mock import MagicMock

import datasets
import lm_eval.evaluator
import pytest
from lm_eval.tasks import TaskManager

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
                     max_backtracks_per_position=2,
                     presence_penalty=1.5),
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
    # Answers that were saved before this setting existed must still be found.
    assert ('presence_penalty' in settings) == (gen_config.presence_penalty
                                                != 0)
    assert {
        'presence_penalty': 0.0,
        **settings
    } == dataclasses.asdict(gen_config)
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


@pytest.fixture
def chat_generator(mock_generator: MagicMock) -> MagicMock:
    """A generator whose tokenizer has a chat template."""

    def apply_chat_template(messages, enable_thinking=None, **_):
        question = messages[-1]['content']
        return f'<user>{question}<thinking={enable_thinking}>'

    mock_generator.tokenizer.apply_chat_template.side_effect = (
        apply_chat_template)
    mock_generator.tokenizer.chat_template = 'template'
    mock_generator.tokenizer.name_or_path = 'tokenizer'
    return mock_generator


def test_chat_template_and_thinking_are_applied(chat_generator: MagicMock,
                                                arithmetic_task):
    eval_config = EvaluationConfig(tasks=[arithmetic_task],
                                   apply_chat_template=True,
                                   enable_thinking=True,
                                   think_end_token='</think>')

    Evaluator(eval_config).run(chat_generator, GenerationConfig())

    prompts = chat_generator.stream_batch.call_args.args[0]
    settings = chat_generator.stream_batch.call_args.kwargs
    assert prompts == [
        f'<user>{question}<thinking=True>' for question in ('1 + 1 =',
                                                            '1 + 2 =',
                                                            '1 + 3 =',
                                                            '1 + 4 =')
    ]
    assert settings['think_end_token'] == '</think>'


@pytest.fixture
def registered_tasks(monkeypatch):
    """Lets lm-eval find its own AIME, MMLU-Pro and TriviaQA tasks."""
    directory = Path(lm_eval.tasks.__file__).parent
    monkeypatch.setattr(
        lm_eval.evaluator, 'TaskManager',
        functools.partial(
            TaskManager,
            include_defaults=False,
            include_path=[
                directory / name for name in ('aime', 'mmlu_pro', 'triviaqa')
            ]))


def test_question_separators_are_only_used_without_chat_template(
        chat_generator: MagicMock, make_result, arithmetic_task):
    answer = 'Question: what is 1 + 1? It is 2.'
    chat_generator.stream_batch.side_effect = lambda prompts, **_: (
        (i, make_result(answer)) for i in range(len(prompts)))

    # The chat run comes first, to check that it does not change the task.
    for apply_chat_template, stop_sequences, response in ((True, [], answer),
                                                          (False, ['Question:'],
                                                           '')):
        results = Evaluator(
            EvaluationConfig(tasks=[arithmetic_task],
                             apply_chat_template=apply_chat_template)).run(
                                 chat_generator, GenerationConfig())

        settings = chat_generator.stream_batch.call_args.kwargs
        assert settings['stop_sequences'] == stop_sequences
        assert [
            sample['filtered_resps']
            for sample in results['samples']['arithmetic']
        ] == [[response]] * 4


@pytest.mark.parametrize('until, stop_sequences', [
    (['\n', '.', ','], ['\n', '.', ',']),
    ('.', ['.']),
    (['Question:', '</s>', '.\n\n', '\n'], ['</s>', '.\n\n', '\n']),
    (['Q:', '\nQ:', 'Q', '问题：', '**Question**:', '**Question:**'], []),
    (['\n\n', '\n\n\n\n'], []),
    ([], []),
    (None, []),
])
def test_chat_template_keeps_stop_texts_of_short_answers(
        chat_generator: MagicMock, arithmetic_task, until, stop_sequences):
    arithmetic_task['generation_kwargs']['until'] = until

    Evaluator(
        EvaluationConfig(tasks=[arithmetic_task],
                         apply_chat_template=True)).run(chat_generator,
                                                        GenerationConfig())

    settings = chat_generator.stream_batch.call_args.kwargs
    assert settings['stop_sequences'] == stop_sequences


def test_task_without_stop_texts_gets_none_from_lm_eval(
        chat_generator: MagicMock, arithmetic_task):
    del arithmetic_task['generation_kwargs']['until']

    Evaluator(
        EvaluationConfig(tasks=[arithmetic_task],
                         apply_chat_template=True)).run(chat_generator,
                                                        GenerationConfig())

    settings = chat_generator.stream_batch.call_args.kwargs
    assert settings['stop_sequences'] == []


def test_stop_texts_are_chosen_for_each_task(chat_generator: MagicMock,
                                             arithmetic_task):
    short_task = copy.deepcopy(arithmetic_task)
    short_task['task'] = 'short'
    short_task['generation_kwargs']['until'] = ['\n']

    Evaluator(
        EvaluationConfig(tasks=[arithmetic_task, short_task],
                         apply_chat_template=True)).run(chat_generator,
                                                        GenerationConfig())

    calls = chat_generator.stream_batch.call_args_list
    assert [(len(call.args[0]), call.kwargs['stop_sequences']) for call in calls
           ] == [(4, []), (4, ['\n'])]


def test_thinking_ignores_all_stop_texts(chat_generator: MagicMock,
                                         arithmetic_task):
    # The answer follows an empty line, so `\n` would end it at once.
    arithmetic_task['generation_kwargs']['until'] = ['\n', '.']

    Evaluator(
        EvaluationConfig(tasks=[arithmetic_task],
                         apply_chat_template=True,
                         enable_thinking=True,
                         think_end_token='</think>')).run(
                             chat_generator, GenerationConfig())

    settings = chat_generator.stream_batch.call_args.kwargs
    assert settings['stop_sequences'] == []


@pytest.mark.usefixtures('registered_tasks')
def test_triviaqa_compares_only_the_short_answer_of_chat_models(
        monkeypatch, chat_generator: MagicMock, make_result):
    dataset = datasets.Dataset.from_list([{
        'question': 'What is the capital of France',
        'answer': {
            'aliases': ['Paris']
        }
    }])
    monkeypatch.setattr(
        datasets, 'load_dataset', lambda *_, **__: datasets.DatasetDict({
            'train': dataset,
            'validation': dataset
        }))
    chat_generator.stream_batch.side_effect = lambda *_, **__: enumerate(
        [make_result('Paris. It is the capital of France.')])

    results = Evaluator(
        EvaluationConfig(tasks=['triviaqa'],
                         apply_chat_template=True)).run(chat_generator,
                                                        GenerationConfig())

    scores = results['results']['triviaqa']
    assert scores['exact_match,remove_whitespace'] == 1


@pytest.mark.usefixtures('registered_tasks')
@pytest.mark.parametrize('apply_chat_template, score', [(True, 1), (False, 0)])
def test_stop_texts_of_tasks_in_a_group(monkeypatch, chat_generator: MagicMock,
                                        make_result, apply_chat_template,
                                        score):
    categories = ('biology', 'business', 'chemistry', 'computer science',
                  'economics', 'engineering', 'health', 'history', 'law',
                  'math', 'other', 'philosophy', 'physics', 'psychology')
    dataset = datasets.Dataset.from_list([{
        'question': 'Which one?',
        'options': ['this', 'that'],
        'answer': 'B',
        'category': category,
        'cot_content': "A: Let's think step by step. The answer is (B)."
    } for category in categories])
    monkeypatch.setattr(
        datasets, 'load_dataset', lambda *_, **__: datasets.DatasetDict({
            'test': dataset,
            'validation': dataset
        }))
    chat_generator.stream_batch.side_effect = lambda prompts, **_: (
        (i, make_result('Question: which one? The answer is (B).'))
        for i in range(len(prompts)))

    results = Evaluator(
        EvaluationConfig(tasks=['mmlu_pro'],
                         apply_chat_template=apply_chat_template)).run(
                             chat_generator, GenerationConfig())

    assert len(results['samples']) == len(categories)
    assert Evaluator.extract_primary_score(results, 'mmlu_pro') == score


@pytest.mark.usefixtures('registered_tasks')
@pytest.mark.parametrize('apply_chat_template, prompt', [
    (True, '<user>Find $\\frac{y}{2}$.\n\nPlease reason step by step, and put '
     'your final answer within \\boxed{}.<thinking=None>'),
    (False, 'Question: Find $\\frac{y}{2}$.\nAnswer:'),
])
@pytest.mark.parametrize(
    'task, dataset_path, split, problem_key, answer_key',
    [('aime24', 'Maxwell-Jia/AIME_2024', 'train', 'Problem', 'Answer'),
     ('aime25', 'math-ai/aime25', 'test', 'problem', 'answer')])
def test_aime_asks_only_chat_models_for_boxed_answer(
        monkeypatch, chat_generator: MagicMock, make_result, task, dataset_path,
        split, problem_key, answer_key, apply_chat_template, prompt):

    def load_dataset(path, **_):
        assert path == dataset_path
        return datasets.DatasetDict({
            split:
                datasets.Dataset.from_list([{
                    problem_key: 'Find $\\frac{y}{2}$.',
                    answer_key: '70'
                }] * 2)
        })

    monkeypatch.setattr(datasets, 'load_dataset', load_dataset)
    chat_generator.stream_batch.side_effect = lambda *_, **__: enumerate([
        make_result('So $x = 7$ or $70$.\n\n**Answer:** $\\boxed{70}$'),
        make_result('The answer is $\\boxed{71}$.')
    ])

    results = Evaluator(
        EvaluationConfig(tasks=[task],
                         samples={task: [0, 1]},
                         apply_chat_template=apply_chat_template)).run(
                             chat_generator, GenerationConfig())

    assert chat_generator.stream_batch.call_args.args[0] == [prompt] * 2
    assert [sample['exact_match'] for sample in results['samples'][task]
           ] == [1, 0]
    assert Evaluator.extract_primary_score(results, task) == 0.5
