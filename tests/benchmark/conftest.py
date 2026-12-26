"""Fixtures for benchmarking tests."""

import functools
from unittest.mock import MagicMock, create_autospec

import datasets
import lm_eval.evaluator
import pytest
from lm_eval.tasks import TaskManager
from transformers import (PretrainedConfig, PreTrainedModel,
                          PreTrainedTokenizerFast)

from backtracking_llm.generation import GenerationResult, Generator

# pylint: disable=missing-function-docstring
# pylint: disable=redefined-outer-name


@pytest.fixture(autouse=True)
def isolate_tests(monkeypatch, tmp_path):
    """Keeps files out of the repository, and skips reading the task files of
    lm-eval, which takes seconds.
    """
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(lm_eval.evaluator, 'TaskManager',
                        functools.partial(TaskManager, include_defaults=False))


@pytest.fixture
def arithmetic_task():
    """Builds an lm-eval task that needs no download and asks for greedy
    decoding, like the real AIME and MMLU-Pro tasks.
    """

    def load(**_):
        return {
            'test':
                datasets.Dataset.from_list([{
                    'question': f'1 + {n} =',
                    'answer': str(n + 1)
                } for n in range(1, 5)])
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


@pytest.fixture
def make_result():
    """Creates the result of a generation without thinking."""

    def make(text, reached_limit=False):
        return GenerationResult(text, text, len(text), reached_limit, 0)

    return make


@pytest.fixture
def mock_generator(make_result) -> MagicMock:
    generator = create_autospec(Generator, instance=True)
    generator.stream_batch.side_effect = lambda prompts, **_: (
        (i, make_result(' a generated response.')) for i in range(len(prompts)))

    mock_model = create_autospec(PreTrainedModel, instance=True)
    mock_config = create_autospec(PretrainedConfig, instance=True)

    mock_config.model_parallel = False
    mock_config.architectures = ['MockForCausalLM']
    mock_model.config = mock_config
    mock_model.name_or_path = 'mock-model-name'

    generator.model = mock_model
    mock_tokenizer = create_autospec(PreTrainedTokenizerFast, instance=True)
    mock_tokenizer.pad_token = None
    mock_tokenizer.unk_token = None
    mock_tokenizer.eos_token = '</s>'
    mock_tokenizer.eos_token_id = 9
    generator.tokenizer = mock_tokenizer
    return generator
