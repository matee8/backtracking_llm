"""Fixtures for benchmarking tests."""

import functools
from unittest.mock import MagicMock, create_autospec

import datasets
import lm_eval.evaluator
import pytest
import torch
from lm_eval.tasks import TaskManager
from tokenizers import Tokenizer, decoders, models, pre_tokenizers
from transformers import (LlamaConfig, LlamaForCausalLM, PretrainedConfig,
                          PreTrainedModel, PreTrainedTokenizerFast)

from backtracking_llm.generation import Generator

# pylint: disable=missing-function-docstring
# pylint: disable=unexpected-keyword-arg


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
def mock_generator() -> MagicMock:
    generator = create_autospec(Generator, instance=True)
    generator.stream_batch.side_effect = lambda prompts, **_: (
        (i, ' a generated response.') for i in range(len(prompts)))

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


@pytest.fixture
def model_path(tmp_path):
    """Saves a tiny model with random weights and returns its path."""
    characters = sorted(pre_tokenizers.ByteLevel.alphabet())
    tokenizer = Tokenizer(
        models.BPE({
            character: i for i, character in enumerate(characters)
        }, []))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    path = tmp_path / 'model'
    PreTrainedTokenizerFast(tokenizer_object=tokenizer,
                            eos_token='<eos>').save_pretrained(path)

    torch.manual_seed(0)
    LlamaForCausalLM(
        LlamaConfig(vocab_size=257,
                    hidden_size=16,
                    intermediate_size=32,
                    num_hidden_layers=1,
                    num_attention_heads=2,
                    bos_token_id=None,
                    eos_token_id=256)).save_pretrained(path)
    return str(path)
