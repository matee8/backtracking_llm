"""Fixtures for all tests."""

import os

# More threads only slow down the tiny models. This must be set before torch is
# imported, and processes that tests start inherit it.
os.environ.setdefault('OMP_NUM_THREADS', '1')

# pylint: disable=wrong-import-position
import pytest
import torch
from tokenizers import Tokenizer, decoders, models, pre_tokenizers
from transformers import (LlamaConfig, LlamaForCausalLM,
                          PreTrainedTokenizerFast)

# pylint: disable=unexpected-keyword-arg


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
