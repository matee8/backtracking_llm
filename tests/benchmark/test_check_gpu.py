"""Runs the script for checking a GPU with a tiny model on the CPU."""

import importlib.util
import pathlib
import re
import time

import pytest
import torch
from transformers import AutoTokenizer

from backtracking_llm.benchmark import tasks
from backtracking_llm.generation import Generator

# pylint: disable=missing-function-docstring
# pylint: disable=redefined-outer-name

SCRIPT = pathlib.Path(__file__).parents[2] / 'scripts' / 'check_gpu.py'


@pytest.fixture
def run(monkeypatch, capsys, model_path, arithmetic_task):
    """Runs the script and returns what it prints."""
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    tokenizer.chat_template = '{{ messages[0].content }}'
    tokenizer.save_pretrained(model_path)

    spec = importlib.util.spec_from_file_location('check_gpu', SCRIPT)
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    monkeypatch.setattr(
        script, 'MODELS',
        {'tiny': {
            'path': model_path,
            'model_kwargs': {},
            'temperature': 1.0
        }})
    monkeypatch.setitem(tasks.EXPORTED_TASKS, 'arithmetic', arithmetic_task)
    monkeypatch.setattr(script, 'BENCHMARKS', {'arithmetic': 3})
    monkeypatch.setattr(script, 'BATCH_SIZES', (1, 2, 4))
    monkeypatch.setattr(script, 'MAX_ANSWER_TOKENS', 20)
    monkeypatch.setattr(script, 'THINK_END_TOKEN', '!')
    monkeypatch.setattr(script, 'DEVICE', 'cpu')
    monkeypatch.setattr(torch.cuda, 'reset_peak_memory_stats', lambda: None)
    monkeypatch.setattr(torch.cuda, 'max_memory_allocated', lambda: 2**30)
    monkeypatch.setenv('USE_HUB_KERNELS', 'YES')
    monkeypatch.setattr('sys.argv', ['check_gpu.py', 'tiny'])

    def run_script():
        script.main()
        return capsys.readouterr().out

    return run_script


def limit_memory(monkeypatch, is_too_large):
    """Makes batches fail like on a GPU whose memory is full."""
    stream_batch = Generator.stream_batch

    def stream(self, prompts, batch_size, *args, **kwargs):
        if is_too_large(batch_size, kwargs['max_new_tokens']):
            raise torch.OutOfMemoryError
        return stream_batch(self, prompts, batch_size, *args, **kwargs)

    monkeypatch.setattr(Generator, 'stream_batch', stream)


def test_prints_every_measurement(monkeypatch, run):
    # A model that never ends its answers makes their length predictable.
    monkeypatch.setattr(
        'backtracking_llm.generation.GenerationSession._collect_eos_token_ids',
        lambda _: set())

    output = run()

    assert 'same text in batch and single: 4 of 4' in output
    assert re.findall(r'^batch size (\d+): \d+ tokens/s, 1.0 GiB', output,
                      re.MULTILINE) == ['1', '2', '4']
    assert ('arithmetic, batch size 4: 3 answers, 20 tokens on average, '
            '3 unfinished') in output


def test_speed_does_not_include_loading_questions(monkeypatch, run,
                                                  arithmetic_task):
    load = arithmetic_task['custom_dataset']

    def load_slowly(**kwargs):
        time.sleep(1)
        return load(**kwargs)

    monkeypatch.setitem(arithmetic_task, 'custom_dataset', load_slowly)

    output = run()

    # Three answers of up to 20 tokens would be below 60 tokens/s.
    speed = re.search(r'arithmetic, .* (\d+) tokens/s', output).group(1)
    assert int(speed) > 60


def test_shows_logit_gap_when_texts_differ(monkeypatch, run):
    monkeypatch.setattr(Generator, 'generate', lambda *_, **__: '~')

    output = run()

    assert 'same text in batch and single: 0 of 4' in output
    gaps = re.search(r'where they split: \[(.*)\]', output).group(1)
    assert all(float(gap) > 0 for gap in gaps.split(', '))


def test_stops_at_first_batch_size_that_does_not_fit(monkeypatch, run):
    limit_memory(
        monkeypatch, lambda batch_size, max_new_tokens: batch_size > 1 and
        max_new_tokens == 256)

    output = run()

    assert 'out of memory at batch size 2' in output
    assert 'batch size 4' not in output
    assert 'arithmetic, batch size 1: 3 answers' in output


def test_long_answers_can_need_smaller_batches(monkeypatch, run):
    limit_memory(
        monkeypatch, lambda batch_size, max_new_tokens: batch_size > 2 and
        max_new_tokens == 20)

    output = run()

    assert 'out of memory at batch size 4' in output
    assert 'arithmetic, batch size 2: 3 answers' in output
