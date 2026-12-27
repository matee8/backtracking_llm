"""Runs the script for checking a GPU with a tiny model on the CPU."""

import dataclasses
import importlib.util
import json
import pathlib
import re
import time

import pytest
import torch
from transformers import AutoTokenizer

from backtracking_llm.benchmark import tasks
from backtracking_llm.benchmark.evaluator import Evaluator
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
        script, 'MODELS', {
            'tiny': {
                'path': model_path,
                'model_kwargs': {},
                'temperature': 1.0,
                'answer_batch_size': 4
            }
        })
    monkeypatch.setitem(tasks.EXPORTED_TASKS, 'arithmetic', arithmetic_task)
    monkeypatch.setattr(script, 'BENCHMARKS', {'arithmetic': 3})
    monkeypatch.setattr(script, 'BATCH_SIZES', (1, 2, 4))
    monkeypatch.setattr(script, 'MAX_ANSWER_TOKENS', 20)
    monkeypatch.setattr(script, 'THINK_END_TOKEN', '!')
    monkeypatch.setattr(script, 'DEVICE', 'cpu')
    monkeypatch.setattr(torch.cuda, 'reset_peak_memory_stats', lambda: None)
    monkeypatch.setattr(torch.cuda, 'max_memory_allocated', lambda: 2**30)
    monkeypatch.setattr(torch.cuda, 'max_memory_reserved', lambda: 2**31)
    monkeypatch.setenv('USE_HUB_KERNELS', 'YES')
    monkeypatch.setenv('PYTORCH_CUDA_ALLOC_CONF', '')

    def run_script(*options):
        monkeypatch.setattr('sys.argv', ['check_gpu.py', 'tiny', *options])
        script.main()
        return capsys.readouterr().out

    return run_script


@pytest.fixture
def endless_answers(monkeypatch):
    """Makes the length of answers predictable, as they never end early."""
    monkeypatch.setattr(
        'backtracking_llm.generation.GenerationSession._collect_eos_token_ids',
        lambda _: set())


def read_answers(directory):
    """Returns the settings and the answers in the only file of a run."""
    path, = directory.glob('logs/tiny_*/arithmetic_batch4.jsonl')
    settings, *answers = map(json.loads, path.read_text().splitlines())
    return settings, answers


def limit_memory(monkeypatch, is_too_large):
    """Makes batches fail like on a GPU whose memory is full."""
    stream_batch = Generator.stream_batch

    def stream(self, prompts, batch_size, *args, **kwargs):
        if is_too_large(batch_size, kwargs['max_new_tokens']):
            raise torch.OutOfMemoryError
        return stream_batch(self, prompts, batch_size, *args, **kwargs)

    monkeypatch.setattr(Generator, 'stream_batch', stream)


def answer_two(monkeypatch):
    """Replaces every answer with 2, which is only correct for `1 + 1 =`."""
    stream_batch = Generator.stream_batch

    def stream(*args, **kwargs):
        for i, result in stream_batch(*args, **kwargs):
            yield i, dataclasses.replace(result, text='2')

    monkeypatch.setattr(Generator, 'stream_batch', stream)


def read_samples(directory):
    """Returns the scored answers of each task in the only file of a run."""
    path, = directory.glob('logs/tiny_*/arithmetic_batch4_results.json')
    return json.loads(path.read_text())['samples']


@pytest.mark.usefixtures('endless_answers')
def test_prints_every_measurement(run):
    output = run()

    assert 'same text in batch and single: 4 of 4' in output
    assert re.findall(
        r'^batch size (\d+): \d+ tokens/s, 1.0 GiB \(2.0 GiB reserved\)',
        output, re.MULTILINE) == ['1', '2', '4']
    # There are only three questions for a batch of four.
    assert ('arithmetic, batch size 3: 3 answers, 20 tokens on average, '
            '3 unfinished, 0 tokens removed') in output


@pytest.mark.usefixtures('endless_answers')
def test_saves_answers_without_thinking(run, tmp_path):
    run('--no-thinking')

    settings, answers = read_answers(tmp_path)
    assert settings == {'thinking': False, 'operator': 'None'}
    assert len(answers) == 3
    assert all(answer['response'] for answer in answers)
    assert all(answer['request']['settings']['think_end_token'] is None
               for answer in answers)


@pytest.mark.usefixtures('endless_answers')
def test_thinks_by_default(run, tmp_path):
    run()

    settings, answers = read_answers(tmp_path)
    assert all(answer['full_text'] and answer['n_tokens'] == 20 and
               answer['reached_limit'] for answer in answers)
    assert settings['thinking'] is True
    assert all(answer['request']['settings']['think_end_token'] == '!'
               for answer in answers)


@pytest.mark.usefixtures('endless_answers')
def test_removed_tokens_do_not_count_as_length(monkeypatch, run, tmp_path):
    # Tokens are removed until the limit for every position is reached.
    monkeypatch.setattr('backtracking_llm.decision.CycleRepetition.__call__',
                        lambda *_: 1)

    output = run('--cycle-repetition')

    settings, _ = read_answers(tmp_path)
    assert settings['operator'].startswith('CycleRepetition(')
    assert re.search(
        r'3 answers, 20 tokens on average, 3 unfinished, [1-9]\d* tokens '
        r'removed', output)


def test_chosen_benchmarks_skip_the_speed_test(run):
    output = run('--benchmarks', 'arithmetic')

    assert 'same text' not in output
    assert not re.search('^batch size', output, re.MULTILINE)
    assert 'arithmetic, batch size 3: 3 answers' in output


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
    assert 'arithmetic, batch size 3: 3 answers' in output


def test_long_answers_can_need_smaller_batches(monkeypatch, run):
    limit_memory(
        monkeypatch, lambda batch_size, max_new_tokens: batch_size > 2 and
        max_new_tokens == 20)

    output = run()

    assert 'out of memory at batch size 4' in output
    assert 'arithmetic, batch size 2: 3 answers' in output


def test_saves_and_counts_correct_answers(monkeypatch, run, tmp_path):
    answer_two(monkeypatch)

    output = run('--benchmarks', 'arithmetic')

    samples = read_samples(tmp_path)['arithmetic']
    assert [sample['exact_match'] for sample in samples] == [1, 0, 0]
    assert [sample['filtered_resps'] for sample in samples] == [['2']] * 3
    assert output.endswith(', 1 of 3 correct\n')


def test_counts_correct_answers_of_every_task_in_a_group(monkeypatch, run):
    answer_two(monkeypatch)
    evaluate = Evaluator.run

    def evaluate_group(*args):
        results = evaluate(*args)
        # The results of MMLU-Pro have an entry for each of its tasks.
        samples = results['samples'].pop('arithmetic')
        results['samples'] = {'first': samples, 'second': samples}
        return results

    monkeypatch.setattr(Evaluator, 'run', evaluate_group)

    output = run('--benchmarks', 'arithmetic')

    assert output.endswith(', 2 of 6 correct\n')


def test_exported_tasks_are_not_scored(monkeypatch, run, tmp_path,
                                       arithmetic_task):
    monkeypatch.setitem(arithmetic_task, 'metric_list',
                        tasks.EXPORTED_TASKS['ifbench']['metric_list'])

    output = run('--benchmarks', 'arithmetic')

    assert len(read_samples(tmp_path)['arithmetic']) == 3
    assert output.endswith(', not scored\n')
