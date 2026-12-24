# pylint: disable=missing-module-docstring
# pylint: disable=missing-function-docstring

from unittest import mock

import pytest

from backtracking_llm._scripts import train_rl


@pytest.mark.parametrize('judge, trains', [('', False),
                                           ('judge: {model: gpt-4}', True)])
def test_prompts_without_answers_need_llm_judge(monkeypatch, tmp_path, caplog,
                                                judge, trains):
    config = tmp_path / 'config.yaml'
    config.write_text(f'model_name_or_path: test\n{judge}', encoding='utf-8')
    prompts = tmp_path / 'prompts.txt'
    prompts.write_text('One?\nTwo?\n', encoding='utf-8')
    monkeypatch.setattr(
        'sys.argv',
        ['train', '--config',
         str(config), '--prompts',
         str(prompts)])

    with mock.patch.object(train_rl, 'RLTrainer') as trainer_cls:
        if trains:
            train_rl.main()
        else:
            with pytest.raises(SystemExit):
                train_rl.main()
            assert 'Every prompt needs an `answer`' in caplog.text

    assert trainer_cls.called == trains


def test_seed_makes_shuffled_prompts_repeatable(monkeypatch, tmp_path):
    config = tmp_path / 'config.yaml'
    prompts = tmp_path / 'prompts.jsonl'
    prompts.write_text('\n'.join(
        f'{{"prompt": "{i}", "answer": "{i}"}}' for i in range(20)),
                       encoding='utf-8')
    monkeypatch.setattr('sys.argv', [
        'train', '--config',
        str(config), '--prompts',
        str(prompts), '--shuffle-prompts'
    ])

    def load_order(seed):
        config.write_text(
            f'model_name_or_path: test\ntraining: {{seed: {seed}}}',
            encoding='utf-8')
        with mock.patch.object(train_rl, 'RLTrainer') as trainer_cls:
            train_rl.main()
        provider = trainer_cls.return_value.train.call_args.args[0]
        return [example.prompt for example in provider.examples]

    order = load_order(0)
    assert load_order(0) == order
    assert load_order(1) != order
    assert order != sorted(order, key=int)
