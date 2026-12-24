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
