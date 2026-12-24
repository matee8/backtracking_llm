# pylint: disable=missing-module-docstring
# pylint: disable=missing-function-docstring

import itertools
from unittest import mock

import pytest
import torch
from stable_baselines3 import PPO

from backtracking_llm.generation import GenerationSession, Generator
from backtracking_llm.rl.config import (EnvConfig, JudgeConfig, RLConfig,
                                        TrainingConfig)
from backtracking_llm.rl.data import Example
from backtracking_llm.rl.operators import RlPolicyOperator
from backtracking_llm.rl.trainers import RLTrainer


def test_trained_policy_and_checkpoints_control_generation(
        model_path, tmp_path):
    config = RLConfig(model_name_or_path=model_path,
                      output_dir=tmp_path / 'new' / 'output',
                      env=EnvConfig(max_backtrack=2, max_seq_length=8),
                      training=TrainingConfig(total_timesteps=64,
                                              n_steps=32,
                                              batch_size=16,
                                              n_epochs=1,
                                              seed=0))

    RLTrainer(config).train(itertools.repeat(Example('1 + 1 =', '2')))

    checkpoints = config.output_dir / 'checkpoints'
    assert sorted(path.name for path in checkpoints.iterdir()) == [
        'policy_32_steps.zip', 'policy_64_steps.zip'
    ]
    policies = [
        checkpoints / 'policy_32_steps.zip',
        checkpoints / 'policy_64_steps.zip', config.output_dir / 'policy.zip'
    ]
    weights = [
        torch.cat([p.flatten()
                   for p in PPO.load(path).policy.parameters()])
        for path in policies
    ]
    assert not torch.equal(weights[0], weights[1])
    assert not torch.equal(weights[1], weights[2])
    generator = Generator.from_pretrained(model_path)
    for path in policies:
        operator = RlPolicyOperator(path, max_seq_length=8)
        assert operator.action_space_size == 3
        assert generator.generate('1 + 1 =', operator, max_new_tokens=8, seed=0)


def test_generation_settings_are_applied(model_path, tmp_path):
    settings = {
        'temperature': 0.6,
        'top_k': 20,
        'top_p': 0.95,
        'think_end_token': '!'
    }
    config = RLConfig(model_name_or_path=model_path,
                      output_dir=tmp_path,
                      env=EnvConfig(max_seq_length=8, **settings),
                      training=TrainingConfig(total_timesteps=16,
                                              n_steps=16,
                                              batch_size=16))

    with mock.patch('backtracking_llm.rl.trainers.GenerationSession',
                    wraps=GenerationSession) as session_cls:
        RLTrainer(config).train(itertools.repeat(Example('1 + 1 =', '2')))

    assert session_cls.called
    for call in session_cls.call_args_list:
        assert call.kwargs.items() >= settings.items()
        assert call.kwargs['max_new_tokens'] == 8


@pytest.mark.parametrize('device', ['auto', 'cpu'])
def test_model_is_moved_to_device(model_path, device):
    trainer = RLTrainer(RLConfig(model_name_or_path=model_path, device=device))

    uses_gpu = device == 'auto' and torch.cuda.is_available()
    assert trainer.generator.model.device.type == ('cuda'
                                                   if uses_gpu else 'cpu')


@mock.patch('backtracking_llm.rl.trainers.OpenAIJudge')
def test_configured_llm_judge_is_used(mock_judge_cls, model_path):
    config = RLConfig(model_name_or_path=model_path,
                      judge=JudgeConfig(model='mock-judge'),
                      env=EnvConfig(judge_prompt_template='Rate {text}'))

    trainer = RLTrainer(config)

    mock_judge_cls.assert_called_once_with(config.judge, 'Rate {text}')
    assert trainer.judge is mock_judge_cls.return_value
