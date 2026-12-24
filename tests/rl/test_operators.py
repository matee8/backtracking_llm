# pylint: disable=missing-module-docstring
# pylint: disable=missing-class-docstring
# pylint: disable=missing-function-docstring

from unittest.mock import MagicMock

import numpy as np
import pytest
import torch
from gymnasium import Env
from gymnasium.spaces import Box, Discrete
from stable_baselines3 import PPO

from backtracking_llm.rl.operators import RlPolicyOperator


class SpacesEnv(Env):
    """Only has the spaces that are needed to create an untrained policy."""

    def __init__(self, action_space=Discrete(4), observation_size=5):
        self.observation_space = Box(0.0, 1.0, (observation_size,), np.float32)
        self.action_space = action_space


def save_policy(path, **spaces):
    PPO('MlpPolicy', SpacesEnv(**spaces), n_steps=16).save(path)
    return path


def test_loads_policy_from_path_or_string(tmp_path):
    path = save_policy(tmp_path / 'policy.zip')

    assert RlPolicyOperator(path).action_space_size == 4
    assert RlPolicyOperator(str(path)).action_space_size == 4


def test_raises_for_missing_policy(tmp_path):
    with pytest.raises(FileNotFoundError, match='nonexistent.zip'):
        RlPolicyOperator(tmp_path / 'nonexistent.zip')


@pytest.mark.parametrize('spaces, message', [
    ({
        'observation_size': 4
    }, 'Train it again'),
    ({
        'action_space': Box(-1.0, 1.0, (1,), np.float32)
    }, 'must be discrete'),
])
def test_raises_for_unsupported_policy(tmp_path, spaces, message):
    path = save_policy(tmp_path / 'policy.zip', **spaces)

    with pytest.raises(ValueError, match=message):
        RlPolicyOperator(path)


@pytest.mark.parametrize('position', [0, 42, 99])
def test_returns_number_of_tokens_to_remove(tmp_path, position):
    operator = RlPolicyOperator(save_policy(tmp_path / 'policy.zip'))
    logits = torch.randn(100).sort(descending=True).values

    count = operator(logits, logits.softmax(dim=-1), position, 'token')

    assert isinstance(count, int)
    assert 0 <= count <= 3


def test_rl_policy_operator_backtrack_and_reset_restore_observation(tmp_path):
    operator = RlPolicyOperator(save_policy(tmp_path / 'policy.zip'))
    operator.model = MagicMock()
    operator.model.predict.return_value = (0, None)
    probabilities = torch.tensor([0.6, 0.4])

    def feed(tokens):
        for token in tokens:
            operator(probabilities, probabilities, 0, token)
        return operator.model.predict.call_args.args[0]

    expected = feed('aabbcd')
    feed('xyzxyz')
    operator.backtrack(7)
    after_backtrack = feed('d')
    operator.reset()
    after_reset = feed('aabbcd')

    np.testing.assert_array_equal(after_backtrack, expected)
    np.testing.assert_array_equal(after_reset, expected)
