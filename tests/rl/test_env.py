# pylint: disable=missing-module-docstring

import itertools

import pytest
import numpy as np
import torch
from unittest.mock import MagicMock
from transformers import LlamaConfig, LlamaForCausalLM

from backtracking_llm.generation import GenerationSession
from backtracking_llm.rl.data import Example
from backtracking_llm.rl.env import BacktrackingEnv
from backtracking_llm.rl.rewards import RewardShaper
from backtracking_llm.rl.judges import MockJudge
from backtracking_llm.rl.operators import RlPolicyOperator
from backtracking_llm.rl.config import EnvConfig, ShapingConfig

# pylint: disable=protected-access
# pylint: disable=missing-class-docstring
# pylint: disable=missing-function-docstring
# pylint: disable=redefined-outer-name
# pylint: disable=unused-argument
# pylint: disable=unexpected-keyword-arg

PROMPTS = itertools.repeat(Example('hi', '42'))


@pytest.fixture
def mock_session_factory():

    def factory(prompt):
        model = MagicMock()
        model.device = 'cpu'
        model.config.vocab_size = 50

        def forward(input_ids, past_key_values=None, use_cache=True):
            batch_size, seq_len = input_ids.shape
            logits = torch.randn(batch_size, seq_len, 50)
            cache = MagicMock()
            cache.get_seq_length.return_value = seq_len
            cache.crop = MagicMock()
            return MagicMock(logits=logits, past_key_values=cache)

        model.side_effect = forward

        tokenizer = MagicMock()
        tokenizer.bos_token = None
        tokenizer.return_value.input_ids = torch.tensor([[1, 2, 3]])
        tokenizer.return_value.to.return_value = tokenizer.return_value
        tokenizer.decode.return_value = 'test'
        tokenizer.eos_token_id = None

        return GenerationSession(model, tokenizer, prompt=prompt)

    return factory


@pytest.fixture
def mock_judge():
    return MockJudge()


@pytest.fixture
def env_config():
    return EnvConfig(max_backtrack=3, max_seq_length=10)


@pytest.fixture
def mock_shaper():
    shaper = MagicMock(spec=RewardShaper)
    shaper.return_value = 0.1
    return shaper


@pytest.fixture
def env(mock_session_factory, mock_judge, env_config):
    shaper = RewardShaper(ShapingConfig())
    return BacktrackingEnv(mock_session_factory, PROMPTS, mock_judge, shaper,
                           env_config)


def test_env_initialization(mock_session_factory, mock_judge, mock_shaper,
                            env_config):
    env = BacktrackingEnv(mock_session_factory, PROMPTS, mock_judge,
                          mock_shaper, env_config)
    assert env.action_space.n == 4
    assert env.observation_space.shape == (5,)


def test_env_reset(env):
    obs, info = env.reset()
    assert isinstance(obs, np.ndarray)
    assert obs.shape == (5,)
    assert isinstance(info, dict)


def test_env_step_no_action(env):
    env.reset()

    obs, _, terminated, truncated, info = env.step(0)

    assert isinstance(obs, np.ndarray)
    assert obs.shape == (5,)
    assert isinstance(terminated, bool)
    assert isinstance(truncated, bool)
    assert isinstance(info, dict)


def test_env_step_with_backtrack(env):
    env.reset()

    env.step(0)

    obs, _, _, _, _ = env.step(1)

    assert obs.shape == (5,)


def test_env_episode_termination(env):
    env.config.max_seq_length = 2

    env.reset()

    terminated = False
    truncated = False
    total_reward = 0.0

    while not (terminated or truncated):
        _, reward, terminated, truncated, _ = env.step(0)
        total_reward += reward

    assert total_reward != 0
    assert terminated or truncated


def test_env_render(env):
    env.reset()
    env.step(0)

    text = env.render()
    assert isinstance(text, str)


def test_env_step_calls_shaper(mock_session_factory, mock_judge, mock_shaper,
                               env_config):
    env = BacktrackingEnv(mock_session_factory, PROMPTS, mock_judge,
                          mock_shaper, env_config)
    env.reset()
    env.step(1)
    mock_shaper.assert_called_once()
    args, _ = mock_shaper.call_args
    assert args[0] == 1
    assert isinstance(args[1], np.ndarray)


def test_env_intermediate_reward_is_from_shaper(mock_session_factory,
                                                mock_judge, mock_shaper,
                                                env_config):
    env = BacktrackingEnv(mock_session_factory, PROMPTS, mock_judge,
                          mock_shaper, env_config)
    env.reset()
    _, reward, terminated, truncated, _ = env.step(0)
    assert not terminated and not truncated
    assert reward == 0.1


def test_env_final_reward_is_sum_of_shaper_and_judge(mock_session_factory,
                                                     mock_judge, mock_shaper,
                                                     env_config):
    env_config.max_seq_length = 1
    env = BacktrackingEnv(mock_session_factory, PROMPTS, mock_judge,
                          mock_shaper, env_config)
    env.reset()
    mock_judge.score = MagicMock(return_value=3.5)
    _, reward, _, _, _ = env.step(0)
    assert reward == pytest.approx(0.1 + 3.5)
    mock_judge.score.assert_called_once_with(Example('hi', '42'), 'test')


@pytest.fixture
def make_session():
    """Creates sessions of a tiny model that only stop at the token limit."""
    torch.manual_seed(0)
    model = LlamaForCausalLM(
        LlamaConfig(vocab_size=32,
                    hidden_size=8,
                    intermediate_size=8,
                    num_hidden_layers=1,
                    num_attention_heads=1,
                    initializer_range=0.5,
                    bos_token_id=None,
                    eos_token_id=None)).eval()
    tokenizer = MagicMock()
    tokenizer.bos_token = None
    tokenizer.eos_token_id = None
    tokenizer.return_value.input_ids = torch.tensor([[1, 1, 1]])
    tokenizer.return_value.to.return_value = tokenizer.return_value
    tokenizer.decode.side_effect = lambda ids, **_: str(ids)

    def factory(prompt, **kwargs):
        return GenerationSession(model,
                                 tokenizer,
                                 prompt,
                                 max_new_tokens=20,
                                 seed=0,
                                 **kwargs)

    return factory


@pytest.mark.parametrize('seed', range(5))
def test_random_policy_finishes_episodes(make_session, mock_shaper, seed):
    judge = MagicMock()
    judge.score.return_value = 3.5
    env = BacktrackingEnv(make_session, PROMPTS, judge, mock_shaper,
                          EnvConfig(max_backtrack=5, max_seq_length=20))
    env.action_space.seed(seed)

    for _ in range(2):
        env.reset()
        rewards = []
        terminated = False
        while not terminated:
            _, reward, terminated, truncated, _ = env.step(
                env.action_space.sample())
            assert not truncated
            rewards.append(reward)
            assert len(rewards) <= 40

        assert rewards == [0.1] * (len(rewards) - 1) + [0.1 + 3.5]


def test_operator_sees_same_observations_as_in_training(monkeypatch,
                                                        make_session,
                                                        mock_judge, tmp_path):
    env = BacktrackingEnv(make_session, PROMPTS, mock_judge,
                          RewardShaper(ShapingConfig()),
                          EnvConfig(max_seq_length=20))
    env.reset()
    expected = [env.step(0)[0] for _ in range(20)]

    policy = MagicMock()
    policy.observation_space = env.observation_space
    policy.action_space = env.action_space
    policy.predict.return_value = (0, None)
    monkeypatch.setattr('backtracking_llm.rl.operators.PPO.load',
                        lambda _, **__: policy)
    session = make_session('hi', operator=RlPolicyOperator(tmp_path, 20))
    while not session.done:
        session.step()

    observations = [call.args[0] for call in policy.predict.call_args_list]
    np.testing.assert_array_equal(observations, expected)


def test_each_episode_is_scored_with_its_own_example(make_session, mock_judge,
                                                     mock_shaper):
    examples = [Example('first', '1'), Example('second', '2')]
    mock_judge.score = MagicMock(return_value=1.0)
    prompts = []

    def factory(prompt):
        prompts.append(prompt)
        return make_session(prompt)

    env = BacktrackingEnv(factory, iter(examples), mock_judge, mock_shaper,
                          EnvConfig(max_seq_length=2))

    for _ in examples:
        env.reset()
        env.step(0)
        env.step(0)

    assert prompts == ['first', 'second']
    assert [call.args[0] for call in mock_judge.score.call_args_list
           ] == examples


def test_text_without_answer_is_penalized(make_session, mock_shaper):
    judge = MagicMock()

    def factory(prompt):
        session = make_session(prompt)
        session.tokenizer.decode.side_effect = lambda *_, **__: ''
        return session

    env = BacktrackingEnv(factory, PROMPTS, judge, mock_shaper,
                          EnvConfig(max_seq_length=1))
    env.reset()

    _, reward, terminated, truncated, _ = env.step(0)

    assert terminated or truncated
    assert reward == pytest.approx(0.1 - 1.0)
    judge.score.assert_not_called()
