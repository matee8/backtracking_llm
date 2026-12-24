# pylint: disable=missing-module-docstring
# pylint: disable=missing-function-docstring
# pylint: disable=redefined-outer-name
# pylint: disable=unexpected-keyword-arg

import itertools
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

from backtracking_llm.generation import GenerationSession
from backtracking_llm.rl.config import EnvConfig, ShapingConfig
from backtracking_llm.rl.data import Example
from backtracking_llm.rl.env import BacktrackingEnv
from backtracking_llm.rl.operators import RlPolicyOperator
from backtracking_llm.rl.rewards import RewardShaper

PROMPTS = itertools.repeat(Example('hi', '42'))


@pytest.fixture
def mock_judge():
    judge = MagicMock()
    judge.score.return_value = 3.5
    return judge


@pytest.fixture
def mock_shaper():
    return MagicMock(spec=RewardShaper, return_value=0.1)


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

    def factory(prompt, max_new_tokens=20, **kwargs):
        return GenerationSession(model,
                                 tokenizer,
                                 prompt,
                                 max_new_tokens=max_new_tokens,
                                 seed=0,
                                 **kwargs)

    return factory


@pytest.fixture
def env(make_session, mock_judge, mock_shaper):
    return BacktrackingEnv(make_session, PROMPTS, mock_judge, mock_shaper,
                           EnvConfig(max_backtrack=3, max_seq_length=20))


def test_observations_and_actions_match_spaces(env):
    assert env.action_space.n == 4
    observation, _ = env.reset()
    assert env.observation_space.contains(observation)

    for action in (0, 0, 1, 3):
        observation, *_ = env.step(action)
        assert env.observation_space.contains(observation)


def test_shaper_gets_action_and_observation(env, mock_shaper):
    env.reset()

    observation, *_ = env.step(1)

    mock_shaper.assert_called_once()
    action, shaped_observation = mock_shaper.call_args.args
    assert action == 1
    assert shaped_observation is observation


def test_render_returns_generated_text(env):
    assert env.render() is None

    env.reset()
    env.step(0)

    assert env.render() == env.session.get_decoded_text()


def test_step_after_end_raises(env):
    env.reset()
    for _ in range(20):
        env.step(0)

    with pytest.raises(RuntimeError, match='terminated environment'):
        env.step(0)


def test_seed_makes_episodes_repeatable(env):

    def sample():
        env.reset(seed=1)
        return torch.rand(3).tolist()

    assert sample() == sample()


@pytest.mark.parametrize('seed', range(5))
def test_random_policy_finishes_episodes(make_session, mock_judge, mock_shaper,
                                         seed):
    env = BacktrackingEnv(make_session, PROMPTS, mock_judge, mock_shaper,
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
    # Several tokens decode to the same text, like parts of an emoji.
    env.session.tokenizer.decode.side_effect = lambda ids, **_: str(ids % 3)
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
    prompts = []

    def factory(prompt):
        prompts.append(prompt)
        return make_session(prompt, max_new_tokens=2)

    env = BacktrackingEnv(factory, iter(examples), mock_judge, mock_shaper,
                          EnvConfig(max_seq_length=2))

    for _ in examples:
        env.reset()
        env.step(0)
        env.step(0)

    assert prompts == ['first', 'second']
    assert [call.args[0] for call in mock_judge.score.call_args_list
           ] == examples


def test_text_without_answer_is_penalized(make_session, mock_judge,
                                          mock_shaper):

    def factory(prompt):
        session = make_session(prompt, max_new_tokens=1)
        session.tokenizer.decode.side_effect = lambda *_, **__: ''
        return session

    env = BacktrackingEnv(factory, PROMPTS, mock_judge, mock_shaper,
                          EnvConfig(max_seq_length=1))
    env.reset()

    _, reward, terminated, _, _ = env.step(0)

    assert terminated
    assert reward == pytest.approx(0.1 - 1.0)
    mock_judge.score.assert_not_called()
