"""OpenAI Gym environment wrapper for backtracking generation."""

import logging
from typing import Any, Callable, Dict, Optional, Tuple, cast

import numpy as np
import torch
from gymnasium import Env, spaces

from backtracking_llm.generation import GenerationSession
from backtracking_llm.rl import features
from backtracking_llm.rl.config import EnvConfig
from backtracking_llm.rl.data import Example, PromptProvider
from backtracking_llm.rl.rewards import RewardShaper
from backtracking_llm.rl.judges import Judge

logger = logging.getLogger(__name__)


class BacktrackingEnv(Env):
    """Gymnasium environment for training RL agents to learn backtracking
    policies.

    The environment wraps a GenerationSession and exposes:
    - Observations: Vector of generation state features
    - Actions: Discrete backtrack count (0 = no-op)
    - Rewards: Final text quality score from Judge (sparse)

    Attributes:
        session_factory: Callable that creates a GenerationSession for a prompt
        prompt_provider: Provider of the prompt and answer of each episode
        judge: Judge that scores final generations
        config: Environment hyperparameters
        observation_space: Box of shape (5,) with normalized state features
        action_space: Discrete(max_backtrack + 1)
    """

    def __init__(
        self,
        session_factory: Callable[[str], GenerationSession],
        prompt_provider: PromptProvider,
        judge: Judge,
        shaper: RewardShaper,
        config: EnvConfig,
    ) -> None:
        """Initialize environment.

        Args:
            session_factory: Callable returning a fresh session for a prompt.
                The session must stop after `max_seq_length` new tokens.
            prompt_provider: Supplies the prompt and answer of each episode
            judge: Scores the text at the end of each episode
            shaper: The reward shaper for calculating intermediate rewards.
            config: Environment configuration (max_backtrack, max_seq_length,
                etc.)
        """
        super().__init__()

        self.session_factory = session_factory
        self.prompt_provider = prompt_provider
        self.judge = judge
        self.shaper = shaper
        self.config = config

        self.session: Optional[GenerationSession] = None
        self._example: Optional[Example] = None
        self._step_count = 0

        self.action_space = spaces.Discrete(config.max_backtrack + 1)

        self.observation_space = spaces.Box(low=0.0,
                                            high=1.0,
                                            shape=(features.OBSERVATION_SIZE,),
                                            dtype=np.float32)

        logger.info(
            'BacktrackingEnv initialized: max_backtrack=%d, max_seq_len=%d',
            config.max_backtrack, config.max_seq_length)

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None  # noqa: ARG002
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Reset environment and start new generation episode.

        Returns:
            observation: Initial observation vector
            info: Empty dict (future: metadata about episode)
        """
        super().reset(seed=seed)

        if seed is not None:
            torch.manual_seed(seed)

        if self.session is not None:
            del self.session
            torch.cuda.empty_cache()

        self._example = next(self.prompt_provider)
        self.session = self.session_factory(self._example.prompt)
        self._step_count = 0

        observation = np.zeros(features.OBSERVATION_SIZE, dtype=np.float32)

        logger.debug('Environment reset complete')
        return observation, {}

    def step(
            self, action: int
    ) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        """Execute one environment step: apply action, generate token, compute
        reward.

        Args:
            action: Number of tokens to backtrack (0 = generate normally)

        Returns:
            observation: Next state features
            reward: 0.0 until episode end, then judge score
            terminated: Whether generation finished (EOS, max tokens, etc.) or
                the episode took twice `max_seq_length` steps
            truncated: Always False
            info: Empty dict for future metadata
        """
        if self.session is None or self.session.done:
            raise RuntimeError('step() called on terminated environment')

        if action > 0:
            logger.debug('Agent action: backtrack %d tokens', action)
            self.session.backtrack(action)

        step_result = self.session.step()
        self._step_count += 1

        # Operators only see decoded tokens, so training must use them too.
        generated_ids = self.session.token_ids[0, self.session.prompt_length:]
        recent_tokens = [
            cast(str, self.session.tokenizer.decode(token_id))
            for token_id in generated_ids[-5:].tolist()
        ]
        observation = features.compute_observation(
            probabilities=step_result.probabilities,
            position=step_result.position,
            step_count=self.session.generated_token_count,
            max_seq_length=self.config.max_seq_length,
            history=recent_tokens)
        reward = self.shaper(action, observation)

        # The step limit does not count as truncation. Truncated episodes earn
        # the expected future reward on top of the final score, which would
        # reward a policy for backtracking until the limit.
        out_of_steps = self._step_count >= 2 * self.config.max_seq_length
        terminated = self.session.done or out_of_steps

        final_score = 0.0

        if terminated:
            generated_text = self.session.get_decoded_text()
            if not generated_text.strip():
                final_score = -1.0
                logger.info(
                    'Episode end: empty text produced, penalized '
                    'with score %.2f', final_score)
            else:
                final_score = float(
                    self.judge.score(cast(Example, self._example),
                                     generated_text))
                logger.info('Episode end: scored %.2f', final_score)

        reward += final_score

        return observation, reward, terminated, False, {}

    def render(self) -> Optional[str]:
        """Return current generated text for monitoring."""
        if self.session is None:
            return None

        return self.session.get_decoded_text()
