"""Provides the main orchestrator for the RL training pipeline."""

import logging

from stable_baselines3 import PPO
from stable_baselines3.common import callbacks, env_checker, utils

from backtracking_llm.generation import Generator, GenerationSession
from backtracking_llm.rl.config import RLConfig
from backtracking_llm.rl.data import PromptProvider
from backtracking_llm.rl.rewards import RewardShaper
from backtracking_llm.rl.env import BacktrackingEnv
from backtracking_llm.rl.judges import AnswerJudge, Judge, OpenAIJudge

logger = logging.getLogger(__name__)


class RLTrainer:
    """Orchestrates the end-to-end reinforcement learning training process.

    This class handles the setup of all components required for training,
    including the model generator, the scoring judge, the Gym environment,
    and the RL agent. It then manages the training loop and saves the
    resulting policy.
    """

    def __init__(self, config: RLConfig) -> None:
        """Initializes the RLTrainer.

        Args:
            config: The main configuration object for the entire RL run.
        """
        self.config = config
        self.generator = Generator.from_pretrained(config.model_name_or_path,
                                                   **config.model_kwargs)
        self.generator.model.to(utils.get_device(config.device))  # type: ignore
        self.generator.model.eval()
        self.judge: Judge = AnswerJudge()
        if config.judge is not None:
            self.judge = OpenAIJudge(config.judge,
                                     config.env.judge_prompt_template)
        self.shaper = RewardShaper(config.shaping)

    def train(self, prompt_provider: PromptProvider) -> None:
        """Executes the full RL training pipeline.

        Args:
            prompt_provider: A provider that supplies the prompt, and the answer
                if there is no LLM judge, of each training episode.
        """
        logger.info('Starting RL Training Pipeline for model: %s.',
                    self.config.model_name_or_path)

        def session_factory(prompt: str) -> GenerationSession:
            """Creates a new GenerationSession for each episode."""
            env_config = self.config.env
            return GenerationSession(model=self.generator.model,
                                     tokenizer=self.generator.tokenizer,
                                     prompt=prompt,
                                     max_new_tokens=env_config.max_seq_length,
                                     temperature=env_config.temperature,
                                     top_k=env_config.top_k,
                                     top_p=env_config.top_p,
                                     think_end_token=env_config.think_end_token)

        env = BacktrackingEnv(session_factory=session_factory,
                              prompt_provider=prompt_provider,
                              judge=self.judge,
                              shaper=self.shaper,
                              config=self.config.env)

        logger.info('Verifying environment compatibility...')
        env_checker.check_env(env)
        logger.info('Environment check passed.')

        agent = PPO(
            policy='MlpPolicy',
            env=env,
            learning_rate=self.config.training.learning_rate,
            n_steps=self.config.training.n_steps,
            batch_size=self.config.training.batch_size,
            n_epochs=self.config.training.n_epochs,
            gamma=self.config.training.gamma,
            ent_coef=self.config.training.ent_coef,
            seed=self.config.training.seed,
            device='cpu',
            verbose=1,
        )

        logger.info('Starting agent training for %d timesteps...',
                    self.config.training.total_timesteps)
        output_dir = self.config.output_dir
        agent.learn(total_timesteps=self.config.training.total_timesteps,
                    callback=callbacks.CheckpointCallback(
                        save_freq=self.config.training.n_steps,
                        save_path=str(output_dir / 'checkpoints'),
                        name_prefix='policy'),
                    progress_bar=True)

        model_path = output_dir / 'policy.zip'
        agent.save(model_path)

        logger.info('RL Training Pipeline Finished.')
        logger.info('Trained policy saved to: %s', model_path)
