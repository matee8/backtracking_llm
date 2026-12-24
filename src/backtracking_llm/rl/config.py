"""Configuration dataclasses for RL operators."""

import dataclasses
from pathlib import Path
from typing import Any, Dict, Optional

# pylint: disable=not-a-mapping


@dataclasses.dataclass
class JudgeConfig:
    """Configuration for the judge LLM.

    This configures the LLM-as-a-Judge system that provides reward signals.

    Attributes:
        model: The model identifier (e.g., 'gpt-4-turbo-preview').
        max_retries: Maximum number of API call retries.
        timeout: Timeout for API calls in seconds.
        api_key: Optional API key. If None, uses environment variable.
        base_url: Optional base URL for API endpoint.
    """

    model: str = 'gpt-4-turbo-preview'
    max_retries: int = 3
    timeout: float = 30.0
    api_key: Optional[str] = None
    base_url: Optional[str] = None

    def __post_init__(self):
        """Validate configuration."""
        if self.model is None:
            raise ValueError('`model` cannot be None')
        self.model = str(self.model).strip()
        if len(self.model) == 0:
            raise ValueError('`model` cannot be empty')

        if self.max_retries < 0:
            raise ValueError('`max_retries` must be non-negative.')

        if self.timeout < 0:
            raise ValueError('`timeout` must be non-negative.')


@dataclasses.dataclass
class EnvConfig:
    """Configuration for the RL environment.

    Attributes:
        max_backtrack: Maximum tokens that can be removed in one action.
        max_seq_length: Maximum number of tokens in a generation. An episode
            also ends after twice as many steps, because backtracking could
            otherwise make it many times longer.
        judge_prompt_template: Optional custom message for the LLM judge. It
            must contain the placeholder `{text}` and may contain `{prompt}`.
        temperature: The value used to modulate the next token probabilities.
            Use the same sampling settings as for generation with the policy.
        top_k: The number of highest probability vocabulary tokens to keep for
            top-k-filtering.
        top_p: Sample only from the most likely tokens whose probabilities add
            up to this value. A value of 1 disables it.
        think_end_token: The token with which the model ends its thinking, such
            as `</think>`. Only the text after it is scored. Required if the
            prompts turn thinking on.
    """

    max_backtrack: int = 5
    max_seq_length: int = 512
    judge_prompt_template: Optional[str] = None
    temperature: float = 1.0
    top_k: int = 50
    top_p: float = 1.0
    think_end_token: Optional[str] = None

    def __post_init__(self):
        """Validate environment configuration."""
        if self.max_backtrack < 1:
            raise ValueError('`max_backtrack` must be positive')
        if self.max_seq_length < 1:
            raise ValueError('`max_seq_length` must be positive')
        if self.temperature < 0:
            raise ValueError('`temperature` must be non-negative')
        if self.top_k < 1:
            raise ValueError('`top_k` must be positive')
        if not 0 < self.top_p <= 1:
            raise ValueError('`top_p` must be greater than 0 and at most 1')

        if self.judge_prompt_template is not None:
            self.judge_prompt_template = str(self.judge_prompt_template).strip()
            if not self.judge_prompt_template:
                self.judge_prompt_template = None

        if self.judge_prompt_template is not None:
            try:
                message = self.judge_prompt_template.format(prompt='',
                                                            text='<text>')
            except (KeyError, IndexError, ValueError) as e:
                raise ValueError(
                    '`judge_prompt_template` may only contain the placeholders '
                    '`{prompt}` and `{text}`. Write other braces twice.') from e
            if '<text>' not in message:
                raise ValueError(
                    '`judge_prompt_template` must contain `{text}`')


@dataclasses.dataclass
class TrainingConfig:
    """Configuration for RL training.

    Attributes:
        total_timesteps: Total environment steps to train for.
        learning_rate: Learning rate for optimizer.
        n_steps: Number of steps per rollout. The policy is saved to a
            checkpoint after each one.
        batch_size: Minibatch size for updates.
        n_epochs: Number of epochs per update.
        gamma: Discount factor for rewards. The final score of a long text only
            matters to early steps if this is close to 1.
        ent_coef: Entropy coefficient for the loss calculation. Encourages
            exploration.
        seed: Random seed for reproducibility.
    """

    total_timesteps: int = 10000
    learning_rate: float = 3e-4
    n_steps: int = 2048
    batch_size: int = 64
    n_epochs: int = 10
    gamma: float = 0.999
    ent_coef: float = 0.01
    seed: Optional[int] = None

    def __post_init__(self):
        """Validate training configuration."""
        if self.total_timesteps < 1:
            raise ValueError('`total_timesteps` must be positive')
        if self.learning_rate <= 0:
            raise ValueError('`learning_rate` must be positive')
        if self.n_steps < 1:
            raise ValueError('`n_steps` must be positive')
        if self.batch_size < 1:
            raise ValueError('`batch_size` must be positive')
        if self.n_epochs < 1:
            raise ValueError('`n_epochs` must be positive')
        if not 0 <= self.gamma <= 1:
            raise ValueError('`gamma` must be between 0 and 1')
        if self.ent_coef < 0:
            raise ValueError('`ent_coef` must be non-negative')


@dataclasses.dataclass
class ShapingConfig:
    """Configuration for reward shaping.

    These values define the weights and thresholds for intermediate rewards
    and penalties provided to the agent at each step to guide its learning
    process in a sparse reward environment.

    Attributes:
        backtrack_action_penalty: A fixed penalty applied for any backtrack
            action.
        backtrack_token_penalty: An additional penalty per token backtracked.
        repetition_penalty_weight: A multiplier for the repetition feature
            to turn it into a penalty.
        high_confidence_reward: A reward for generating a token with high
            confidence.
        high_confidence_threshold: The probability threshold to trigger the
            high confidence reward.
    """
    backtrack_action_penalty: float = 0.01
    backtrack_token_penalty: float = 0.005
    repetition_penalty_weight: float = 0.02
    high_confidence_reward: float = 0.01
    high_confidence_threshold: float = 0.9


@dataclasses.dataclass
class RLConfig:
    """Root configuration for RL operator training.

    Combines all configuration components into a single object.

    Attributes:
        model_name_or_path: Hugging Face model identifier.
        model_kwargs: A dictionary of keyword arguments to pass directly to the
            Hugging Face `from_pretrained` method.
        judge: Configuration of the LLM judge. If None, the final answer of each
            generation is compared with the correct one, which every prompt then
            needs.
        env: Environment configuration.
        training: Training configuration.
        shaping: Weights of the intermediate rewards.
        output_dir: Directory for saving outputs.
        device: Device for the language model ("auto", "cpu", "cuda", etc.).
            With "auto", a GPU is used if there is one. The small policy always
            runs on the CPU.
    """

    model_name_or_path: str
    model_kwargs: Dict[str, Any] = dataclasses.field(default_factory=dict)
    judge: Optional[JudgeConfig] = None
    env: EnvConfig = dataclasses.field(default_factory=EnvConfig)
    training: TrainingConfig = dataclasses.field(default_factory=TrainingConfig)
    shaping: ShapingConfig = dataclasses.field(default_factory=ShapingConfig)
    output_dir: Path = dataclasses.field(
        default_factory=lambda: Path('rl_output'))
    device: str = 'auto'

    def __post_init__(self):
        """Validate root configuration."""

        if self.model_name_or_path is None:
            raise ValueError('`model_name_or_path` cannot be None')
        self.model_name_or_path = str(self.model_name_or_path).strip()
        if not self.model_name_or_path:
            raise ValueError('`model_name_or_path` cannot be empty')

        self.device = str(self.device).strip().lower()
        if not self.device:
            raise ValueError('`device` cannot be empty')

        if self.output_dir is None:
            raise ValueError('`output_dir` cannot be None')
        self.output_dir = Path(self.output_dir)
        if self.output_dir.exists() and not self.output_dir.is_dir():
            raise ValueError(
                f'`output_dir` {self.output_dir} is not a directory')

        if isinstance(self.judge, dict):
            self.judge = JudgeConfig(**self.judge)
        if isinstance(self.env, dict):
            self.env = EnvConfig(**self.env)
        if isinstance(self.training, dict):
            self.training = TrainingConfig(**self.training)
        if isinstance(self.shaping, dict):
            self.shaping = ShapingConfig(**self.shaping)
