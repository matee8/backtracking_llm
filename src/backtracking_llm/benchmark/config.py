"""Defines the configuration objects for the benchmarking pipeline."""

import dataclasses
from typing import Any, Dict, List, Optional, Union


@dataclasses.dataclass
class GenerationConfig:
    """Configuration for the token generation process.

    Attributes:
        max_new_tokens: The maximum number of new tokens to generate.
        temperature: The value used to modulate the next token probabilities.
            Higher values increase randomness.
        top_k: The number of highest probability vocabulary tokens to keep for
            top-k-filtering.
        backtrack_every_n: The frequency (in tokens) at which the decision
            operator may trigger backtracking.
        top_p: Sample only from the most likely tokens whose probabilities add
            up to this value. A value of 1 disables it.
        max_backtracks_per_position: How many times generation may return to the
            same position.
        presence_penalty: How much to lower the logit of every token that the
            response already contains. A value of 0 disables it.
    """
    max_new_tokens: int = 100
    temperature: float = 1.0
    top_k: int = 50
    backtrack_every_n: int = 1
    top_p: float = 1.0
    max_backtracks_per_position: int = 5
    presence_penalty: float = 0.0


@dataclasses.dataclass
class EvaluationConfig:
    """Configuration for an lm-evaluation-harness run.

    Attributes:
        tasks: A list of task names to run, compatible with lm-eval. `ifbench`
            and `livecodebench_v6` are also supported. Their responses are saved
            in the format of their official scorers.
        num_fewshot: The number of few-shot examples to provide in the prompt.
            Tasks that define no examples, such as `ifbench`, ignore it.
        limit: The maximum number of samples to evaluate from the dataset. If
            None, the entire dataset is used.
        samples: The numbers of the questions to use from each task, starting
            at 0. A group such as `mmlu_pro` needs an entry for each of its
            tasks, such as `mmlu_pro_math`. Not allowed together with `limit`.
        output_dir: The directory where evaluation results will be saved.
        apply_chat_template: Whether to format prompts with the chat template of
            the tokenizer. Instruction-tuned models need it. Stop texts that
            separate questions, such as `Question:`, are then ignored, and
            `aime24` and `aime25` ask for the answer in `\\boxed{}`.
        enable_thinking: Whether the chat template turns thinking on. If None,
            the template decides.
        think_end_token: The token with which the model ends its thinking, such
            as `</think>`. Required if `enable_thinking` is True, and not
            allowed otherwise. The text before it is not scored.
        batch_size: How many responses to generate at the same time.
        seed: The seed for choosing tokens and tuning parameters.

    Raises:
        ValueError: If `tasks` is empty, if `samples` is given with `limit` or
            selects no questions for a task, if `enable_thinking` is True
            without `apply_chat_template` or without `think_end_token`, or if
            `think_end_token` is given without `enable_thinking`.
    """
    tasks: List[Union[str, Dict, object]]
    num_fewshot: int = 0
    limit: Optional[int] = None
    output_dir: str = 'benchmark_results'
    apply_chat_template: bool = False
    enable_thinking: Optional[bool] = None
    think_end_token: Optional[str] = None
    batch_size: int = 1
    seed: int = 0
    samples: Optional[Dict[str, List[int]]] = None

    def __post_init__(self) -> None:
        """Checks the questions, and that thinking can be left out of scoring.
        """
        if not self.tasks:
            raise ValueError('`tasks` must contain at least one task')
        if self.samples is not None:
            if self.limit is not None:
                raise ValueError('`samples` and `limit` cannot be combined')
            # lm-eval would use every question instead.
            if not self.samples or not all(
                    numbers and min(numbers) >= 0
                    for numbers in self.samples.values()):
                raise ValueError('`samples` must contain at least one question '
                                 'number for each task, starting at 0')
        if self.enable_thinking and not self.apply_chat_template:
            raise ValueError(
                '`enable_thinking` requires `apply_chat_template` to be True')
        if self.enable_thinking and not self.think_end_token:
            raise ValueError('`enable_thinking` requires `think_end_token`, '
                             'e.g. `</think>`')
        if self.think_end_token and not self.enable_thinking:
            raise ValueError(
                '`think_end_token` requires `enable_thinking` to be True')


@dataclasses.dataclass
class HPOConfig:
    """Configuration for Hyperparameter Optimization.

    Attributes:
        n_trials: The number of optimization trials to run.
        search_space: A dictionary defining the search space for
            hyperparameters. The keys should correspond to the operator's
            `__init__` arguments. The values should be a list containing the
            [min, max] range for sampling.
    """
    n_trials: int
    search_space: Dict[str, List[Any]]


@dataclasses.dataclass
class BenchmarkingConfig:
    """The root configuration for a complete benchmarking pipeline.

    Attributes:
        model_name_or_path: The name or path of the Hugging Face model to use.
        device: The device to run the model on (e.g., 'cpu', 'cuda:0').
        operator_to_tune: The name of the decision Operator class to evaluate
            or optimize. If None, only a baseline evaluation is run (if
            `run_baseline` is True).
        operator_params: A dictionary of fixed keyword arguments to pass to the
            operator's constructor. Useful for single-run evaluations. Cannot
            be combined with `hpo`.
        model_kwargs: A dictionary of keyword arguments to pass directly to the
            Hugging Face `from_pretrained` method. A `device_map` replaces
            `device`.
        run_baseline: Whether to run a baseline evaluation without backtracking.
        generation: The configuration for the text generation process.
        evaluation: The configuration for the evaluation tasks.
        hpo: The optional configuration for hyperparameter optimization. If
            None, no HPO will be performed.

    Raises:
        ValueError: If `operator_params` is given with `hpo`.
    """
    model_name_or_path: str
    model_kwargs: Dict[str, Any] = dataclasses.field(default_factory=dict)
    device: str = 'cpu'
    operator_to_tune: Optional[str] = None
    operator_params: Dict[str, Any] = dataclasses.field(default_factory=dict)
    run_baseline: bool = True
    generation: GenerationConfig = dataclasses.field(
        default_factory=GenerationConfig)
    evaluation: EvaluationConfig = dataclasses.field(kw_only=True)
    hpo: Optional[HPOConfig] = None

    def __post_init__(self) -> None:
        """Checks that no operator parameter would be ignored."""
        if self.hpo and self.operator_params:
            raise ValueError(
                '`operator_params` and `hpo` cannot be combined, because '
                'tuning only uses the parameters in `search_space`')
