"""Provides a class for running hyperparameter optimization using Optuna."""

import logging
from pathlib import Path
from typing import Any, Dict

import optuna
from optuna.study import Study
from optuna.trial import Trial

from backtracking_llm.benchmark import resolution, tasks
from backtracking_llm.benchmark.config import (EvaluationConfig,
                                               GenerationConfig, HPOConfig)
from backtracking_llm.benchmark.evaluator import Evaluator
from backtracking_llm.benchmark.responses import ResponseLog
from backtracking_llm.generation import Generator

logger = logging.getLogger(__name__)


class HyperparameterOptimizer:
    """Manages the hyperparameter optimization process using Optuna."""

    def __init__(self, hpo_config: HPOConfig, eval_config: EvaluationConfig,
                 gen_config: GenerationConfig, generator: Generator,
                 operator_name: str, run_settings: Dict[str, Any]) -> None:
        """Initializes the optimizer.

        Args:
            hpo_config: The HPO configuration, including the search space.
            eval_config: The configuration for the evaluation run in each trial.
            gen_config: The configuration for generation.
            generator: The generator instance to use for all trials.
            operator_name: The string name of the Operator class to optimize.
            run_settings: The settings to save with the responses of each trial.

        Raises:
            ValueError: If the `operator_name` is not a valid decision Operator,
                or if lm-eval cannot score the first task.
        """
        primary_task = str(eval_config.tasks[0])
        if primary_task in tasks.EXPORTED_TASKS:
            raise ValueError(f"Cannot tune on '{primary_task}', because only "
                             'its official tool can score it.')

        self._hpo_config = hpo_config
        self._eval_config = eval_config
        self._gen_config = gen_config
        self._generator = generator
        self._operator_cls = resolution.resolve_operator_class(operator_name)
        self._evaluator = Evaluator(self._eval_config)
        self._run_settings = run_settings

    def optimize(self) -> Study:
        """Runs the Optuna optimization study.

        The search is seeded. An interrupted study that is started again
        therefore repeats the same trials and reads their saved responses.

        Returns:
            The completed Optuna study object, which contains information about
            all trials and the best parameters found.
        """
        study = optuna.create_study(
            direction='maximize',
            sampler=optuna.samplers.TPESampler(seed=self._eval_config.seed))
        study.optimize(self._objective,
                       n_trials=self._hpo_config.n_trials,
                       show_progress_bar=True)
        return study

    def _objective(self, trial: Trial) -> float:
        """The objective function for a single Optuna trial.

        This method samples hyperparameters, instantiates the operator, runs an
        evaluation, and returns the primary score.

        Args:
            trial: An Optuna Trial object used for sampling parameters.

        Returns:
            The primary score for the evaluation task.
        """
        params = self._sample_params(trial)
        operator = self._operator_cls(**params)
        logger.info('Trial %d: testing %s with params: %s', trial.number,
                    self._operator_cls.__name__, params)

        operator_name = self._operator_cls.__name__
        response_log = ResponseLog(
            Path(self._eval_config.output_dir) / 'responses' /
            f'{operator_name}_trial_{trial.number}.jsonl', {
                **self._run_settings, 'operator': operator_name,
                'operator_params': params
            })
        results = self._evaluator.run(self._generator, self._gen_config,
                                      operator, response_log)

        primary_task = self._eval_config.tasks[0]
        score = Evaluator.extract_primary_score(results, str(primary_task))

        logger.info('Trial %d score: %.4f', trial.number, score)
        return score

    def _sample_params(self, trial: Trial) -> Dict[str, Any]:
        """Samples parameters for a trial based on the search_space config."""
        params: Dict[str, Any] = {}

        for name, range_list in self._hpo_config.search_space.items():
            low, high = range_list

            if isinstance(low, float) or isinstance(high, float):
                params[name] = trial.suggest_float(name, float(low),
                                                   float(high))
            elif isinstance(low, int) and isinstance(high, int):
                params[name] = trial.suggest_int(name, low, high)
            else:
                raise TypeError(
                    f"Unsupported type for hyperparameter '{name}'. "
                    'Only int and float ranges are supported.')

        return params
