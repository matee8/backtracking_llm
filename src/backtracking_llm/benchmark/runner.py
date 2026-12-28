"""Provides the main orchestrator for the benchmarking pipeline."""

import json
import logging
from typing import Any, Dict
from pathlib import Path

from backtracking_llm.benchmark import resolution, responses, tasks
from backtracking_llm.benchmark.config import BenchmarkingConfig, HPOConfig
from backtracking_llm.benchmark.evaluator import Evaluator
from backtracking_llm.benchmark.hpo import HyperparameterOptimizer
from backtracking_llm.generation import Generator

logger = logging.getLogger(__name__)


def _save_results_json(data: Dict[str, Any], output_path: Path) -> None:
    """Saves a dictionary to a JSON file, creating parent dirs if needed.

    An interrupted write never leaves an incomplete file at `output_path`.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_name(f'{output_path.name}.tmp')
    with open(temporary_path, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=4, default=str)
    temporary_path.replace(output_path)
    logger.info('Results saved to %s', output_path)


def _check_operator_settings(config: BenchmarkingConfig,
                             operator_name: str) -> None:
    """Creates the operator with its parameters, or with both ends of the
    search space, to find invalid ones.
    """
    operator_cls = resolution.resolve_operator_class(operator_name)
    candidates = [config.operator_params]
    if config.hpo:
        search_space = config.hpo.search_space
        candidates = [
            dict(zip(search_space, values))
            for values in zip(*search_space.values())
        ]

    for params in candidates:
        try:
            operator_cls(**params)
        except (TypeError, ValueError) as e:
            raise ValueError(f'{operator_name} does not accept '
                             f'{params}: {e}') from e


class BenchmarkRunner:
    """Orchestrates the end-to-end benchmarking process."""

    def __init__(self, config: BenchmarkingConfig) -> None:
        """Initializes the BenchmarkRunner.

        Args:
            config: The main configuration object for the entire run.

        Raises:
            ValueError: If `operator_to_tune` is not a valid decision Operator,
                if it rejects its parameters, or if lm-eval cannot score the
                first task for tuning.
        """
        # Fail before the model is loaded and the baseline has run.
        if config.operator_to_tune:
            _check_operator_settings(config, config.operator_to_tune)
            primary_task = str(config.evaluation.tasks[0])
            if config.hpo and primary_task in tasks.EXPORTED_TASKS:
                raise ValueError(f"Cannot tune on '{primary_task}', because "
                                 'only its official tool can score it.')

        self.config = config
        self.generator = Generator.from_pretrained(
            config.model_name_or_path, **{
                'device_map': config.device,
                **config.model_kwargs
            })
        self._output_dir = Path(config.evaluation.output_dir)
        self._run_settings = {
            'model': config.model_name_or_path,
            'model_kwargs': config.model_kwargs,
            'device': config.device,
            'batch_size': config.evaluation.batch_size,
            'seed': config.evaluation.seed,
        }

    def run(self) -> None:
        """Executes the full benchmarking pipeline based on the config."""
        logger.info('--- Starting benchmarking pipeline for model: %s ---',
                    self.config.model_name_or_path)

        if self.config.run_baseline:
            self._run_baseline()

        if self.config.operator_to_tune:
            if self.config.hpo:
                self._run_hpo(self.config.operator_to_tune, self.config.hpo)
            else:
                self._run_single_eval(self.config.operator_to_tune)

        logger.info('--- Benchmarking pipeline finished. ---')

    def _run_baseline(self) -> None:
        """Runs the baseline evaluation without any backtracking."""
        logger.info('--- Step: Running Baseline Evaluation ---')
        evaluator = Evaluator(self.config.evaluation)

        response_log = responses.open_response_log(self._output_dir, 'baseline',
                                                   self._run_settings)
        results = evaluator.run(self.generator,
                                self.config.generation,
                                response_log=response_log)

        # The results file marks the job as finished, so it is written last.
        tasks.export_responses(results, self._output_dir, 'baseline')
        _save_results_json(results, self._output_dir / 'baseline_results.json')
        try:
            primary_task = self.config.evaluation.tasks[0]
            score = Evaluator.extract_primary_score(results, str(primary_task))
            logger.info("Baseline score for task '%s': %.4f", primary_task,
                        score)
        except (KeyError, ValueError, IndexError) as e:
            logger.warning('Could not extract primary score for baseline: %s',
                           e)

    def _run_hpo(self, operator_name: str, hpo_config: HPOConfig) -> None:
        """Runs the hyperparameter optimization process."""
        logger.info('--- Step: Running HPO for Operator: %s ---', operator_name)
        optimizer = HyperparameterOptimizer(hpo_config=hpo_config,
                                            eval_config=self.config.evaluation,
                                            gen_config=self.config.generation,
                                            generator=self.generator,
                                            operator_name=operator_name,
                                            run_settings=self._run_settings)

        study = optimizer.optimize()

        logger.info('HPO finished. Best trial:')
        logger.info('  Value: %.4f', study.best_value)
        logger.info('  Params: %s', study.best_params)

        hpo_results = study.trials_dataframe()
        self._output_dir.mkdir(parents=True, exist_ok=True)
        hpo_results.to_csv(self._output_dir / 'full_results.csv')
        best_results = {
            'best_value': study.best_value,
            'best_params': study.best_params,
            'operator': operator_name,
        }
        _save_results_json(best_results, self._output_dir / 'hpo_results.json')

    def _run_single_eval(self, operator_name: str) -> None:
        """Runs a single evaluation with a specific operator configuration."""
        logger.info('Step: Running Single Evaluation for Operator: %s',
                    operator_name)

        operator_cls = resolution.resolve_operator_class(operator_name)
        operator = operator_cls(**self.config.operator_params)

        evaluator = Evaluator(self.config.evaluation)
        response_log = responses.open_response_log(
            self._output_dir,
            operator_name,
            self._run_settings,
            operator=operator_name,
            operator_params=self.config.operator_params)
        results = evaluator.run(self.generator, self.config.generation,
                                operator, response_log)

        # The results file marks the job as finished, so it is written last.
        tasks.export_responses(results, self._output_dir, operator_name)
        _save_results_json(results,
                           self._output_dir / f'{operator_name}_eval.json')
