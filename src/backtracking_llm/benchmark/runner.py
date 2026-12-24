"""Provides the main orchestrator for the benchmarking pipeline."""

import json
import logging
from typing import Any, Dict
from pathlib import Path

from backtracking_llm.benchmark import resolution, tasks
from backtracking_llm.benchmark.config import BenchmarkingConfig
from backtracking_llm.benchmark.evaluator import Evaluator
from backtracking_llm.benchmark.hpo import HyperparameterOptimizer
from backtracking_llm.benchmark.responses import ResponseLog
from backtracking_llm.decision import Never
from backtracking_llm.generation import Generator

logger = logging.getLogger(__name__)


def _sanitize_for_json(data: Any) -> Any:
    """Recursively sanitizes a data structure to make it JSON serializable."""
    if isinstance(data, (int, float, str, bool, type(None))):
        return data
    if isinstance(data, dict):
        return {str(k): _sanitize_for_json(v) for k, v in data.items()}
    if isinstance(data, (list, tuple)):
        return [_sanitize_for_json(item) for item in data]

    return str(data)


def _save_results_json(data: Dict[str, Any], output_path: Path) -> None:
    """Saves a dictionary to a JSON file, creating parent dirs if needed."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sanitized_data = _sanitize_for_json(data)
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(sanitized_data, f, indent=4)
    logger.info('Results saved to %s', output_path)


class BenchmarkRunner:
    """Orchestrates the end-to-end benchmarking process."""

    def __init__(self, config: BenchmarkingConfig) -> None:
        """Initializes the BenchmarkRunner.

        Args:
            config: The main configuration object for the entire run.

        Raises:
            ValueError: If `operator_to_tune` is not a valid decision Operator,
                or if lm-eval cannot score the first task for tuning.
        """
        # Fail before the model is loaded and the baseline has run.
        if config.operator_to_tune:
            resolution.resolve_operator_class(config.operator_to_tune)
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
                self._run_hpo()
            else:
                self._run_single_eval()

        logger.info('--- Benchmarking pipeline finished. ---')

    def _run_baseline(self) -> None:
        """Runs the baseline evaluation without any backtracking."""
        logger.info('--- Step: Running Baseline Evaluation ---')
        evaluator = Evaluator(self.config.evaluation)
        baseline_operator = Never()

        response_log = ResponseLog(
            self._output_dir / 'responses' / 'baseline.jsonl',
            self._run_settings)
        results = evaluator.run(self.generator, self.config.generation,
                                baseline_operator, response_log)

        if results:
            _save_results_json(results,
                               self._output_dir / 'baseline_results.json')
            tasks.export_responses(results, self._output_dir, 'baseline')
            try:
                primary_task = self.config.evaluation.tasks[0]
                score = Evaluator.extract_primary_score(results,
                                                        str(primary_task))
                logger.info("Baseline score for task '%s': %.4f", primary_task,
                            score)
            except (KeyError, ValueError, IndexError) as e:
                logger.warning(
                    'Could not extract primary score for baseline: %s', e)
        else:
            logger.error('Baseline evaluation failed to produce results.')

    def _run_hpo(self) -> None:
        """Runs the hyperparameter optimization process."""
        if not self.config.hpo or not self.config.operator_to_tune:
            return

        logger.info('--- Step: Running HPO for Operator: %s ---',
                    self.config.operator_to_tune)
        optimizer = HyperparameterOptimizer(
            hpo_config=self.config.hpo,
            eval_config=self.config.evaluation,
            gen_config=self.config.generation,
            generator=self.generator,
            operator_name=self.config.operator_to_tune,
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
            'operator': self.config.operator_to_tune,
        }
        _save_results_json(best_results, self._output_dir / 'hpo_results.json')

    def _run_single_eval(self) -> None:
        """Runs a single evaluation with a specific operator configuration."""
        op_name = self.config.operator_to_tune
        if not op_name:
            return

        logger.info('Step: Running Single Evaluation for Operator: %s', op_name)

        operator_cls = resolution.resolve_operator_class(op_name)
        operator = operator_cls(**self.config.operator_params)

        evaluator = Evaluator(self.config.evaluation)
        response_log = ResponseLog(
            self._output_dir / 'responses' / f'{op_name}.jsonl', {
                **self._run_settings, 'operator': op_name,
                'operator_params': self.config.operator_params
            })
        results = evaluator.run(self.generator, self.config.generation,
                                operator, response_log)

        _save_results_json(results, self._output_dir / f'{op_name}_eval.json')
        tasks.export_responses(results, self._output_dir, op_name)
