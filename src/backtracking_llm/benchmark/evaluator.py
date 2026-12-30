"""Provides a stateless wrapper for running lm-eval."""

import copy
import logging
from typing import Any, Dict, List, Optional

import lm_eval

from backtracking_llm.benchmark import tasks
from backtracking_llm.benchmark.config import EvaluationConfig, GenerationConfig
from backtracking_llm.benchmark.model import BacktrackingLM
from backtracking_llm.benchmark.responses import ResponseLog
from backtracking_llm.decision import Operator
from backtracking_llm.generation import Generator

logger = logging.getLogger(__name__)


class _SelectedQuestions(Dict[str, List[int]]):
    """The question numbers of each task.

    lm-eval calls `get` for each task before generation starts, and would use
    every question of a task that is missing.
    """

    # lm-eval passes a default.
    def get(  # ty: ignore[incompatible-method-override]
            self,
            key: str,
            default: Optional[List[int]] = None  # noqa: ARG002
    ) -> List[int]:
        """Returns the question numbers of a task.

        Raises:
            ValueError: If the task is missing.
        """
        if key not in self:
            raise ValueError(f"`samples` has no question numbers for '{key}', "
                             f'only for {list(self)}')
        return self[key]


class Evaluator:
    """A wrapper for running a single evaluation using lm-eval."""

    def __init__(self, config: EvaluationConfig) -> None:
        """Initializes the evaluator."""
        self.config = config

    def run(self,
            generator: Generator,
            generation_config: GenerationConfig,
            operator: Optional[Operator] = None,
            response_log: Optional[ResponseLog] = None) -> Dict[str, Any]:
        """Executes a single evaluation run.

        Args:
            generator: The generator instance to use for the evaluation.
            generation_config: The parameters for text generation.
            operator: The decision operator to use. If None, a baseline run
                without backtracking is performed.
            response_log: Where to save finished responses. Requests that it
                already contains are not generated again.

        Returns:
            A dictionary containing the full evaluation results from lm-eval.

        Raises:
            ValueError: If `samples` is set but does not contain every task.
        """
        logger.info('Starting evaluation for tasks: %s', self.config.tasks)

        samples = None
        if self.config.samples is not None:
            # lm-eval saves wrong question numbers if they are not sorted.
            samples = _SelectedQuestions({
                task: sorted(set(numbers))
                for task, numbers in self.config.samples.items()
            })

        lm = BacktrackingLM(
            generator=generator,
            operator=operator,
            seed=self.config.seed,
            response_log=response_log,
            ignore_question_separators=self.config.apply_chat_template,
            batch_size=self.config.batch_size,
            enable_thinking=self.config.enable_thinking,
            think_end_token=self.config.think_end_token)

        gen_kwargs = {
            'max_gen_toks':
                generation_config.max_new_tokens,
            'do_sample':
                generation_config.temperature > 0,
            'temperature':
                generation_config.temperature,
            'top_k':
                generation_config.top_k,
            'top_p':
                generation_config.top_p,
            'backtrack_every_n':
                generation_config.backtrack_every_n,
            'max_backtracks_per_position':
                generation_config.max_backtracks_per_position,
        }
        # Saved responses are only found again if their settings are the same,
        # and older ones do not contain this setting.
        if generation_config.presence_penalty != 0:
            gen_kwargs['presence_penalty'] = generation_config.presence_penalty

        own_tasks = dict(tasks.EXPORTED_TASKS)
        if self.config.apply_chat_template:
            own_tasks.update(tasks.CHAT_TASKS)
            if self.config.enable_thinking:
                # The answer follows an empty line after the reasoning, so the
                # stop text `\n` of some tasks would leave it empty.
                gen_kwargs['until'] = []

        results = lm_eval.simple_evaluate(
            model=lm,
            # Tasks are copied, because lm-eval writes `gen_kwargs` into them.
            tasks=[
                copy.deepcopy(
                    own_tasks.get(task, task) if isinstance(task, str) else task
                ) for task in self.config.tasks
            ],
            limit=self.config.limit,
            samples=samples,
            num_fewshot=self.config.num_fewshot,
            apply_chat_template=self.config.apply_chat_template,
            batch_size=self.config.batch_size,
            random_seed=self.config.seed,
            numpy_random_seed=self.config.seed,
            torch_random_seed=self.config.seed,
            confirm_run_unsafe_code=True,
            gen_kwargs=gen_kwargs)

        logger.info('Evaluation finished.')
        return results

    @staticmethod
    def extract_primary_score(results: Dict[str, Any], task_name: str) -> float:
        """Extracts the primary score from an lm-eval results dictionary.

        Args:
            results: The complete results dictionary from `simple_evaluate`.
            task_name: The name of the task to extract the score from.

        Returns:
            The float value of the primary metric.

        Raises:
            ValueError: If the results dictionary is invalid or the task is
                not found.
            KeyError: If no standard accuracy metric is found for the task.
        """
        if 'results' not in results or task_name not in results['results']:
            raise ValueError(f"Task '{task_name}' not found in results.")

        task_results = results['results'][task_name]
        metric_keys = [
            'acc_norm,none',
            'acc,none',
            'exact_match,none',
            'exact_match,custom-extract',
            'pass@1,create_test',
            'bleu,none',
            'rouge2,none',
            'exact_match,strict-match',
        ]

        for key in metric_keys:
            if key in task_results:
                return float(task_results[key])

        raise KeyError(
            f"No standard primary metric found for task '{task_name}'. "
            f'Available metrics: {list(task_results.keys())}')
