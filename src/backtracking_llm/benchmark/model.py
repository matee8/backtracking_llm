"""Integrates the custom backtracking generator with lm-evaluation-harness."""

import hashlib
import json
import logging
from collections import Counter, defaultdict
from typing import Any, Dict, List, Optional, Tuple, cast

from lm_eval.api.instance import Instance
from lm_eval.api.registry import register_model
from lm_eval.models import utils
from lm_eval.models.huggingface import HFLM
from tqdm import tqdm

from backtracking_llm.benchmark.responses import ResponseLog
from backtracking_llm.decision import Operator
from backtracking_llm.generation import Generator

logger = logging.getLogger(__name__)

GENERATION_SETTINGS = ('temperature', 'top_k', 'top_p', 'backtrack_every_n',
                       'max_backtracks_per_position')


def _separates_questions(stop_text: str) -> bool:
    """Checks whether a stop text marks the start of another question.

    Examples are `Question:`, `**Question**:`, the `Q` of BBH, and the empty
    line that lm-eval uses if a task has no stop texts. Others, such as the `.`
    of `triviaqa`, cut out a short answer.
    """
    return (stop_text.startswith('\n\n') or stop_text.rstrip('*').endswith(
        (':', '：', 'Q')))


@register_model('backtracking_lm')
class BacktrackingLM(HFLM):
    """An lm-evaluation-harness model for the backtracking generator.

    This class adapts the custom `Generator` to be compatible with the lm-eval
    framework. It is initialized with a pre-configured `Generator` instance
    and an optional decision `Operator`. Its primary role is to override the
    `generate_until` method to use the backtracking generation logic.
    """

    def __init__(self,
                 generator: Generator,
                 operator: Optional[Operator] = None,
                 seed: int = 0,
                 response_log: Optional[ResponseLog] = None,
                 ignore_question_separators: bool = False,
                 **kwargs) -> None:
        """Initializes the BacktrackingLM.

        Args:
            generator: The pre-configured Generator instance.
            operator: The decision operator for backtracking.
            seed: The seed for choosing tokens.
            response_log: Where to save finished responses. Requests that it
                already contains are not generated again.
            ignore_question_separators: Whether to ignore stop texts such as
                `Question:`. Chat models end their answers themselves, and may
                write these while they reason.
            **kwargs: Additional keyword arguments to pass to the parent HFLM
                class, such as `batch_size` and `enable_thinking`.
        """
        super().__init__(pretrained=generator.model,
                         tokenizer=cast(Any, generator.tokenizer),
                         **kwargs)
        self._generator = generator
        self._operator = operator
        self._seed = seed
        self._response_log = response_log
        self._ignore_question_separators = ignore_question_separators
        logger.info('BacktrackingLM initialized with operator: %s', operator)

    def generate_until(self,
                       requests: List[Instance],
                       disable_tqdm: bool = False) -> List[str]:
        """Generates text for a list of requests using the backtracking
        generator.

        This is the core method called by lm-eval to get model generations.

        Args:
            requests: A list of Instance objects, each containing a context
                string and generation arguments.
            disable_tqdm: Whether to hide the progress bar.

        Returns:
            A list of generated strings, one for each request.

        Raises:
            ValueError: If the generator rejects a setting. No generation error
                is caught, because it would be scored as a wrong answer.
        """
        logger.info('Received %d generation requests.', len(requests))
        records = self._describe_requests(requests)
        responses = [
            self._response_log.get(record) if self._response_log else None
            for record in records
        ]

        unfinished = defaultdict(list)
        for index, record in enumerate(records):
            if responses[index] is None:
                settings = json.dumps(record['settings'])
                unfinished[settings].append(index)

        n_unfinished = sum(len(indices) for indices in unfinished.values())
        with tqdm(total=len(requests),
                  initial=len(requests) - n_unfinished,
                  desc='Generating responses',
                  disable=disable_tqdm) as progress:
            for settings, indices in unfinished.items():
                finished = self._generator.stream_batch(
                    [records[i]['prompt'] for i in indices],
                    batch_size=self.batch_size,
                    operator=self._operator,
                    seeds=[self._get_seed(records[i]) for i in indices],
                    **json.loads(settings))
                for i, result in finished:
                    index = indices[i]
                    responses[index] = result.text
                    if self._response_log:
                        self._response_log.add(records[index], result)
                    progress.update()

        return [
            utils.postprocess_generated_text(
                cast(str, response),
                stop=record['settings']['stop_sequences'],
                think_end_token=None)
            for record, response in zip(records, responses)
        ]

    def _describe_requests(self,
                           requests: List[Instance]) -> List[Dict[str, Any]]:
        """Converts lm-eval requests to records that identify a response.

        Repeated requests get different sample numbers.
        """
        n_samples: Counter[str] = Counter()
        records = []
        for request in requests:
            prompt, request_kwargs = request.args
            gen_kwargs = cast(
                Dict[str, Any],
                utils.normalize_gen_kwargs(request_kwargs, self.max_gen_toks))
            stop_sequences = [s for s in gen_kwargs['until'] if s]
            if self._ignore_question_separators:
                stop_sequences = [
                    s for s in stop_sequences if not _separates_questions(s)
                ]
            settings = {
                'max_new_tokens':
                    gen_kwargs['max_gen_toks'],
                'stop_sequences':
                    stop_sequences,
                'think_end_token':
                    self.think_end_token if self.enable_thinking else None,
            }
            settings.update({
                name: gen_kwargs[name]
                for name in GENERATION_SETTINGS
                if name in gen_kwargs
            })
            key = json.dumps([prompt, settings])
            records.append({
                'prompt': prompt,
                'settings': settings,
                'sample': n_samples[key]
            })
            n_samples[key] += 1
        return records

    def _get_seed(self, record: Dict[str, Any]) -> int:
        """Derives a seed that does not depend on the other requests, so that
        a continued run gives the same responses as an uninterrupted one.
        """
        text = f"{self._seed}:{record['sample']}:{record['prompt']}"
        return int.from_bytes(hashlib.sha256(text.encode()).digest()[:8])

    def loglikelihood(self,
                      requests: List[Instance],
                      disable_tqdm: bool = False) -> List[Tuple[float, bool]]:
        """Rejects tasks that are scored without generating text.

        Raises:
            NotImplementedError: Always, since operators and generation settings
                would have no effect on the score.
        """
        raise NotImplementedError(
            'Tasks that compare the likelihood of given answers, such as '
            'multiple-choice tasks, do not generate text, so backtracking '
            'cannot affect them. Choose a task that generates text.')

    def loglikelihood_rolling(self,
                              requests: List[Instance],
                              disable_tqdm: bool = False) -> List[float]:
        """Rejects tasks that are scored without generating text."""
        raise NotImplementedError(
            'Perplexity tasks do not generate text, so backtracking cannot '
            'affect them. Choose a task that generates text.')
