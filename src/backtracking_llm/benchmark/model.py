"""Integrates the custom backtracking generator with lm-evaluation-harness."""

import logging
from typing import List, Optional, Tuple

from lm_eval.api.instance import Instance
from lm_eval.api.registry import register_model
from lm_eval.models import utils
from lm_eval.models.huggingface import HFLM

from backtracking_llm.decision import Operator
from backtracking_llm.generation import Generator

logger = logging.getLogger(__name__)

GENERATION_SETTINGS = ('temperature', 'top_k', 'top_p', 'backtrack_every_n',
                       'max_backtracks_per_position')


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
                 **kwargs) -> None:
        """Initializes the BacktrackingLM.

        Args:
            generator: The pre-configured Generator instance.
            operator: The decision operator for backtracking.
            **kwargs: Additional keyword arguments to pass to the parent HFLM
                class, such as `enable_thinking` and `think_end_token`.
        """
        super().__init__(pretrained=generator.model,
                         tokenizer=generator.tokenizer,
                         **kwargs)
        self._generator = generator
        self._operator = operator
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
            disable_tqdm: Whether to disable the progress bar (ignored, as
                generation is not batched in this implementation).

        Returns:
            A list of generated strings, one for each request.

        Raises:
            ValueError: If the generator rejects a setting. No generation error
                is caught, because it would be scored as a wrong answer.
        """
        logger.info('Received %d generation requests.', len(requests))
        results = []

        for request in requests:
            context, request_kwargs = request.args
            gen_kwargs = utils.normalize_gen_kwargs(request_kwargs,
                                                    self.max_gen_toks)
            settings = {
                name: gen_kwargs[name]
                for name in GENERATION_SETTINGS
                if name in gen_kwargs
            }
            stop_sequences = [s for s in gen_kwargs['until'] if s]
            text = self._generator.generate(
                prompt=context,
                operator=self._operator,
                max_new_tokens=gen_kwargs['max_gen_toks'],
                stop_sequences=stop_sequences,
                think_end_token=(self.think_end_token
                                 if self.enable_thinking else None),
                **settings)
            results.append(
                utils.postprocess_generated_text(text,
                                                 stop=stop_sequences,
                                                 think_end_token=None))

        return results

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
