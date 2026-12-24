"""Judge implementations for providing reward signals.

This module provides a judge that checks answers exactly, an optional one that
asks an LLM, and a mock judge for testing without API dependencies.
"""

import logging
import re
from decimal import Decimal
from typing import Optional, Protocol, runtime_checkable

from openai import OpenAI

from backtracking_llm.rl.config import JudgeConfig
from backtracking_llm.rl.data import Example

logger = logging.getLogger(__name__)

_NUMBER = r'(?<!\d)-?(?:\d+(?:,\d{3})*(?:\.\d+)?|\.\d+)'


@runtime_checkable
class Judge(Protocol):
    """Protocol for judge implementations that score generated text.

    All judges must implement this protocol to be compatible with the RL
    environment and training pipeline.
    """

    def score(self, example: Example, text: str) -> float:
        """Score the quality of generated text.

        Args:
            example: The prompt that the text was generated from.
            text: The generated text to evaluate.

        Returns:
            A float score typically in range [0.0, 10.0]. Higher is better.
        """
        ...


class AnswerJudge:
    """A judge that compares the final answer with the correct one.

    The final answer is the content of the last `\\boxed{}`, or the last number
    if there is none. Numbers are compared by value, other answers as text.
    """

    def score(self, example: Example, text: str) -> float:
        """Returns 10.0 if the final answer is correct, otherwise 0.0.

        Raises:
            ValueError: If the example has no answer.
        """
        if example.answer is None:
            raise ValueError('Checking answers requires an `answer` for every '
                             'prompt. Add them, or configure an LLM `judge`.')

        expected = example.answer.split('####')[-1]
        answer = self._find_answer(text)
        if answer is None:
            return 0.0
        return 10.0 if self._normalize(answer) == self._normalize(
            expected) else 0.0

    def _find_answer(self, text: str) -> Optional[str]:
        """Returns the last boxed text or else the last number, if any."""
        _, marker, boxed = text.rpartition('\\boxed{')
        if marker:
            depth = 1
            for i, character in enumerate(boxed):
                depth += {'{': 1, '}': -1}.get(character, 0)
                if depth == 0:
                    return boxed[:i]
            return None

        numbers = re.findall(_NUMBER, text)
        return numbers[-1] if numbers else None

    def _normalize(self, answer: str) -> Decimal | str:
        """Removes differences in notation that do not change an answer."""
        answer = re.sub(r'\s', '', answer).rstrip('.').casefold()
        number = answer.replace('\\', '').strip('$%')
        if re.fullmatch(_NUMBER, number):
            return Decimal(number.replace(',', ''))
        return answer


class OpenAIJudge:
    """Judge implementation using OpenAI's API.

    This judge sends the prompt and the generated text to an OpenAI model and
    asks for a 1-10 quality rating.

    Attributes:
        config: The JudgeConfig used for initialization.
        client: OpenAI client instance.
        _prompt_template: The formatted prompt template.
    """

    def __init__(self,
                 config: JudgeConfig,
                 prompt_template: Optional[str] = None) -> None:
        """Initialize OpenAI judge.

        Args:
            config: Configuration for the judge, including model selection
                and API parameters.
            prompt_template: The message to send, with the placeholders
                `{prompt}` and `{text}`. If None, a default is used.
        """
        self.config = config

        self.client = OpenAI(
            api_key=config.api_key,
            base_url=config.base_url,
            timeout=config.timeout,
            max_retries=config.max_retries,
        )

        self._prompt_template = prompt_template or self._default_prompt()

    def score(self, example: Example, text: str) -> float:
        """Score text using OpenAI API.

        The client retries connection errors, rate limits and server errors.

        Args:
            example: The prompt that the text was generated from.
            text: Text to evaluate. Must be non-empty.

        Returns:
            Float score between 1.0 and 10.0.

        Raises:
            ValueError: If API response cannot be parsed into a numeric score.
            openai.APIError: If API call fails after all retries.
        """
        if len(text) == 0 or len(text.strip()) == 0:
            logger.warning(
                'Empty text provided to judge, returning minimum score.')
            return 0.0

        prompt = self._prompt_template.format(prompt=example.prompt, text=text)

        response = self.client.chat.completions.create(
            model=self.config.model,
            messages=[{
                'role':
                    'system',
                'content': ('You are a helpful assistant that evaluates'
                            ' text quality. Respond with only a numeric score.')
            }, {
                'role': 'user',
                'content': prompt
            }],
            temperature=0.0)

        content = response.choices[0].message.content
        return self._parse_score(content)

    def _default_prompt(self) -> str:
        """Return the default judge prompt template.

        Returns:
            A prompt template string with {prompt} and {text} placeholders.
        """
        return ('Please evaluate the following response to a prompt on a '
                'scale of 1-10 for correctness, relevance, and coherence. '
                'Respond with only the numeric score.\n\n'
                'Prompt: {prompt}\n\n'
                'Response: {text}\n\n'
                'Score (1-10):')

    def _parse_score(self, response: str | None) -> float:
        """Parse score from API response.

        Handles various response formats:
        - '8.5' -> 8.5
        - 'Score: 7' -> 7.0
        - '8.5 out of 10' -> 8.5
        - 'The score is 9/10' -> 9.0

        Args:
            response: Raw API response string.

        Returns:
            Float score clamped to [1.0, 10.0] range.

        Raises:
            ValueError: If score cannot be parsed.
        """
        if not response:
            raise ValueError('Could not parse numeric score from no response.')

        cleaned = response.strip().lower()

        patterns = [
            r'(\d+(?:\.\d+)?)\s*(?:/|out\s+of)\s*10\b',
            r'(\d+(?:\.\d+)?)',
        ]

        for pattern in patterns:
            match = re.search(pattern, cleaned)
            if match:
                score = float(match.group(1))
                return min(10.0, max(1.0, score))

        raise ValueError('Could not parse numeric score from judge response: '
                         f'  "{response}".')


class MockJudge:
    """Deterministic mock judge for testing without API calls.

    Scores based on simple heuristics that are fast and deterministic:
        - Length scoring (penalizes very short and very long texts)
        - Repetition penalty (penalizes consecutive repeated words)
        - Baseline score of 5.0

    This judge is designed for unit tests and CI environments where
    API calls are expensive or unavailable.

    Attributes:
        base_score: Baseline score for average text.
        repetition_penalty: Penalty factor for repetitive text.
    """

    def __init__(self,
                 base_score: float = 5.0,
                 repetition_penalty: float = 2.0):
        """Initialize mock judge.

        Args:
            base_score: Baseline score for text with no major issues.
            repetition_penalty: Penalty multiplier for repetitive patterns.
        """
        self.base_score = base_score
        self.repetition_penalty = repetition_penalty

    # pylint: disable-next=unused-argument
    def score(self, example: Example, text: str) -> float:
        """Score text deterministically based on heuristics.

        Args:
            example: The prompt that the text was generated from. Ignored.
            text: Text to evaluate.

        Returns:
            Score between 1.0 and 10.0.
        """
        if not text or not text.strip():
            return 1.0

        length = len(text)
        if length < 20:
            length_score = 2.0
        elif length > 1000:
            length_score = 3.0
        else:
            length_score = min(9.0, 3.0 + (length / 100.0))

        words = text.lower().split()
        max_repeat = 1
        current_repeat = 1

        for i in range(1, len(words)):
            if words[i] == words[i - 1]:
                current_repeat += 1
                max_repeat = max(max_repeat, current_repeat)
            else:
                current_repeat = 1

        repetition_factor = max(0.1, 1.0 - (max_repeat - 1) * 0.3)

        raw_score = (length_score + self.base_score) / 2.0 * repetition_factor
        return min(10.0, max(1.0, raw_score))
