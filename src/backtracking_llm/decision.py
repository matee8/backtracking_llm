"""Defines the decision functions.

This module defines the core logic for determining when to backtrack during text
generation process. Decision functions are callable objects that evaluate the
model's output at a given step and return an integer value.
"""

# pylint: disable=unused-argument

import itertools
import logging
import math
from typing import (List, Optional, Protocol, runtime_checkable, Set, Tuple,
                    TypeVar)

import torch
from torch import Tensor

logger = logging.getLogger(__name__)

_T = TypeVar('_T')


def _remove_last(items: List[_T], n: int) -> List[_T]:
    """Removes up to `n` items from the end of a list and returns them."""
    start = max(0, len(items) - n)
    removed = items[start:]
    del items[start:]
    return removed


@runtime_checkable
class Operator(Protocol):
    """A protocol for decision functions"""

    def __call__(self, logits: Tensor, probabilities: Tensor, position: int,
                 token: str) -> int:
        """Determines whether to backtrack based on the latest generated token.

        Args:
            logits: The raw logits from the model for the current token.
            probabilities: The probabilities for the current token.
            position: The position of the chosen token.
            token: The string representation of the chosen token.

        Returns:
            0, if backtracking should not occur, otherwise, the number of tokens
            that should be truncated. The request may be ignored, so operators
            should only revert their state when `backtrack` is called.
        """
        ...

    def backtrack(self, n_tokens: int) -> None:
        """Called when tokens are removed from the generation.

        Operators with internal state should revert their state as if
        the last n_tokens were never generated. Stateless operators
        can leave this method empty.

        Args:
            n_tokens: Number of tokens removed from the end.
        """

    def reset(self) -> None:
        """Called when a new generation starts.

        Operators with internal state should return to their initial state.
        Stateless operators can leave this method empty.
        """


class Never:
    """A simple operator that never backtracks.

    Used for testing purposes.
    """

    def __call__(self, logits: Tensor, probabilities: Tensor, position: int,
                 token: str) -> int:
        """Always returns 0, indicating no backtracking should occur."""
        return 0

    def backtrack(self, n_tokens: int) -> None:
        pass

    def reset(self) -> None:
        pass


class ProbabilityThreshold:
    """An operator that backtracks if a token's probability is too low.

    Attributes:
        min_probability: The probability threshold below which backtracking is
            triggered.
        backtrack_count: The number of tokens to backtrack if the condition
            is met.
    """

    def __init__(self,
                 min_probability: float = 0.05,
                 backtrack_count: int = 1) -> None:
        """Initializes the ProbabilityThreshold operator.

        Args:
            min_probability: The probability threshold. Must be a value
                strictly between 0.0 and 1.0.
            backtrack_count: The number of tokens to remove when backtracking.
                Must be a positive integer.

        Raises:
            ValueError: If `min_probability` is not between 0.0 and 1.0, or if
                `backtrack_count` is not positive.
        """
        if not 0.0 < min_probability < 1.0:
            raise ValueError('`min_probability` must be between 0.0 and 1.0')

        if backtrack_count < 1:
            raise ValueError('`backtrack_count` must be positive')

        self.min_probability = min_probability
        self.backtrack_count = backtrack_count

    def __call__(self, logits: Tensor, probabilities: Tensor, position: int,
                 token: str) -> int:
        """Implements the Operator protocol by checking whether the last chosen
        token's probability is below the pre-configured threshold.
        """
        if not 0 <= position < probabilities.shape[0]:
            logger.warning(
                'Chosen token position %d is out of bounds for '
                'probability tensor of size %d.', position,
                probabilities.shape[0])
            return 0

        if probabilities[position].item() < self.min_probability:
            return self.backtrack_count

        return 0

    def backtrack(self, n_tokens: int) -> None:
        pass

    def reset(self) -> None:
        pass

    def __repr__(self) -> str:
        """Returns an executable representation of the operator."""
        return (f'ProbabilityThreshold(min_probability={self.min_probability!r}'
                f', backtrack_count={self.backtrack_count!r})')

    def __eq__(self, other: object, /) -> bool:
        """Checks if two ProbabilityThreshold operators are equal."""
        if not isinstance(other, ProbabilityThreshold):
            return NotImplemented
        return ((self.min_probability,
                 self.backtrack_count) == (other.min_probability,
                                           other.backtrack_count))

    def __hash__(self) -> int:
        """Computes a hash based on the operator's configuration."""
        return hash((self.min_probability, self.backtrack_count))


class EntropyThreshold:
    """An operator that backtracks when the entropy of the probabilities is too
    high.

    Attributes:
        max_entropy: The entropy threshold above which backtracking is
            triggered.
        backtrack_count: The number of tokens to backtrack if the condition
            is met.
    """

    def __init__(self,
                 max_entropy: float = 0.2,
                 backtrack_count: int = 2) -> None:
        """Initializes the EntropyThreshold operator.

        Args:
            max_entropy: The entropy threshold. Must be a non-negative number.
            backtrack_count: The number of tokens to remove when backtracking.
                Must be a positive integer.

        Raises:
            ValueError: If `max_entropy` is negative, or if `backtrack_count` is
                not positive.
        """
        if max_entropy < 0.0:
            raise ValueError('`max_entropy` must be non-negative')

        if backtrack_count < 1:
            raise ValueError('`backtrack_count` must be positive')

        self.max_entropy = max_entropy
        self.backtrack_count = backtrack_count

    def __call__(self, logits: Tensor, probabilities: Tensor, position: int,
                 token: str) -> int:
        """Implements the Operator protocol by checking whether the probability
        distribution's entropy is above a pre-configured threshold.
        """
        non_zero_probabilities = probabilities[probabilities > 0]

        entropy = -(non_zero_probabilities * non_zero_probabilities.log()).sum()

        if entropy.item() > self.max_entropy:
            return self.backtrack_count

        return 0

    def backtrack(self, n_tokens: int) -> None:
        pass

    def reset(self) -> None:
        pass

    def __repr__(self) -> str:
        """Returns an executable representation of the operator."""
        return (f'EntropyThreshold(max_entropy={self.max_entropy!r}, '
                f'backtrack_count={self.backtrack_count!r})')

    def __eq__(self, other: object, /) -> bool:
        """Checks if two EntropyThreshold operators are equal."""
        if not isinstance(other, EntropyThreshold):
            return NotImplemented
        return ((self.max_entropy,
                 self.backtrack_count) == (other.max_entropy,
                                           other.backtrack_count))

    def __hash__(self) -> int:
        """Computes a hash based on the operator's configuration."""
        return hash((self.max_entropy, self.backtrack_count))


class ProbabilityMargin:
    """An operator that backtracks if the confidence margin is too small.

    Attributes:
        min_margin: The minimum required difference between the top two
            probabilities. If the actual difference is smaller, backtracking is
            triggered.
        backtrack_count: The number of tokens to backtrack if the condition is
            met.
    """

    def __init__(self,
                 min_margin: float = 0.05,
                 backtrack_count: int = 1) -> None:
        """Initializes the ProbabilityMargin operator.

        Args:
            min_margin: The minimum required difference between the top two
                probabilities. Must be a value between 0.0 and 1.0.
            backtrack_count: The number of tokens to remove when backtracking.
                Must be a positive integer.

        Raises:
            ValueError: If `min_margin` is not between 0.0 and 1.0, or if
                `backtrack_count` is not positive.
        """
        if not 0.0 <= min_margin <= 1.0:
            raise ValueError('`min_margin` must be between 0.0 and 1.0')

        if backtrack_count < 1:
            raise ValueError('`backtrack_count` must be positive')

        self.min_margin = min_margin
        self.backtrack_count = backtrack_count

    def __call__(self, logits: Tensor, probabilities: Tensor, position: int,
                 token: str) -> int:
        """Implements the Operator protocol by checking whether the margin
        between the top two probabilities is below a pre-configured threshold.
        """
        if probabilities.shape[0] < 2:
            logger.warning(
                'Cannot calculate margin between top 2 probabilities for a '
                'distribution with fewer than 2 elements, got %d.',
                probabilities.shape[0])
            return 0

        top_probabilities, _ = torch.topk(probabilities, k=2)

        difference = top_probabilities[0] - top_probabilities[1]

        if difference.item() < self.min_margin:
            return self.backtrack_count

        return 0

    def backtrack(self, n_tokens: int) -> None:
        pass

    def reset(self) -> None:
        pass

    def __repr__(self) -> str:
        """Returns an executable representation of the operator."""
        return (f'ProbabilityMargin(min_margin={self.min_margin!r}, '
                f'backtrack_count={self.backtrack_count!r})')

    def __eq__(self, other: object, /) -> bool:
        """Checks if two ProbabilityMargin operators are equal."""
        if not isinstance(other, ProbabilityMargin):
            return NotImplemented
        return ((self.min_margin,
                 self.backtrack_count) == (other.min_margin,
                                           other.backtrack_count))

    def __hash__(self) -> int:
        """Computes a hash based on the operator's configuration."""
        return hash((self.min_margin, self.backtrack_count))


class ProbabilityDrop:
    """An operator that backtracks if the token confidence drops too sharply.

    Attributes:
        max_drop: The maximum allowed relative drop in probability.
        backtrack_count: The number of tokens to backtrack if the condition is
            met.
        _history: Internal state to store the probability of every token.
    """

    def __init__(self, max_drop: float = 0.8, backtrack_count: int = 1) -> None:
        """Initializes the ProbabilityDrop operator.

        Args:
            max_drop: The maximum allowed relative drop. E.g., a value of 0.8
                means a backtrack is triggered if the new probability is less
                than 20% (1.0 - 0.8) of the previous probability. Must be a
                number between 0.0 and 1.0
            backtrack_count: The number of tokens to remove when backtracking.
                Must be a positive number.

        Raises:
            ValueError: If `max_drop` is not between 0.0 and 1.0, or if
                `backtrack_count` is not positive.
        """
        if not 0.0 <= max_drop <= 1.0:
            raise ValueError('`max_drop` must be between 0.0 and 1.0')

        if backtrack_count < 1:
            raise ValueError('`backtrack_count` must be positive')

        self.max_drop = max_drop
        self.backtrack_count = backtrack_count
        self._history: List[Optional[float]] = []

    def __call__(self, logits: Tensor, probabilities: Tensor, position: int,
                 token: str) -> int:
        """Implements the Operator protocol by comparing the the current token's
        probability to the previous one.
        """
        if not 0 <= position < probabilities.shape[0]:
            logger.warning(
                'Chosen token position %d is out of bounds for '
                'probability tensor of size %d.', position,
                probabilities.shape[0])
            self._history.append(None)
            return 0

        current_probability = probabilities[position].item()
        backtrack = False

        last_probability = self._history[-1] if self._history else None
        if last_probability is not None:
            threshold = last_probability * (1.0 - self.max_drop)
            if current_probability < threshold:
                backtrack = True

        self._history.append(current_probability)

        return self.backtrack_count if backtrack else 0

    def backtrack(self, n_tokens: int) -> None:
        """Remove the last n probabilities from the history."""
        _remove_last(self._history, n_tokens)

    def reset(self) -> None:
        """Forget all probabilities."""
        self._history.clear()

    def __repr__(self) -> str:
        """Returns an executable representation of the operator."""
        return (f'ProbabilityDrop(max_drop={self.max_drop!r}, '
                f'backtrack_count={self.backtrack_count!r})')

    def __eq__(self, other: object, /) -> bool:
        """Checks if two ProbabilityDrop operators are equal."""
        if not isinstance(other, ProbabilityDrop):
            return NotImplemented
        return ((self.max_drop,
                 self.backtrack_count) == (other.max_drop,
                                           other.backtrack_count))

    def __hash__(self) -> int:
        """Computes a hash based on the operator's configuration."""
        return hash((self.max_drop, self.backtrack_count))


class ProbabilityTrend:
    """An operator that backtracks if the confidence drops below a historical
    average.

    Attributes:
        window_size: The maximum number of recent probabilities to average.
        drop_threshold: A ratio used to check against the historical mean.
            A backtrack is triggered if the current probability is less than
            `mean * relative_drop_threshold`.
        backtrack_count: The number of tokens to backtrack if the condition is
            met.
        _history: Internal state to store the probability of every token.
    """

    def __init__(self,
                 window_size: int = 10,
                 drop_threshold: float = 0.5,
                 backtrack_count: int = 1) -> None:
        """Initializes the ProbabilityTrend operator.

        Args:
            window_size: The size of the historical probability window. Must be
                at least 2.
            drop_threshold: The relative threshold for the drop. E.g., a value
                of 0.5 means backtrack is triggered if the current probability
                is less than 50% of the historical average. Must be a value
                between 0.0 and 1.0.
            backtrack_count: The number of tokens to remove when backtracking.
                Must be a positive integer.

        Raises:
            ValueError: If `window_size` is less than 2, `drop_threshold` is not
                between 0.0 and 1.0, or `backtrack_count` is not positive.
        """
        if window_size < 2:
            raise ValueError('`window_size` must be at least 2')

        if not 0.0 < drop_threshold < 1.0:
            raise ValueError('`drop_threshold` must be between 0.0 and 1.0')

        if backtrack_count < 1:
            raise ValueError('`backtrack_count` must be positive')

        self.window_size = window_size
        self.drop_threshold = drop_threshold
        self.backtrack_count = backtrack_count
        self._history: List[Optional[float]] = []

    def __call__(self, logits: Tensor, probabilities: Tensor, position: int,
                 token: str) -> int:
        """Implements the Operator protocol by checking if the current
        probability has dropped below a historical trend.
        """
        if not 0 <= position < probabilities.shape[0]:
            logger.warning(
                'Chosen token position %d is out of bounds for '
                'probability tensor of size %d.', position,
                probabilities.shape[0])
            self._history.append(None)
            return 0

        current_probability = probabilities[position].item()
        backtrack = False

        window = [p for p in self._history[-self.window_size:] if p is not None]
        if len(window) >= self.window_size // 2:
            historical_mean = sum(window) / len(window)
            threshold = historical_mean * self.drop_threshold

            if current_probability < threshold:
                backtrack = True

        self._history.append(current_probability)

        return self.backtrack_count if backtrack else 0

    def backtrack(self, n_tokens: int) -> None:
        """Remove the last n probabilities from the history."""
        _remove_last(self._history, n_tokens)

    def reset(self) -> None:
        """Forget all probabilities."""
        self._history.clear()

    def __repr__(self) -> str:
        """Returns an executable representation of the operator."""
        return (f'ProbabilityTrend(window_size={self.window_size!r}, '
                f'drop_threshold={self.drop_threshold!r}, '
                f'backtrack_count={self.backtrack_count!r})')

    def __eq__(self, other: object, /) -> bool:
        """Checks if two ProbabilityTrend operators are equal."""
        if not isinstance(other, ProbabilityTrend):
            return NotImplemented
        return ((self.window_size, self.drop_threshold,
                 self.backtrack_count) == (other.window_size,
                                           other.drop_threshold,
                                           other.backtrack_count))

    def __hash__(self) -> int:
        """Computes a hash based on the operator's configuration."""
        return hash(
            (self.window_size, self.drop_threshold, self.backtrack_count))


class Repetition:
    """An operator that backtracks on excessive consecutive token repetitions.

    Attributes:
        max_repetitions: The maximum number of consecutive repetitions allowed.
        _tokens: Internal state to store every token.
    """

    def __init__(self, max_repetitions: int = 3) -> None:
        """Initializes the Repetition operator.

        Args:
            max_repetitions: The maximum number of consecutive repetitions
                allowed before triggering a backtrack. Must be a positive
                integer.

        Raises:
            ValueError: If `max_repetitions` is not positive.
        """
        if max_repetitions < 1:
            raise ValueError('`max_repetitions` must be positive')

        self.max_repetitions = max_repetitions
        self._tokens: List[str] = []

    def __call__(self, logits: Tensor, probabilities: Tensor, position: int,
                 token: str) -> int:
        """Implements the Operator protocol by checking for and counting
        consecutive token repetitions.
        """
        self._tokens.append(token)
        repeat_count = sum(1 for _ in itertools.takewhile(
            lambda previous: previous == token, reversed(self._tokens)))

        return repeat_count if repeat_count > self.max_repetitions else 0

    def backtrack(self, n_tokens: int) -> None:
        """Remove the last n tokens from the history."""
        _remove_last(self._tokens, n_tokens)

    def reset(self) -> None:
        """Forget all tokens."""
        self._tokens.clear()

    def __repr__(self) -> str:
        """Returns an executable representation of the operator."""
        return (f'Repetition(max_repetitions={self.max_repetitions!r})')

    def __eq__(self, other: object, /) -> bool:
        """Checks if two Repetition operators are equal."""
        if not isinstance(other, Repetition):
            return NotImplemented
        return (self.max_repetitions) == (other.max_repetitions)

    def __hash__(self) -> int:
        """Computes a hash based on the operator's configuration."""
        return hash((self.max_repetitions))


class NGramOverlap:
    """An operator that bactracks when a sequence of tokens is repeated.

    Attributes:
        ngram_size: The size of the token sequences to track.
        backtrack_count: THe number of tokens to remove upon detecting a repeat.
        _tokens: Internal state to store every token.
        _seen_ngrams: A set containing all unique n-grams encountered so far.
        _new_ngrams: The n-gram each token added to `_seen_ngrams`, or None.
    """

    def __init__(self, ngram_size: int = 4, backtrack_count: int = 1) -> None:
        """Initializes the NGramOverlap operator.

        Args:
            ngram_size: The size of the n-gram to check for repetitions. Must be
                an integer greater than 1.
            backtrack_count: The number of tokens to remove when a repetition is
                found. Must be a positive integer.

        Raises:
            ValueError: If `ngram_size` is not greater than 1 or if
                `backtrack_count` is not positive.
        """
        if ngram_size < 2:
            raise ValueError('`ngram_size` must be greater than 1')

        if backtrack_count < 1:
            raise ValueError('`backtrack_count` must be positive')

        self.ngram_size = ngram_size
        self.backtrack_count = backtrack_count
        self._tokens: List[str] = []
        self._seen_ngrams: Set[Tuple[str, ...]] = set()
        self._new_ngrams: List[Optional[Tuple[str, ...]]] = []

    def __call__(self, logits: Tensor, probabilities: Tensor, position: int,
                 token: str) -> int:
        """Implements the Operator protocol by checking if the latest n-gram has
        been seen before.
        """
        self._tokens.append(token)

        if len(self._tokens) < self.ngram_size:
            self._new_ngrams.append(None)
            return 0

        current_ngram = tuple(self._tokens[-self.ngram_size:])

        if current_ngram in self._seen_ngrams:
            self._new_ngrams.append(None)
            return self.backtrack_count

        self._new_ngrams.append(current_ngram)
        self._seen_ngrams.add(current_ngram)
        return 0

    def backtrack(self, n_tokens: int) -> None:
        """Remove the last n tokens and the n-grams they added."""
        _remove_last(self._tokens, n_tokens)
        self._seen_ngrams.difference_update(
            _remove_last(self._new_ngrams, n_tokens))

    def reset(self) -> None:
        """Forget all tokens and n-grams."""
        self._tokens.clear()
        self._seen_ngrams.clear()
        self._new_ngrams.clear()

    def __repr__(self) -> str:
        """Returns an executable representation of the operator."""
        return (f'NGramOverlap(ngram_size={self.ngram_size!r}, '
                f'backtrack_count={self.backtrack_count!r})')

    def __eq__(self, other: object, /) -> bool:
        """Checks if two NGramOverlap operators are equal."""
        if not isinstance(other, NGramOverlap):
            return NotImplemented
        return ((self.ngram_size,
                 self.backtrack_count) == (other.ngram_size,
                                           other.backtrack_count))

    def __hash__(self) -> int:
        """Computes a hash based on the operator's configuration."""
        return hash((self.ngram_size, self.backtrack_count))


class LogitThreshold:
    """An operator that backtracks if a token's logit is too low.

    Attributes:
        min_logit: The logit threshold below which backtracking is triggered.
        backtrack_count: The number of tokens to backtrack if the condition
            is met.
    """

    def __init__(self,
                 min_logit: float = -20.0,
                 backtrack_count: int = 1) -> None:
        """Initializes the LogitThreshold operator.

        Args:
            min_logit: The logit threshold.
            backtrack_count: The number of tokens to remove when backtracking.
                Must be a positive integer.

        Raises:
            ValueError: If `backtrack_count` is not positive.
        """
        if backtrack_count < 1:
            raise ValueError('`backtrack_count` must be positive')

        self.min_logit = min_logit
        self.backtrack_count = backtrack_count

    def __call__(self, logits: Tensor, probabilities: Tensor, position: int,
                 token: str) -> int:
        """Implements the Operator protocol by checking whether the last chosen
        token's logit is below the pre-configured threshold.
        """
        if not 0 <= position < logits.shape[0]:
            logger.warning(
                'Chosen token position %d is out of bounds for '
                'logits tensor of size %d.', position, logits.shape[0])
            return 0

        if logits[position].item() < self.min_logit:
            return self.backtrack_count

        return 0

    def backtrack(self, n_tokens: int) -> None:
        pass

    def reset(self) -> None:
        pass

    def __repr__(self) -> str:
        """Returns an executable representation of the operator."""
        return (f'LogitThreshold(min_logit={self.min_logit!r}, '
                f'backtrack_count={self.backtrack_count!r})')

    def __eq__(self, other: object, /) -> bool:
        """Checks if two LogitThreshold operators are equal."""
        if not isinstance(other, LogitThreshold):
            return NotImplemented
        return ((self.min_logit,
                 self.backtrack_count) == (other.min_logit,
                                           other.backtrack_count))

    def __hash__(self) -> int:
        """Computes a hash based on the operator's configuration."""
        return hash((self.min_logit, self.backtrack_count))


class CycleRepetition:
    """An operator that backtracks when the generation is stuck in a loop.

    A loop is a sequence of tokens, the cycle, that repeats without a gap. The
    first cycle is kept and everything after it is removed.

    Attributes:
        max_repetitions: The number of times a cycle may be repeated.
        min_loop_length: The number of tokens from which a loop is long enough
            to trigger backtracking.
        max_cycle_length: The length of the longest cycle to look for.
        _tokens: Internal state to store every token.
    """

    def __init__(self,
                 max_repetitions: int = 3,
                 min_loop_length: int = 32,
                 max_cycle_length: int = 256) -> None:
        """Initializes the CycleRepetition operator.

        Args:
            max_repetitions: The number of times a cycle may be repeated after
                it first occurs. Must be a positive integer.
            min_loop_length: The minimum number of tokens in a loop, including
                the first cycle. It keeps short repeats that are common in math
                and code, such as the zeros of a large number. Must be a
                positive integer.
            max_cycle_length: The length of the longest cycle to look for. Must
                be a positive integer.

        Raises:
            ValueError: If an argument is not positive.
        """
        if max_repetitions < 1:
            raise ValueError('`max_repetitions` must be positive')

        if min_loop_length < 1:
            raise ValueError('`min_loop_length` must be positive')

        if max_cycle_length < 1:
            raise ValueError('`max_cycle_length` must be positive')

        self.max_repetitions = max_repetitions
        self.min_loop_length = min_loop_length
        self.max_cycle_length = max_cycle_length
        self._tokens: List[str] = []

    def __call__(self, logits: Tensor, probabilities: Tensor, position: int,
                 token: str) -> int:
        """Implements the Operator protocol by checking if the latest tokens
        repeat the tokens before them.
        """
        self._tokens.append(token)

        for cycle_length in range(1, self.max_cycle_length + 1):
            min_repeated = max(self.max_repetitions * cycle_length,
                               self.min_loop_length - cycle_length)
            if self._repeats(cycle_length, min_repeated):
                return self._count_repeated(cycle_length)

        return 0

    def backtrack(self, n_tokens: int) -> None:
        """Remove the last n tokens from the history."""
        _remove_last(self._tokens, n_tokens)

    def reset(self) -> None:
        """Forget all tokens."""
        self._tokens.clear()

    def __repr__(self) -> str:
        """Returns an executable representation of the operator."""
        return (f'CycleRepetition(max_repetitions={self.max_repetitions!r}, '
                f'min_loop_length={self.min_loop_length!r}, '
                f'max_cycle_length={self.max_cycle_length!r})')

    def __eq__(self, other: object, /) -> bool:
        """Checks if two CycleRepetition operators are equal."""
        if not isinstance(other, CycleRepetition):
            return NotImplemented
        return ((self.max_repetitions, self.min_loop_length,
                 self.max_cycle_length) == (other.max_repetitions,
                                            other.min_loop_length,
                                            other.max_cycle_length))

    def __hash__(self) -> int:
        """Computes a hash based on the operator's configuration."""
        return hash(
            (self.max_repetitions, self.min_loop_length, self.max_cycle_length))

    def _repeats(self, cycle_length: int, n_tokens: int) -> bool:
        """Checks if each of the last n tokens equals the one a cycle before."""
        tokens = self._tokens
        if len(tokens) < cycle_length + n_tokens:
            return False
        return (tokens[-1] == tokens[-1 - cycle_length] and tokens[-n_tokens:]
                == tokens[-n_tokens - cycle_length:-cycle_length])

    def _count_repeated(self, cycle_length: int) -> int:
        """Counts the latest tokens that equal the one a cycle before."""
        pairs = zip(reversed(self._tokens),
                    reversed(self._tokens[:-cycle_length]))
        return sum(1 for _ in itertools.takewhile(
            lambda pair: pair[0] == pair[1], pairs))


class WindowedSurprisal:
    """An operator that backtracks when a span of tokens is unlikely.

    The surprisal of a token is the negative natural logarithm of its
    probability. When its average over the latest tokens is too high, they are
    removed from the first token on that is itself above the limit.

    Attributes:
        max_surprisal: The highest average surprisal that is allowed.
        window_size: The number of latest tokens to average.
        _history: Internal state to store the surprisal of every token.
    """

    def __init__(self,
                 max_surprisal: float = 2.0,
                 window_size: int = 8) -> None:
        """Initializes the WindowedSurprisal operator.

        Args:
            max_surprisal: The highest average surprisal that is allowed. E.g.,
                2.0 is the surprisal of a token with a probability of 13.5%.
                Must be a positive number.
            window_size: The number of latest tokens to average. Must be a
                positive integer.

        Raises:
            ValueError: If `max_surprisal` or `window_size` is not positive.
        """
        if not 0.0 < max_surprisal < math.inf:
            raise ValueError('`max_surprisal` must be a positive number')

        if window_size < 1:
            raise ValueError('`window_size` must be positive')

        self.max_surprisal = max_surprisal
        self.window_size = window_size
        self._history: List[Optional[float]] = []

    def __call__(self, logits: Tensor, probabilities: Tensor, position: int,
                 token: str) -> int:
        """Implements the Operator protocol by checking whether the average
        surprisal of the latest tokens is above the pre-configured limit.
        """
        if not 0 <= position < probabilities.shape[0]:
            logger.warning(
                'Chosen token position %d is out of bounds for '
                'probability tensor of size %d.', position,
                probabilities.shape[0])
            self._history.append(None)
            return 0

        probability = probabilities[position].item()
        self._history.append(-math.log(probability) if probability >
                             0.0 else math.inf)

        window = [s for s in self._history[-self.window_size:] if s is not None]
        if len(window) < self.window_size:
            return 0

        if sum(window) / len(window) <= self.max_surprisal:
            return 0

        first = next(i for i, s in enumerate(window) if s > self.max_surprisal)
        return len(window) - first

    def backtrack(self, n_tokens: int) -> None:
        """Remove the surprisal of the last n tokens from the history."""
        _remove_last(self._history, n_tokens)

    def reset(self) -> None:
        """Forget the surprisal of all tokens."""
        self._history.clear()

    def __repr__(self) -> str:
        """Returns an executable representation of the operator."""
        return (f'WindowedSurprisal(max_surprisal={self.max_surprisal!r}, '
                f'window_size={self.window_size!r})')

    def __eq__(self, other: object, /) -> bool:
        """Checks if two WindowedSurprisal operators are equal."""
        if not isinstance(other, WindowedSurprisal):
            return NotImplemented
        return ((self.max_surprisal, self.window_size) == (other.max_surprisal,
                                                           other.window_size))

    def __hash__(self) -> int:
        """Computes a hash based on the operator's configuration."""
        return hash((self.max_surprisal, self.window_size))
