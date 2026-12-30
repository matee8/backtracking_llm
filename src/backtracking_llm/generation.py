"""Defines the core generation logic with backtracking capabilities."""

import copy
import dataclasses
import logging
from collections import Counter, defaultdict, deque
from typing import (DefaultDict, Iterator, List, Optional, Sequence, Set, Tuple,
                    Union, cast)

import torch
from torch import Tensor
from torch.nn import functional as F
from transformers import (AutoModelForCausalLM, AutoTokenizer, PreTrainedModel,
                          PreTrainedTokenizerBase)

from backtracking_llm.cache import BatchCache, RollbackCache
from backtracking_llm.decision import Operator

logger = logging.getLogger(__name__)


@dataclasses.dataclass
class StepResult:
    """Result of a single generation step.

    Attributes:
        token_id: The generated token ID.
        backtrack_count: Number of tokens to backtrack if requested.
        probabilities: The probabilities of the top-k tokens, highest first.
        position: The position of the generated token in `probabilities`.
    """
    token_id: int
    backtrack_count: int
    probabilities: Tensor
    position: int


@dataclasses.dataclass(frozen=True)
class GenerationResult:
    """A finished text and how it was generated.

    Attributes:
        text: The generated text. If the model thinks first, only what follows
            its thinking.
        full_text: Everything that was generated, including the thinking and
            special tokens, but not tokens that were removed.
        n_tokens: The number of tokens in `full_text`.
        reached_limit: Whether the text was cut off by `max_new_tokens`.
        n_backtracks: How often tokens were removed. Ignored requests to
            backtrack do not count.
    """
    text: str
    full_text: str
    n_tokens: int
    reached_limit: bool
    n_backtracks: int


class GenerationSession:
    """Stateful, non-iterator session for controlled text generation.

    This class provides explicit step-by-step control over the generation
    process, including fine-grained backtracking capabilities. It is designed
    for RL training and research scenarios where the generation state must be
    inspectable and mutable.

    Attributes:
        model: The model used for generation.
        tokenizer: The tokenizer for encoding/decoding.
        prompt: The initial prompt string.
        prompt_length: Length of the tokenized prompt (read-only).
        token_ids: The full sequence of generated token IDs (read-only
            snapshot).
        done: Whether generation has terminated (EOS, max tokens, or stop
            sequence).
        max_new_tokens: Maximum tokens to generate (read-only).
        stop_sequences: List of strings that terminate generation (read-only).
    """

    def __init__(self,
                 model: PreTrainedModel,
                 tokenizer: PreTrainedTokenizerBase,
                 prompt: str,
                 operator: Optional[Operator] = None,
                 backtrack_every_n: int = 1,
                 max_new_tokens: int = 100,
                 temperature: float = 1.0,
                 top_k: int = 50,
                 stop_sequences: Optional[List[str]] = None,
                 max_backtracks_per_position: int = 5,
                 top_p: float = 1.0,
                 think_end_token: Optional[str] = None,
                 seed: Optional[int] = None,
                 presence_penalty: float = 0.0) -> None:
        """Initialize a generation session.

        Args:
            model: Pre-trained causal LM.
            tokenizer: Corresponding tokenizer.
            prompt: Initial text to start generation.
            operator: Optional decision function to evaluate after generation.
                It is reset when the session starts, so it must not be shared
                by sessions that run at the same time.
            backtrack_every_n: The frequency (in tokens) at which the decision
                `operator` may trigger backtracking. It is called for every new
                token regardless. Must be a positive integer.
            max_new_tokens: Maximum new tokens to generate.
            temperature: Sampling temperature. A value of 0 selects the most
                likely token at every step.
            top_k: Top-k filtering parameter.
            stop_sequences: Strings that trigger termination.
            max_backtracks_per_position: How many times generation may return to
                the same position. Further backtracks to it are ignored, which
                guarantees termination. Must be a positive integer.
            top_p: Sample only from the smallest set of most likely tokens whose
                probabilities, after top-k filtering, add up to at least this
                value. Must be greater than 0 and at most 1. A value of 1
                disables it. Operators still receive every top-k token.
            think_end_token: The token with which the model ends its thinking,
                such as `</think>`. If given, stop sequences only apply after
                it, and the text before it is left out of the result.
            seed: The seed for choosing tokens. If None, PyTorch's global random
                state is used.
            presence_penalty: How much to lower the logit of every token that
                the generated text already contains, however often. It is
                applied before `temperature`, also for operators. Must be
                between -2 and 2. A value of 0 disables it.

        Raises:
            ValueError: If `backtrack_every_n` or `max_backtracks_per_position`
                is not a positive integer, if `temperature` is negative, if
                `top_k` is less than 1, if `top_p` is not in the range (0, 1],
                if `presence_penalty` is not between -2 and 2, or if
                `think_end_token` is not a single token.
        """
        if backtrack_every_n < 1:
            raise ValueError('`backtrack_every_n` must be a positive integer')

        if temperature < 0:
            raise ValueError('`temperature` must be non-negative')

        if top_k < 1:
            raise ValueError('`top_k` must be a positive integer')

        if not 0.0 < top_p <= 1.0:
            raise ValueError(
                '`top_p` must be greater than 0 and less than or equal to 1')

        if not -2.0 <= presence_penalty <= 2.0:
            raise ValueError('`presence_penalty` must be between -2 and 2')

        if max_backtracks_per_position < 1:
            raise ValueError(
                '`max_backtracks_per_position` must be a positive integer')

        self.model = model
        self.tokenizer = tokenizer
        self.prompt = prompt
        self.operator = operator
        self.backtrack_every_n = backtrack_every_n
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.top_k = top_k
        self.top_p = top_p
        self.presence_penalty = presence_penalty
        self.stop_sequences = stop_sequences or []
        self.max_backtracks_per_position = max_backtracks_per_position
        self._eos_token_ids = self._collect_eos_token_ids()
        self._think_end_token_id = self._get_token_id(think_end_token)
        self._random_state: Optional[torch.Generator] = None
        if seed is not None:
            self._random_state = torch.Generator(model.device)
            self._random_state.manual_seed(seed)

        self._input_ids = self._tokenize(prompt)
        self.prompt_length = self._input_ids.shape[1]

        self._cache: Optional[RollbackCache] = None
        self._generated_token_count = 0
        self._answer_start = (self.prompt_length
                              if think_end_token is None else None)
        self._done = False
        self._banned_token_ids: DefaultDict[int, Set[int]] = defaultdict(set)
        self._backtracks_per_position: Counter[int] = Counter()

        if operator is not None:
            operator.reset()

        logger.info('GenerationSession initialized with prompt: "%s..."',
                    prompt[:50])

    @property
    def done(self) -> bool:
        """Whether generation has terminated."""
        return self._done

    @property
    def token_ids(self) -> Tensor:
        return self._input_ids

    @property
    def generated_token_count(self) -> int:
        return self._generated_token_count

    def step(self) -> StepResult:
        """Execute one generation step.

        Returns:
            StepResult with token information and backtracking request.

        Raises:
            RuntimeError: If called after generation is done.
        """
        if self._done:
            raise RuntimeError('Cannot step: generation is already done.')

        return self._append_token(self._compute_logits())

    def backtrack(self, n_tokens: int) -> None:
        """Remove the last n tokens from the generation.

        The first removed token is banned from being chosen again at its
        position until an earlier token changes. The request is ignored if
        generation already returned to that position
        `max_backtracks_per_position` times.

        Args:
            n_tokens: Number of tokens to remove. Clipped to prompt length.
                Negative values are ignored.
        """
        if n_tokens < 0:
            logger.warning('Cannot backtrack negative tokens.')
            return

        max_backtrack = self._input_ids.shape[1] - self.prompt_length
        if max_backtrack <= 0:
            logger.warning('No tokens to backtrack (max_backtrack=%d)',
                           max_backtrack)
            return

        n_tokens = min(n_tokens, max_backtrack)
        if n_tokens == 0:
            logger.warning('Backtrack of 0 tokens requested, ignoring')
            return

        position = self._input_ids.shape[1] - n_tokens
        if (self._backtracks_per_position[position]
                >= self.max_backtracks_per_position):
            logger.debug('Backtrack limit reached at position %d, ignoring',
                         position)
            return

        logger.info('Backtracking %d tokens', n_tokens)

        self._backtracks_per_position[position] += 1
        self._ban_token(position, int(self._input_ids[0, position].item()))
        self._input_ids = self._input_ids[:, :-n_tokens]

        if self._cache is not None and not self._cache.rollback(n_tokens):
            self._cache = None

        self._generated_token_count -= n_tokens
        if (self._answer_start is not None and
                self._answer_start > self._input_ids.shape[1]):
            self._answer_start = None
        self._done = False

        if self.operator is not None:
            self.operator.backtrack(n_tokens)

        logger.debug('Backtrack complete. New sequence length: %d',
                     self._input_ids.shape[1])

    def generate_until_cached(
            self, cache: Optional[RollbackCache]) -> Optional[RollbackCache]:
        """Generates at least one token and hands over the cache.

        Used to move the session into a batch, where `advance` continues it.

        Args:
            cache: A cache of the first tokens, or None to process all of them.

        Returns:
            A cache of every token except the newest, or None if generation is
            done.
        """
        self._cache = cache
        while not self._done:
            result = self.step()
            if result.backtrack_count > 0:
                self.backtrack(result.backtrack_count)
            is_complete = (self._cache is not None and
                           self._cache.length == self._input_ids.shape[1] - 1)
            if is_complete and not self._done:
                cache, self._cache = self._cache, None
                return cache
        return None

    def advance(self, next_token_logits: Tensor) -> int:
        """Generates one token from logits that a batch computed.

        Args:
            next_token_logits: The logits of the next token, of shape
                (1, vocab_size).

        Returns:
            The number of tokens that backtracking removed.
        """
        result = self._append_token(next_token_logits)
        length = self._input_ids.shape[1]
        if result.backtrack_count > 0:
            self.backtrack(result.backtrack_count)
        return length - self._input_ids.shape[1]

    def get_decoded_text(self) -> str:
        """Get the currently generated text (excluding prompt).

        If `think_end_token` was given, the text only contains what follows it,
        and is empty while the model is still thinking.
        """
        if self._answer_start is None:
            return ''
        text = self._decode(self._input_ids[0, self._answer_start:],
                            skip_special_tokens=True)
        return text if self._think_end_token_id is None else text.lstrip()

    def get_result(self) -> GenerationResult:
        """Returns the generated text and how it was generated."""
        return GenerationResult(
            text=self.get_decoded_text(),
            full_text=self._decode(self._input_ids[0, self.prompt_length:]),
            n_tokens=self._generated_token_count,
            reached_limit=(self._reached_limit() and not self._ended_itself()),
            n_backtracks=sum(self._backtracks_per_position.values()))

    def __repr__(self) -> str:
        """Returns a developer-friendly representation of the session state."""
        return (f'<GenerationSession generated={self._generated_token_count}/'
                f'{self.max_new_tokens}, done={self._done}, '
                f'prompt_len={self.prompt_length}>')

    def _compute_logits(self) -> Tensor:
        """Runs the model on the tokens that are not in the cache yet.

        Returns:
            The logits of the next token, of shape (1, vocab_size).
        """
        # A failed model call can leave the cache partly updated, so it is only
        # kept after the call succeeds.
        cache, self._cache = self._cache, None
        if cache is None:
            cache = RollbackCache(self.model.config)

        with torch.inference_mode():
            outputs = self.model(input_ids=self._input_ids[:, cache.length:],
                                 past_key_values=cache,
                                 use_cache=True,
                                 logits_to_keep=1)
            next_token_logits = outputs.logits[:, -1, :]
            cache.save(self._input_ids.shape[1])
        self._cache = cache

        return next_token_logits

    def _append_token(self, next_token_logits: Tensor) -> StepResult:
        """Chooses the next token, consults the operator and adds the token.

        Args:
            next_token_logits: The logits of the next token, of shape
                (1, vocab_size).

        Returns:
            StepResult with token information and backtracking request.
        """
        # Like transformers, because rounding at 16-bit changes probabilities.
        next_token_logits = next_token_logits.float()

        if self.presence_penalty != 0:
            generated_ids = self._input_ids[0, self.prompt_length:]
            next_token_logits = next_token_logits.clone()
            # Repeated IDs are still only lowered once.
            next_token_logits[0, generated_ids] -= self.presence_penalty

        if self.temperature > 0:
            next_token_logits = next_token_logits / self.temperature

        banned = sorted(self._banned_token_ids.get(self._input_ids.shape[1],
                                                   ()))
        if banned:
            next_token_logits = next_token_logits.index_fill(
                -1, torch.tensor(banned, device=next_token_logits.device),
                float('-inf'))

        vocab_size = next_token_logits.shape[-1]
        top_k = min(self.top_k, vocab_size - len(banned))

        top_k_logits, top_k_indices = torch.topk(next_token_logits, top_k)
        top_k_probs = F.softmax(top_k_logits, dim=-1)

        if self.temperature > 0:
            chosen_index = torch.multinomial(self._filter_top_p(top_k_probs),
                                             num_samples=1,
                                             generator=self._random_state)
        else:
            chosen_index = top_k_probs.argmax(dim=-1, keepdim=True)
        position = int(chosen_index.item())
        next_token_id = int(top_k_indices[0, position].item())
        logger.debug('Sampled token ID: %d', next_token_id)

        backtrack_count = 0
        if self.operator is not None:
            token_str = self._decode(next_token_id)
            requested_count = self.operator(top_k_logits.squeeze(0),
                                            top_k_probs.squeeze(0), position,
                                            token_str)
            if (self._generated_token_count + 1) % self.backtrack_every_n == 0:
                backtrack_count = requested_count
            if backtrack_count > 0:
                logger.info('Operator requested backtrack of %d tokens.',
                            backtrack_count)

        self._input_ids = torch.cat([
            self._input_ids,
            torch.tensor([[next_token_id]], device=self.model.device)
        ],
                                    dim=-1)
        self._generated_token_count += 1
        if (self._answer_start is None and
                next_token_id == self._think_end_token_id):
            self._answer_start = self._input_ids.shape[1]

        self._done = self._should_stop()
        if self._done:
            logger.info('Generation finished. Total tokens generated: %d.',
                        self._generated_token_count)

        return StepResult(token_id=next_token_id,
                          probabilities=top_k_probs.squeeze(0),
                          position=position,
                          backtrack_count=backtrack_count)

    def _filter_top_p(self, probabilities: Tensor) -> Tensor:
        """Returns the leading tokens that top-p sampling may choose from.

        Args:
            probabilities: Probabilities in descending order, of shape (1, n).
        """
        if self.top_p == 1.0:
            return probabilities

        preceding = probabilities.cumsum(dim=-1) - probabilities
        n_kept = int((preceding < self.top_p).sum())
        return probabilities[:, :n_kept]

    def _ban_token(self, position: int, token_id: int) -> None:
        """Bans a token at a position and lifts the bans at later positions."""
        for later in [p for p in self._banned_token_ids if p > position]:
            del self._banned_token_ids[later]
        self._banned_token_ids[position].add(token_id)

    def _tokenize(self, prompt: str) -> Tensor:
        """Converts the prompt to token IDs that start with at most one BOS."""
        bos_token = self.tokenizer.bos_token
        has_bos = bos_token is not None and prompt.startswith(bos_token)
        inputs = self.tokenizer(prompt,
                                add_special_tokens=not has_bos,
                                return_tensors='pt')
        return inputs.to(self.model.device).input_ids

    def _get_token_id(self, token: Optional[str]) -> Optional[int]:
        """Returns the ID of the token that ends thinking, if there is one."""
        if token is None:
            return None
        token_ids = self.tokenizer.encode(token, add_special_tokens=False)
        if len(token_ids) != 1:
            raise ValueError('`think_end_token` must be a single token, but '
                             f"'{token}' consists of {len(token_ids)}")
        return token_ids[0]

    def _collect_eos_token_ids(self) -> Set[int]:
        """Returns every EOS token ID declared by the model or tokenizer."""
        model_eos = self.model.generation_config.eos_token_id
        if model_eos is None:
            eos_token_ids = set()
        elif isinstance(model_eos, int):
            eos_token_ids = {model_eos}
        else:
            eos_token_ids = set(model_eos)

        if self.tokenizer.eos_token_id is not None:
            eos_token_ids.add(self.tokenizer.eos_token_id)

        return eos_token_ids

    def _should_stop(self) -> bool:
        """Check if generation should stop based on stop sequences or limits."""
        if self._reached_limit():
            logger.debug('Stopping: max_new_tokens reached')
            return True

        return self._ended_itself()

    def _reached_limit(self) -> bool:
        return self._generated_token_count >= self.max_new_tokens

    def _ended_itself(self) -> bool:
        """Checks if the output ends with an EOS token or a stop sequence."""
        if self._input_ids[0, -1].item() in self._eos_token_ids:
            logger.debug('Stopping: EOS token detected')
            return True

        if (self.stop_sequences and self._answer_start is not None and
                self._ends_with_stop_sequence()):
            logger.debug('Stopping: stop sequence detected')
            return True

        return False

    def _decode(self,
                token_ids: Union[int, Tensor],
                skip_special_tokens: bool = False) -> str:
        """Decodes one text. The tokenizer can also return several."""
        return cast(
            str,
            self.tokenizer.decode(token_ids,
                                  skip_special_tokens=skip_special_tokens))

    def _ends_with_stop_sequence(self) -> bool:
        """Checks the end of the output, decoding as few tokens as possible."""
        max_length = max(len(sequence) for sequence in self.stop_sequences)
        output_ids = self._input_ids[0, self._answer_start:]
        n_tokens = max_length + 1

        while True:
            text = self._decode(output_ids[-n_tokens:],
                                skip_special_tokens=True)
            # Starting inside a character that spans several tokens decodes to
            # replacement characters, so more tokens are needed.
            is_reliable = len(text) >= max_length and '\ufffd' not in text
            if is_reliable or n_tokens >= len(output_ids):
                return text.endswith(tuple(self.stop_sequences))
            n_tokens *= 2


class Generator:
    """Orchestrates token-by-token text generation with a backtracking
    mechanism.

    This class wraps a `transformers` model and tokenizer, decoupling the
    generation logic from model loading and configuration. Its primary role is
    to execute a custom generation loop that can undo previous generation steps
    based on the logic provided by a given `Operator`.

    Attributes:
        model: The `PreTrainedModel` used for generating token logits. Note that
            it is the user's responsibility to ensure the model is on the
            correct device.
        tokenizer: The `PreTrainedTokenizerBase` for the model, for encoding
            prompts and decoding generated sequences.
    """

    def __init__(self, model: PreTrainedModel,
                 tokenizer: PreTrainedTokenizerBase) -> None:
        """Initializes the Generator.

        Args:
            model: A pre-loaded Hugging Face model to be used for generation.
            tokenizer: The corresponding tokenizer for the model.
        """
        self.model = model
        self.tokenizer = tokenizer

    def generate(self,
                 prompt: str,
                 operator: Optional[Operator] = None,
                 max_new_tokens: int = 100,
                 backtrack_every_n: int = 1,
                 temperature: float = 1.0,
                 top_k: int = 50,
                 stop_sequences: Optional[List[str]] = None,
                 max_backtracks_per_position: int = 5,
                 top_p: float = 1.0,
                 think_end_token: Optional[str] = None,
                 seed: Optional[int] = None,
                 presence_penalty: float = 0.0) -> str:
        """Generates text from a prompt using the backtracking strategy.

        Args:
            prompt: The initial text to start generation from.
            operator: The decision function to be called to determine if
                backtracking should occur.
            max_new_tokens: The maximum number of new tokens to generate.
            backtrack_every_n: The frequency (in tokens) at which the decision
                `operator` may trigger backtracking. It is called for every new
                token regardless. Must be a positive integer.
            temperature: The value used to modulate the next token
                probabilities. A value of 0 selects the most likely token at
                every step.
            top_k: The number of highest probability vocabulary tokens to keep
                for top-k-filtering.
            stop_sequences: A list of strings that, if generated, will cause the
                generation to stop.
            max_backtracks_per_position: How many times generation may return to
                the same position. Further backtracks to it are ignored, which
                guarantees termination. Must be a positive integer.
            top_p: Sample only from the smallest set of most likely tokens whose
                probabilities, after top-k filtering, add up to at least this
                value. Must be greater than 0 and at most 1. A value of 1
                disables it. Operators still receive every top-k token.
            think_end_token: The token with which the model ends its thinking,
                such as `</think>`. If given, stop sequences only apply after
                it, and the text before it is left out of the result.
            seed: The seed for choosing tokens. If None, PyTorch's global random
                state is used.
            presence_penalty: How much to lower the logit of every token that
                the generated text already contains, however often. It is
                applied before `temperature`, also for operators. Must be
                between -2 and 2. A value of 0 disables it.

        Returns:
            The generated text, without the prompt.

        Raises:
            ValueError: If `backtrack_every_n` or `max_backtracks_per_position`
                is not a positive integer, if `temperature` is negative, if
                `top_k` is less than 1, if `top_p` is not in the range (0, 1],
                if `presence_penalty` is not between -2 and 2, or if
                `think_end_token` is not a single token.
        """
        session = GenerationSession(
            model=self.model,
            tokenizer=self.tokenizer,
            prompt=prompt,
            operator=operator,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            stop_sequences=stop_sequences,
            backtrack_every_n=backtrack_every_n,
            max_backtracks_per_position=max_backtracks_per_position,
            top_p=top_p,
            think_end_token=think_end_token,
            seed=seed,
            presence_penalty=presence_penalty)

        while not session.done:
            result = session.step()
            if result.backtrack_count > 0:
                session.backtrack(result.backtrack_count)

        return session.get_decoded_text()

    def generate_batch(self,
                       prompts: Sequence[str],
                       batch_size: int,
                       operator: Optional[Operator] = None,
                       seeds: Optional[Sequence[int]] = None,
                       **generation_kwargs) -> List[str]:
        """Generates text from several prompts at the same time.

        Every prompt backtracks and stops independently. When one is finished,
        the next one takes its place in the batch. Batching changes rounding, so
        a model in half precision may choose differently between tokens that are
        almost equally likely.

        Args:
            prompts: The texts to start generation from.
            batch_size: The maximum number of prompts to process at the same
                time. Must be a positive integer.
            operator: The decision function to be called to determine if
                backtracking should occur. Every prompt uses its own copy.
            seeds: One seed for each prompt. If None, PyTorch's global random
                state is used.
            **generation_kwargs: Additional keyword arguments of `generate`,
                except `seed`.

        Returns:
            The generated texts, without the prompts, in the order of `prompts`.

        Raises:
            ValueError: If `batch_size` is not a positive integer, if `seeds`
                and `prompts` differ in length, if `seed` is given, if
                `generate` rejects an argument, or if the model does not support
                batches.
        """
        outputs = [''] * len(prompts)
        for index, result in self.stream_batch(prompts, batch_size, operator,
                                               seeds, **generation_kwargs):
            outputs[index] = result.text
        return outputs

    @torch.inference_mode()
    def stream_batch(
            self,
            prompts: Sequence[str],
            batch_size: int,
            operator: Optional[Operator] = None,
            seeds: Optional[Sequence[int]] = None,
            **generation_kwargs) -> Iterator[Tuple[int, GenerationResult]]:
        """Works like `generate_batch`, but yields each result once finished.

        Takes the same arguments and raises the same errors.

        Yields:
            The index of a prompt and the result of generating from it.
        """
        if batch_size < 1:
            raise ValueError('`batch_size` must be a positive integer')
        if 'seed' in generation_kwargs:
            raise ValueError('`seed` is not supported in batches. Use `seeds` '
                             'with one seed for each prompt')
        all_seeds: Sequence[Optional[int]] = ([None] * len(prompts)
                                              if seeds is None else seeds)
        if len(all_seeds) != len(prompts):
            raise ValueError('`seeds` must contain one seed for each prompt')

        waiting = deque(enumerate(zip(prompts, all_seeds)))
        operators = [
            copy.deepcopy(operator)
            for _ in range(min(batch_size, len(prompts)))
        ]
        restarting: List[Tuple[int, GenerationSession,
                               Optional[RollbackCache]]] = []
        rows: List[Tuple[int, GenerationSession]] = []
        cache = BatchCache(self.model.config,
                           keep_snapshots=operator is not None)

        while True:
            while restarting or (waiting and len(rows) < batch_size):
                if restarting:
                    index, session, row_cache = restarting.pop()
                else:
                    index, (prompt, seed) = waiting.popleft()
                    session = GenerationSession(self.model,
                                                self.tokenizer,
                                                prompt,
                                                operator=operators.pop(),
                                                seed=seed,
                                                **generation_kwargs)
                    row_cache = None
                row_cache = session.generate_until_cached(row_cache)
                if row_cache is None:
                    operators.append(session.operator)
                    yield index, session.get_result()
                else:
                    cache.add_row(row_cache)
                    rows.append((index, session))

            if not rows:
                return

            logits = self._compute_batch_logits(rows, cache)

            kept = []
            for i, (index, session) in enumerate(rows):
                n_removed = session.advance(logits[i:i + 1])
                if session.done:
                    operators.append(session.operator)
                    yield index, session.get_result()
                elif n_removed and not cache.rollback(i, n_removed):
                    restarting.append((index, session, cache.copy_row(i)))
                else:
                    kept.append(i)

            if len(kept) < len(rows):
                cache.keep_rows(kept)
                rows = [rows[i] for i in kept]

    def __repr__(self) -> str:
        """Returns a developer-friendly representation of the Generator."""
        try:
            model_name = self.model.config._name_or_path  # noqa: SLF001
        except AttributeError:
            model_name = self.model.__class__.__name__

        try:
            tokenizer_name = self.tokenizer.name_or_path
        except AttributeError:
            tokenizer_name = self.tokenizer.__class__.__name__
        return f"<Generator model='{model_name}', tokenizer='{tokenizer_name}'>"

    __call__ = generate

    def _compute_batch_logits(self, rows: List[Tuple[int, GenerationSession]],
                              cache: BatchCache) -> Tensor:
        """Runs the model on the newest token of every row.

        Returns:
            The logits of the next tokens, of shape (len(rows), vocab_size).
        """
        device = self.model.device
        outputs = self.model(input_ids=torch.cat(
            [session.token_ids[:, -1:] for _, session in rows]),
                             attention_mask=cache.attention_mask().to(device),
                             position_ids=torch.tensor(cache.lengths,
                                                       device=device)[:, None],
                             past_key_values=cache,
                             use_cache=True)
        cache.save()
        return outputs.logits[:, -1, :]

    @classmethod
    def from_pretrained(cls, model_name_or_path: str, **model_kwargs):
        """Instantiates a Generator from a pretrained model and tokenizer.

        Args:
            model_name_or_path: The name or path of the model on the Hugging
                Face hub.
            **model_kwargs: Additional keyword arguments to pass to the model's
                `from_pretrained` method. `trust_remote_code` also applies to
                the tokenizer.
        """
        model = AutoModelForCausalLM.from_pretrained(model_name_or_path,
                                                     **model_kwargs)
        tokenizer = AutoTokenizer.from_pretrained(
            model_name_or_path,
            trust_remote_code=model_kwargs.get('trust_remote_code'))

        return cls(model, cast(PreTrainedTokenizerBase, tokenizer))
