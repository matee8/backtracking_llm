"""Provides data feeder abstractions for RL training episodes."""

import dataclasses
import json
import random
from pathlib import Path
from typing import Iterator, Optional, Protocol, runtime_checkable


@dataclasses.dataclass(frozen=True)
class Example:
    """The text that starts a training episode.

    Attributes:
        prompt: The prompt, exactly as the model receives it.
        answer: The correct answer, if it is known. Text up to a `####` marker
            is ignored, so solutions from GSM8K can be used unchanged.
    """
    prompt: str
    answer: Optional[str] = None


@runtime_checkable
class PromptProvider(Protocol):
    """A protocol for classes that provide prompts for training episodes."""

    def __iter__(self) -> Iterator[Example]:
        ...

    def __next__(self) -> Example:
        """Returns the next example for the start of an episode.
        Implementations should handle their own internal state, such as
        cycling through a dataset.

        Returns:
            A prompt and, if known, its answer.
        """
        ...


class TextFilePromptProvider:
    """A prompt provider that reads prompts from a text file.

    This provider loads all non-empty lines from a specified text file into
    memory. It can cycle through these prompts sequentially or in a shuffled
    order.

    Every line of a `.jsonl` file is a JSON object with a `prompt` and an
    optional `answer`. Every line of any other file is a prompt.

    Attributes:
        examples: The list of loaded prompts and answers.
    """

    def __init__(self, file_path: Path, shuffle: bool = False) -> None:
        """Initializes the TextFilePromptProvider.

        Args:
            file_path: The path to the text file containing prompts, one per
                line.
            shuffle: If True, the order of prompts will be randomized upon
                loading.

        Raises:
            FileNotFoundError: If the specified `file_path` does not exist.
            ValueError: If the file is successfully read but contains no
                non-empty lines, or if a line of a `.jsonl` file is invalid.
        """
        if not file_path.is_file():
            raise FileNotFoundError(f'Prompt file not found at: {file_path}')

        with open(file_path, 'r', encoding='utf-8') as f:
            lines = [(number, line.strip())
                     for number, line in enumerate(f, start=1)
                     if line.strip()]

        if not lines:
            raise ValueError(f'No non-empty prompts found in file: {file_path}')

        if file_path.suffix == '.jsonl':
            self.examples = [
                self._parse_line(file_path, number, line)
                for number, line in lines
            ]
        else:
            self.examples = [Example(line) for _, line in lines]

        if shuffle:
            random.shuffle(self.examples)

        self._current_index = 0

    def __iter__(self) -> 'TextFilePromptProvider':
        """Returns self as the iterator."""
        return self

    def __next__(self) -> Example:
        """Returns the next example, cycling through the list if necessary."""
        example = self.examples[self._current_index]
        self._current_index = (self._current_index + 1) % len(self.examples)
        return example

    def __len__(self) -> int:
        """Returns the total number of loaded prompts."""
        return len(self.examples)

    def _parse_line(self, file_path: Path, number: int, line: str) -> Example:
        """Reads an example from a line of a JSON Lines file."""
        try:
            row = json.loads(line)
        except json.JSONDecodeError as e:
            raise ValueError(
                f'Line {number} of {file_path} is not valid JSON: {e}') from e
        if not isinstance(row, dict) or not isinstance(row.get('prompt'), str):
            raise ValueError(
                f'Line {number} of {file_path} must be an object with a '
                '`prompt` string.')
        answer = row.get('answer')
        return Example(row['prompt'], None if answer is None else str(answer))
