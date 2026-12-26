"""Saves generated responses, so that an interrupted run can continue."""

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from backtracking_llm.generation import GenerationResult

logger = logging.getLogger(__name__)


class ResponseLog:
    """A JSON Lines file with the responses of one evaluation run.

    The first line describes the run. Every other line holds a request and its
    response, and is written as soon as the response is finished.
    """

    def __init__(self, path: Path, run_settings: Dict[str, Any]) -> None:
        """Creates the file, or reads the responses it already contains.

        Args:
            path: The path of the file.
            run_settings: Everything that affects the responses and is not part
                of a request, such as the model and the operator.

        Raises:
            ValueError: If the file belongs to a run with other settings.
        """
        self._path = path
        self._responses: Dict[str, str] = {}
        run_settings = json.loads(json.dumps(run_settings, default=str))

        lines = self._read_complete_lines()
        if not lines:
            path.parent.mkdir(parents=True, exist_ok=True)
            self._append(run_settings)
            return

        saved_settings = json.loads(lines[0])
        if saved_settings != run_settings:
            raise ValueError(
                f"'{path}' was created with other settings. Delete it, or "
                f'choose another `output_dir`. Saved: {saved_settings}. '
                f'Current: {run_settings}.')
        for line in lines[1:]:
            entry = json.loads(line)
            self._responses[self._key(entry['request'])] = entry['response']
        logger.info("Found %d finished responses in '%s'.",
                    len(self._responses), path)

    def get(self, request: Dict[str, Any]) -> Optional[str]:
        """Returns the saved response to a request, or None."""
        return self._responses.get(self._key(request))

    def add(self, request: Dict[str, Any], result: GenerationResult) -> None:
        """Saves the response to a request.

        Only the text is scored. The rest shows why a response is wrong or
        missing, for example because the model was still thinking.
        """
        self._append({
            'request': request,
            'response': result.text,
            'full_text': result.full_text,
            'n_tokens': result.n_tokens,
            'reached_limit': result.reached_limit,
            'n_backtracks': result.n_backtracks
        })
        self._responses[self._key(request)] = result.text

    def _read_complete_lines(self) -> List[str]:
        """Reads the file and removes a last line that was only partly written.
        """
        if not self._path.exists():
            return []
        content = self._path.read_bytes()
        complete = content[:content.rfind(b'\n') + 1]
        if len(complete) < len(content):
            with open(self._path, 'r+b') as f:
                f.truncate(len(complete))
        return complete.decode('utf-8').split('\n')[:-1]

    def _append(self, entry: Dict[str, Any]) -> None:
        with open(self._path, 'a', encoding='utf-8') as f:
            f.write(json.dumps(entry) + '\n')

    def _key(self, request: Dict[str, Any]) -> str:
        return json.dumps(request, sort_keys=True)


def open_response_log(output_dir: Union[str, Path], run_name: str,
                      run_settings: Dict[str, Any],
                      **operator_settings) -> ResponseLog:
    """Opens the file with the responses of one run in `output_dir`.

    Args:
        output_dir: The directory with all results of the benchmark.
        run_name: The name of the file, without its extension.
        run_settings: The settings that all runs of the benchmark share.
        **operator_settings: The settings that only this run has.

    Raises:
        ValueError: If the file belongs to a run with other settings.
    """
    return ResponseLog(
        Path(output_dir) / 'responses' / f'{run_name}.jsonl', {
            **run_settings,
            **operator_settings
        })
