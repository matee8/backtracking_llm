"""Runs the interactive chat command."""

import logging

import pytest

from backtracking_llm._scripts import cli


@pytest.fixture
def root_logger():
    """Returns the root logger and restores its level afterwards."""
    logger = logging.getLogger()
    level = logger.level
    yield logger
    logger.setLevel(level)


@pytest.mark.parametrize('options, level', [
    ([], logging.WARNING),
    (['-v'], logging.INFO),
    (['-vv'], logging.DEBUG),
])
def test_verbose_option_sets_log_level(monkeypatch, capsys, root_logger,
                                       model_path, options, level):

    def end_input(_):
        raise EOFError

    monkeypatch.setattr('sys.argv', ['backtracking-llm', model_path, *options])
    monkeypatch.setattr('builtins.input', end_input)
    # Logging is only set up if there are no handlers, and pytest adds some.
    monkeypatch.setattr(root_logger, 'handlers', [])

    cli.main()

    assert root_logger.level == level
    is_logged = 'INFO: Loading model' in capsys.readouterr().err
    assert is_logged == (level <= logging.INFO)
