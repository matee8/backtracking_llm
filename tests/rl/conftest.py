# pylint: disable=missing-module-docstring

import pytest

from backtracking_llm.rl.config import JudgeConfig


@pytest.fixture
def sample_judge_config():
    return JudgeConfig(model='gpt-3.5-turbo',
                       max_retries=2,
                       timeout=10.0,
                       api_key='asd')
