# pylint: disable=missing-module-docstring

import tempfile
import pytest
from pathlib import Path

from backtracking_llm.rl.config import (
    EnvConfig,
    JudgeConfig,
    ShapingConfig,
    RLConfig,
    TrainingConfig,
)

# pylint: disable=missing-class-docstring
# pylint: disable=unexpected-keyword-arg
# pylint: disable=no-value-for-parameter


class TestJudgeConfig:

    def test_model_empty_string_raises(self):
        with pytest.raises(ValueError, match='`model` cannot be empty'):
            JudgeConfig(model='')

    def test_model_whitespace_raises(self):
        with pytest.raises(ValueError, match='`model` cannot be empty'):
            JudgeConfig(model='   ')

    def test_model_none_raises(self):
        with pytest.raises(ValueError, match='`model` cannot be None'):
            JudgeConfig(model=None)  # type: ignore

    def test_negative_retries_raises(self):
        with pytest.raises(ValueError,
                           match='`max_retries` must be non-negative'):
            JudgeConfig(model='gpt-4', max_retries=-1)

    def test_negative_timeout_raises(self):
        with pytest.raises(ValueError, match='`timeout` must be non-negative'):
            JudgeConfig(model='gpt-4', timeout=-1)

    def test_model_string_stripped(self):
        config = JudgeConfig(model='  gpt-4  ')
        assert config.model == 'gpt-4'

    def test_string_conversion(self):
        config = JudgeConfig(model=123)  # type: ignore
        assert config.model == '123'


class TestEnvConfig:

    @pytest.mark.parametrize('setting', ['max_backtrack', 'max_seq_length'])
    def test_zero_limit_raises(self, setting):
        with pytest.raises(ValueError, match=f'`{setting}` must be positive'):
            EnvConfig(**{setting: 0})

    @pytest.mark.parametrize('setting, value', [('temperature', -0.1),
                                                ('top_k', 0), ('top_p', 0.0),
                                                ('top_p', 1.1)])
    def test_invalid_sampling_setting_raises(self, setting, value):
        with pytest.raises(ValueError, match=f'`{setting}` must be'):
            EnvConfig(**{setting: value})

    def test_greedy_sampling_is_valid(self):
        assert EnvConfig(temperature=0.0).temperature == 0.0

    def test_empty_prompt_template_becomes_none(self):
        config = EnvConfig(judge_prompt_template='')
        assert config.judge_prompt_template is None

    def test_whitespace_prompt_template_becomes_none(self):
        config = EnvConfig(judge_prompt_template='   ')
        assert config.judge_prompt_template is None

    def test_prompt_template_may_contain_prompt_and_braces(self):
        template = '{prompt} {text} Reply with {{"score": 5}}'
        config = EnvConfig(judge_prompt_template=template)
        assert config.judge_prompt_template == template

    @pytest.mark.parametrize('template, message', [
        ('Rate this', 'must contain `{text}`'),
        ('Rate {answer}: {text}', 'only contain the placeholders'),
        ('Rate {}: {text}', 'only contain the placeholders'),
        ('Rate {text', 'only contain the placeholders'),
    ])
    def test_invalid_prompt_template_raises(self, template, message):
        with pytest.raises(ValueError, match=message):
            EnvConfig(judge_prompt_template=template)


class TestTrainingConfig:

    @pytest.mark.parametrize('setting, value', [
        ('total_timesteps', 0),
        ('learning_rate', 0),
        ('n_steps', 0),
        ('batch_size', 0),
        ('n_epochs', 0),
        ('gamma', -0.1),
        ('gamma', 1.1),
        ('ent_coef', -0.1),
    ])
    def test_invalid_setting_raises(self, setting, value):
        with pytest.raises(ValueError, match=f'`{setting}` must be'):
            TrainingConfig(**{setting: value})


class TestRLConfig:

    def test_empty_model_name_raises(self):
        with pytest.raises(ValueError,
                           match='`model_name_or_path` cannot be empty'):
            RLConfig(model_name_or_path='')

    def test_whitespace_model_name_raises(self):
        with pytest.raises(ValueError,
                           match='`model_name_or_path` cannot be empty'):
            RLConfig(model_name_or_path='   ')

    def test_output_dir_file_raises(self):
        with tempfile.NamedTemporaryFile() as tmp:
            with pytest.raises(ValueError, match='is not a directory'):
                RLConfig(model_name_or_path='gpt2', output_dir=Path(tmp.name))

    def test_device_lowercased(self):
        config = RLConfig(model_name_or_path='gpt2', device='CPU')
        assert config.device == 'cpu'

    def test_device_empty_raises(self):
        with pytest.raises(ValueError, match='`device` cannot be empty'):
            RLConfig(model_name_or_path='gpt2', device='')

    def test_device_whitespace_raises(self):
        with pytest.raises(ValueError, match='`device` cannot be empty'):
            RLConfig(model_name_or_path='gpt2', device='   ')

    def test_nested_dict_conversion(self):
        config = RLConfig(
            model_name_or_path='gpt2',
            judge={
                'model': 'gpt-3.5-turbo',
                'max_retries': 5
            },  # type: ignore
            env={'max_backtrack': 10},  # type: ignore
            training={'total_timesteps': 50000},  # type: ignore
            shaping={'backtrack_action_penalty': 0.05}  # type: ignore
        )

        assert isinstance(config.judge, JudgeConfig)
        assert config.judge.model == 'gpt-3.5-turbo'
        assert config.judge.max_retries == 5
        assert isinstance(config.env, EnvConfig)
        assert config.env.max_backtrack == 10
        assert isinstance(config.training, TrainingConfig)
        assert config.training.total_timesteps == 50000
        assert isinstance(config.shaping, ShapingConfig)
        assert config.shaping.backtrack_action_penalty == 0.05
        assert config.shaping.repetition_penalty_weight == 0.02

    def test_nested_dict_invalid_raises(self):
        with pytest.raises(ValueError,
                           match='`max_backtrack` must be positive'):
            RLConfig(
                model_name_or_path='gpt2',
                judge={'model': 'gpt-4'},  # type: ignore
                env={'max_backtrack': 0}  # type: ignore
            )

    def test_output_dir_string_converted(self):
        config = RLConfig(model_name_or_path='gpt2',
                          output_dir='my_output')  # type: ignore
        assert isinstance(config.output_dir, Path)
        assert str(config.output_dir) == 'my_output'

    def test_model_name_string_conversion(self):
        config = RLConfig(model_name_or_path=123)  # type: ignore
        assert config.model_name_or_path == '123'

    def test_output_dir_none_raises(self):
        with pytest.raises(ValueError, match='`output_dir` cannot be None'):
            RLConfig(model_name_or_path='gpt2', output_dir=None)  # type: ignore
