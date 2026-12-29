import pytest

from backtracking_llm.benchmark import config


class TestGenerationConfig:
    """Tests the GenerationConfig dataclass."""

    def test_initialization_with_defaults(self):
        gen_config = config.GenerationConfig()
        assert gen_config.max_new_tokens == 100
        assert gen_config.temperature == 1.0
        assert gen_config.top_k == 50
        assert gen_config.backtrack_every_n == 1


class TestEvaluationConfig:
    """Tests the EvaluationConfig dataclass."""

    def test_initialization_with_required_fields(self):
        eval_config = config.EvaluationConfig(tasks=['task1', 'task2'])
        assert eval_config.tasks == ['task1', 'task2']
        assert eval_config.num_fewshot == 0
        assert eval_config.limit is None
        assert eval_config.output_dir == 'benchmark_results'

    @pytest.mark.parametrize('settings, missing', [
        ({
            'think_end_token': '</think>'
        }, 'apply_chat_template'),
        ({
            'apply_chat_template': True
        }, 'think_end_token'),
    ])
    def test_incomplete_thinking_settings_raise_error(self, settings, missing):
        with pytest.raises(ValueError, match=f'requires `{missing}`'):
            config.EvaluationConfig(tasks=['task1'],
                                    enable_thinking=True,
                                    **settings)

    @pytest.mark.parametrize('enable_thinking', [None, False])
    def test_think_end_token_without_thinking_raises_error(
            self, enable_thinking):
        with pytest.raises(ValueError, match='`think_end_token` requires'):
            config.EvaluationConfig(tasks=['task1'],
                                    apply_chat_template=True,
                                    enable_thinking=enable_thinking,
                                    think_end_token='</think>')

    def test_empty_tasks_raise_error(self):
        with pytest.raises(ValueError, match='`tasks` must contain'):
            config.EvaluationConfig(tasks=[])

    def test_samples_with_limit_raise_error(self):
        with pytest.raises(ValueError, match='`samples` and `limit`'):
            config.EvaluationConfig(tasks=['task1'],
                                    samples={'task1': [0]},
                                    limit=1)

    @pytest.mark.parametrize('samples', [{}, {
        'task1': []
    }, {
        'task1': [0],
        'task2': []
    }, {
        'task1': [-1]
    }])
    def test_invalid_samples_raise_error(self, samples):
        with pytest.raises(ValueError, match='`samples` must contain'):
            config.EvaluationConfig(tasks=['task1'], samples=samples)

    def test_missing_tasks_raises_error(self):
        with pytest.raises(TypeError, match='tasks'):
            config.EvaluationConfig()


class TestHPOConfig:
    """Tests the HPOConfig dataclass."""

    def test_missing_fields_raises_error(self):
        with pytest.raises(TypeError):
            config.HPOConfig(n_trials=50)
        with pytest.raises(TypeError):
            config.HPOConfig(search_space={})


class TestBenchmarkingConfig:
    """Tests the root BenchmarkingConfig dataclass."""

    def test_initialization_with_minimal_required_fields(self):
        eval_config = config.EvaluationConfig(tasks=['task1'])
        bench_config = config.BenchmarkingConfig(
            model_name_or_path='test-model', evaluation=eval_config)

        assert bench_config.model_name_or_path == 'test-model'
        assert bench_config.evaluation is eval_config
        assert bench_config.device == 'cpu'
        assert bench_config.operator_to_tune is None
        assert bench_config.run_baseline is True
        assert isinstance(bench_config.generation, config.GenerationConfig)
        assert bench_config.hpo is None

    def test_missing_evaluation_raises_error(self):
        with pytest.raises(TypeError, match='evaluation'):
            config.BenchmarkingConfig(model_name_or_path='test-model')

    def test_hpo_with_operator_params_raises_error(self):
        with pytest.raises(ValueError, match='`operator_params` and `hpo`'):
            config.BenchmarkingConfig(
                model_name_or_path='test-model',
                evaluation=config.EvaluationConfig(tasks=['task1']),
                operator_params={'backtrack_count': 2},
                hpo=config.HPOConfig(
                    n_trials=1, search_space={'min_probability': [0.1, 0.2]}))
