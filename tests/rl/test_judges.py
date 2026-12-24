# pylint: disable=missing-module-docstring

import json

import httpx
import openai
import pytest

from backtracking_llm.rl.config import JudgeConfig
from backtracking_llm.rl.data import Example
from backtracking_llm.rl.judges import (AnswerJudge, Judge, MockJudge,
                                        OpenAIJudge)

# pylint: disable=protected-access
# pylint: disable=missing-class-docstring
# pylint: disable=missing-function-docstring

EXAMPLE = Example('What is 40 + 2?', '42')


def connect(judge, *responses):
    """Makes the API return the given responses and records the requests."""
    remaining = iter(responses)
    requests = []

    def handle(request):
        requests.append(json.loads(request.content))
        response = next(remaining)
        if isinstance(response, int):
            return httpx.Response(response, headers={'retry-after-ms': '1'})
        return httpx.Response(
            200, json={'choices': [{
                'message': {
                    'content': response
                }
            }]})

    judge.client = judge.client.with_options(http_client=httpx.Client(
        transport=httpx.MockTransport(handle)))
    return requests


class TestJudgeProtocol:

    def test_mock_judge_implements_protocol(self, mock_judge):
        assert isinstance(mock_judge, Judge)

    def test_openai_judge_implements_protocol(self, sample_judge_config):
        try:
            judge = OpenAIJudge(sample_judge_config)
            assert isinstance(judge, Judge)
        except ImportError:
            pytest.skip('OpenAI dependencies not available')

    def test_protocol_signature_exists(self):
        assert hasattr(Judge, 'score')

        with pytest.raises(TypeError):
            Judge()  # type: ignore


class TestAnswerJudge:

    @pytest.mark.parametrize('answer, text', [
        ('42', 'First 7 and then 42.'),
        ('42', 'The answer is $42.00.'),
        ('42', r'\boxed{42} because 6 * 7 = 42 and 7 > 6'),
        ('42', r'Not \boxed{41} but $\boxed{\$42}$'),
        ('1234.5', 'It costs 1,234.50 dollars'),
        ('1,234', r'\boxed{1234}'),
        ('-3', 'x = -3'),
        ('7', 'It takes 5-7'),
        ('0.5', 'about .5'),
        ('20', r'\boxed{20\%}'),
        ('He has 3 * 14 = 42 left.\n#### 42', 'So 42'),
        (r'\frac{1}{2}', r'$\boxed{ \frac{1}{2} }$ of 10'),
        ('(1,2)', r'\boxed{(1, 2)}'),
        ('B', r'\boxed{b}'),
    ])
    def test_correct_answer_gets_full_score(self, answer, text):
        assert AnswerJudge().score(Example('prompt', answer), text) == 10.0

    @pytest.mark.parametrize('answer, text', [
        ('42', 'First 42 and then 7.'),
        ('42', r'42 or \boxed{41}'),
        ('42', r'42 so \boxed{42'),
        ('42', 'I do not know.'),
        ('42', '142'),
        ('42', '4.2'),
        ('3', 'x = -3'),
        ('12', r'\boxed{1,2}'),
        ('He has 3 * 14 = 42 left.\n#### 42', '14'),
        ('B', 'A or B'),
        (r'\frac{1}{2}', r'\boxed{\frac{1}{3}}'),
    ])
    def test_wrong_answer_gets_no_score(self, answer, text):
        assert AnswerJudge().score(Example('prompt', answer), text) == 0.0

    def test_raises_without_correct_answer(self):
        with pytest.raises(ValueError, match='requires an `answer`'):
            AnswerJudge().score(Example('prompt'), '42')


class TestMockJudge:

    def test_default_initialization(self):
        judge = MockJudge()
        assert judge.base_score == 5.0
        assert judge.repetition_penalty == 2.0

    def test_custom_initialization(self):
        judge = MockJudge(base_score=7.0, repetition_penalty=1.5)
        assert judge.base_score == 7.0
        assert judge.repetition_penalty == 1.5

    def test_score_empty_text_returns_minimum(self, mock_judge):
        assert mock_judge.score(EXAMPLE, '') == 1.0
        assert mock_judge.score(EXAMPLE, '   ') == 1.0

    def test_score_very_short_text_low(self, mock_judge):
        score = mock_judge.score(EXAMPLE, 'Hi')
        assert 1.0 <= score < 4.0

    def test_score_very_long_text_moderate(self, mock_judge):
        long_text = 'word ' * 500
        score = mock_judge.score(EXAMPLE, long_text)
        assert 1.0 <= score < 6.0

    def test_score_repetitive_text_penalized(self, mock_judge):
        repetitive = 'the the the the the test text'
        normal = 'the test text is here for scoring'

        repetitive_score = mock_judge.score(EXAMPLE, repetitive)
        normal_score = mock_judge.score(EXAMPLE, normal)

        assert repetitive_score < normal_score

    def test_score_deterministic(self, mock_judge):
        text = 'This is a test text for scoring.'

        score1 = mock_judge.score(EXAMPLE, text)
        score2 = mock_judge.score(EXAMPLE, text)
        score3 = mock_judge.score(EXAMPLE, text)

        assert score1 == score2 == score3

    def test_score_range_valid(self, mock_judge):
        test_cases = [
            '',
            'short',
            'normal length test text',
            'word ' * 100,
            'repeated repeated repeated',
            'A well-structured sentence with good flow and variety.',
        ]

        for text in test_cases:
            score = mock_judge.score(EXAMPLE, text)
            assert (1.0 <= score <=
                    10.0), f'Score {score} out of bounds for: {text}'

    def test_repetition_penalty_calculated_correctly(self):
        judge = MockJudge(base_score=5.0, repetition_penalty=3.0)

        score = judge.score(EXAMPLE, 'word word word test')
        assert score < 3.0

    def test_length_scoring_interpolation(self, mock_judge):
        short_score = mock_judge.score(EXAMPLE, 'short')
        medium_score = mock_judge.score(EXAMPLE, 'medium length test text here')
        long_score = mock_judge.score(EXAMPLE,
                                      'very long length test text is here')

        assert short_score < medium_score
        assert medium_score < long_score
        assert long_score < 10.0


class TestOpenAIJudge:

    def test_initialization_with_config(self, sample_judge_config):
        try:
            judge = OpenAIJudge(sample_judge_config)
            assert judge.config == sample_judge_config
        except ImportError:
            pytest.skip('OpenAI dependencies not available')

    def test_initialization_default_prompt(self):
        try:
            config = JudgeConfig(model='gpt-4', api_key='asd')
            judge = OpenAIJudge(config)
            assert '{prompt}' in judge._prompt_template
            assert '{text}' in judge._prompt_template
            assert '1-10' in judge._prompt_template
        except ImportError:
            pytest.skip('OpenAI dependencies not available')

    def test_score_empty_text_logs_warning_and_returns_min(
            self, sample_judge_config, caplog):
        try:
            judge = OpenAIJudge(sample_judge_config)

            score = judge.score(EXAMPLE, '')
            assert score == 0.0
            assert 'Empty text provided' in caplog.text
        except ImportError:
            pytest.skip('OpenAI dependencies not available')

    def test_score_sends_prompt_and_text(self, sample_judge_config):
        judge = OpenAIJudge(sample_judge_config)
        requests = connect(judge, '8.5')

        assert judge.score(EXAMPLE, 'It is {42}.') == 8.5

        assert len(requests) == 1
        assert requests[0]['model'] == 'gpt-3.5-turbo'
        assert requests[0]['temperature'] == 0.0
        message = requests[0]['messages'][-1]['content']
        assert 'Prompt: What is 40 + 2?' in message
        assert 'Response: It is {42}.' in message

    def test_score_uses_custom_template(self, sample_judge_config):
        judge = OpenAIJudge(sample_judge_config, 'Rate {text} for {prompt}')
        requests = connect(judge, '8')

        judge.score(EXAMPLE, 'x')

        assert requests[0]['messages'][-1][
            'content'] == 'Rate x for What is 40 + 2?'

    @pytest.mark.parametrize('error', [429, 500])
    def test_score_retries_up_to_max_retries(self, sample_judge_config, error):
        judge = OpenAIJudge(sample_judge_config)
        requests = connect(judge, error, error, '7.0')

        assert judge.score(EXAMPLE, 'text') == 7.0
        assert len(requests) == 3

        requests = connect(judge, error, error, error, '7.0')
        with pytest.raises(openai.APIStatusError):
            judge.score(EXAMPLE, 'text')
        assert len(requests) == 3

    def test_score_does_not_retry_wrong_api_key(self, sample_judge_config):
        judge = OpenAIJudge(sample_judge_config)
        requests = connect(judge, 401, '7.0')

        with pytest.raises(openai.AuthenticationError):
            judge.score(EXAMPLE, 'text')
        assert len(requests) == 1

    @pytest.mark.parametrize('response, expected', [
        ('Based on 3 criteria: 8/10', 8.0),
        ('Based on 3 criteria: 8.5 out of 10', 8.5),
        ('Score: 7', 7.0),
    ])
    def test_score_prefers_number_out_of_10(self, sample_judge_config, response,
                                            expected):
        judge = OpenAIJudge(sample_judge_config)
        connect(judge, response)

        assert judge.score(EXAMPLE, 'text') == expected

    def test_parse_score_none(self):
        judge = OpenAIJudge(JudgeConfig(model='gpt-4', api_key='asd'))

        with pytest.raises(ValueError, match='Could not parse'):
            judge._parse_score(None)

    def test_parse_score_numeric_variants(self):
        try:
            judge = OpenAIJudge(JudgeConfig(model='gpt-4', api_key='asd'))

            assert judge._parse_score('8.5') == 8.5
            assert judge._parse_score('8') == 8.0
            assert judge._parse_score('10') == 10.0

            assert judge._parse_score('  7.5  ') == 7.5

            assert judge._parse_score('Score: 9.0') == 9.0
            assert judge._parse_score('The score is 6.5') == 6.5
        except ImportError:
            pytest.skip('OpenAI dependencies not available')

    def test_parse_score_clips_to_valid_range(self):
        try:
            judge = OpenAIJudge(JudgeConfig(model='gpt-4', api_key='asd'))

            assert judge._parse_score('15') == 10.0
            assert judge._parse_score('11.5') == 10.0
            assert judge._parse_score('0.5') == 1.0
        except ImportError:
            pytest.skip('OpenAI dependencies not available')

    def test_parse_score_out_of_10_format_variants(self):
        try:
            judge = OpenAIJudge(JudgeConfig(model='gpt-4', api_key='asd'))

            assert judge._parse_score('7 out of 10') == 7.0

            assert judge._parse_score('8.5 out of 10') == 8.5

            assert judge._parse_score('9/10') == 9.0
            assert judge._parse_score('7.5 / 10') == 7.5

            assert judge._parse_score('I give it 6 out of 10') == 6.0
        except ImportError:
            pytest.skip('OpenAI dependencies not available')

    def test_parse_score_invalid_raises_valueerror(self):
        try:
            judge = OpenAIJudge(JudgeConfig(model='gpt-4', api_key='asd'))

            invalid_responses = [
                'invalid response',
                'no numbers here!',
                'excellent'
                'score: ten',
            ]

            for response in invalid_responses:
                with pytest.raises(ValueError, match='Could not parse'):
                    judge._parse_score(response)
        except ImportError:
            pytest.skip('OpenAI dependencies not available')

    def test_parse_score_empty_raises(self):
        try:
            judge = OpenAIJudge(JudgeConfig(model='gpt-4', api_key='asd'))

            with pytest.raises(ValueError, match='Could not parse'):
                judge._parse_score('')
        except ImportError:
            pytest.skip('OpenAI dependencies not available')

    def test_default_prompt_includes_key_elements(self):
        judge = OpenAIJudge(JudgeConfig(model='gpt-4', api_key='asd'))
        prompt = judge._prompt_template

        assert '{text}' in prompt
        assert '1-10' in prompt or '1 to 10' in prompt
        assert 'score' in prompt.lower()
