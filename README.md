# Backtracking LLM

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![PyPI version](https://badge.fury.io/py/backtracking-llm.svg)](https://badge.fury.io/py/backtracking-llm)
[![Build Status](https://github.com/matee8/backtracking_llm/actions/workflows/minimal-supported-dependencies.yml/badge.svg)](https://github.com/matee8/backtracking_llm/actions/workflows/minimal-supported-dependencies.yml)

A Python library for running large language models with a backtracking
mechanism, allowing the model to dynamically revise and "undo" its own generated
tokens to improve output quality.

This project is the official implementation accompanying the research presented
at AI conferences.

## Core Concepts

Standard autoregressive language models generate text one token at a time, and
each token is chosen irreversibly. This can lead to compounding errors, where a
single poor token choice results in a low-quality or nonsensical completion.

**Backtracking LLM** introduces a "self-correction" step into the generation
loop. After a token is sampled, a decision function (an `Operator`) evaluates
the choice. If the choice is deemed low-quality (e.g., it's a repetitive token
or the model's confidence was too low), the generator can "backtrack,"
effectively erasing the last N tokens and attempting a different generation
path.

This is managed by two primary components:

-   `Generator`: The core engine that wraps a `transformers` model and
    tokenizer. It manages the token-by-token generation loop, including the
    stateful KV cache, and executes the backtracking logic when instructed.
-   `Operator`: A pluggable rule that decides when to backtrack. The library
    provides a suite of operators based on different heuristics, such as token
    probability, distribution entropy, and repetition.

## Features

-   Backtracking Mechanism: A simple yet powerful way to add a self-correction
    loop to standard LLM inference.
-   Pluggable Decision Operators: A collection of built-in rules for controlling
    backtracking, from simple probability thresholds to n-gram overlap detection.
-   Batched Generation: Several prompts are processed at the same time, and each
    one backtracks independently.
-   High-Level Chat Pipeline: A stateless `ChatPipeline` that correctly handles
    multi-turn conversations using model-specific chat templates.
-   Robust Benchmarking Suite: A complete, configuration-driven pipeline for
    evaluating backtracking performance.

    -   Integrates with `lm-evaluation-harness` to run on standard NLP tasks.
    -   Includes hyperparameter optimization with `optuna` to find the best
        `Operator` settings.
    -   Continues interrupted runs, and supports thinking models and 4-bit
        quantization.

-   Reinforcement Learning (RL) Training: Train custom backtracking policies
    using PPO.

    -   Uses `stable-baselines3` to train an agent that observes generation
        statistics (entropy, confidence, repetition).
    -   Rewards correct answers, or scores from an LLM judge, with intermediate
        reward shaping.

-   Interactive CLI: A user-friendly command-line interface (`backtracking-llm`)
    for interactively chatting with any Hugging Face model, with full support
    for configuring backtracking.
-   Built on `transformers`: Fully compatible with the Hugging Face ecosystem,
    allowing you to use thousands of pretrained models.

## Installation

This library requires Python 3.11+.

### Standard Installation

For using the generation and chat features in your projects.

```bash
pip install backtracking-llm
```

### For Benchmarking and Development

To run the benchmarking suite, you must install the `[benchmark]` extra, which
includes `lm-evaluation-harness`, `optuna`, and other necessary dependencies.

```bash
pip install "backtracking-llm[benchmark]"
```

### For RL Training

To train custom RL policies, install the `[rl]` extra.

```bash
pip install "backtracking-llm[rl]"
```

### Qwen3.5 on a GPU

Loading Qwen3.5 on a GPU can fail with `ImportError: cannot import name 'extra'
from 'triton.experimental.gluon.language'`. By default, `transformers` downloads
optimized GPU code, which does not work with the `triton` version that PyTorch
2.8 installs. Turn it off before you start Python:

```bash
export USE_HUB_KERNELS=NO
```

Warnings about slower reference implementations are then expected.

## Quickstart

### 1. Interactive Chat (CLI)

The easiest way to get started is with the built-in interactive CLI. Simply
provide a model name from the Hugging Face Hub.

**Basic Usage:**

```bash
backtracking-llm "Qwen/Qwen2.5-0.5B-Instruct"
```

**Usage with a Backtracking Operator:**

This example will load the model and use the `Repetition` operator to prevent
the model from repeating the same token more than twice.

```bash
backtracking-llm "Qwen/Qwen2.5-0.5B-Instruct" --operator repetition
```

### 2. Library Usage in Python

You can easily integrate the `Generator` into your own Python projects.

```python
import logging
from backtracking_llm.generation import Generator
from backtracking_llm.decision import Repetition

logging.basicConfig(level=logging.INFO)

generator = Generator.from_pretrained('gpt2')

repetition_operator = Repetition(max_repetitions=2)

prompt = ('The best thing about AI is its ability to learn and adapt. For '
          'example, AI can learn to play games, write stories, and even create '
          'art. This is because AI is constantly learning, learning, learning')

completion = generator.generate(
    prompt,
    operator=repetition_operator,
    max_new_tokens=50,
    backtrack_every_n=1
)

print(f"\nPrompt: {prompt}")
print(f"Completion: {completion}")
```

`generate` also accepts `temperature` (0 always selects the most likely token),
`top_k`, `top_p`, `presence_penalty`, `stop_sequences` and `seed`. For models that
think first, pass `think_end_token`, e.g. `</think>`, to leave the reasoning out
of the result.

To process several prompts at the same time, use `generate_batch`. It takes the
same options, but `seeds` with one seed for each prompt instead of `seed`:

```python
completions = generator.generate_batch(
    ['Once upon a time', 'The capital of France is'],
    batch_size=2,
    operator=repetition_operator,
    max_new_tokens=50,
    seeds=[0, 1]
)
```

After a backtrack, the first removed token cannot be chosen again at its
position until an earlier token changes. Generation returns to the same position
at most `max_backtracks_per_position` times (5 by default), so it always ends.

### 3. Custom Operators

An operator is any object with these three methods:

```python
class LongTokenLimit:
    """Removes a token if there are too many long ones."""

    def __init__(self, max_long_tokens=20):
        self.max_long_tokens = max_long_tokens
        self._tokens = []

    def __call__(self, logits, probabilities, position, token):
        """Returns how many tokens to remove, or 0."""
        self._tokens.append(token)
        n_long = sum(len(token) > 8 for token in self._tokens)
        return 1 if n_long > self.max_long_tokens else 0

    def backtrack(self, n_tokens):
        """Reverts the state when tokens are removed."""
        del self._tokens[max(0, len(self._tokens) - n_tokens):]

    def reset(self):
        """Clears the state before a new generation."""
        self._tokens.clear()
```

Only change the state for removed tokens in `backtrack`, because a request to
backtrack may be ignored.

## Benchmarking

The library includes a powerful command-line script for running reproducible
benchmarks. The entire process is controlled by a single YAML configuration
file.

**1. Create a Configuration File**

Create a file, e.g., `experiment.yaml`, to define your benchmark run.

```yaml
# experiment.yaml
model_name_or_path: "Qwen/Qwen2-0.5B-Instruct"
device: "cpu"

run_baseline: true

operator_to_tune: "ProbabilityThreshold"

evaluation:
  tasks: ["gsm8k"]
  num_fewshot: 5
  limit: 50
  apply_chat_template: true
  batch_size: 4
  seed: 0
  output_dir: "benchmark_results/gsm8k_qwen"

generation:
  max_new_tokens: 256
  temperature: 0.7
  top_k: 50
  top_p: 0.95

hpo:
  n_trials: 20
  search_space:
    min_probability: [0.01, 0.3]
    backtrack_count: [1, 3]
```

**2. Run the Benchmark**

Execute the benchmarking script from your terminal, pointing it to your
configuration file.

```bash
backtracking-llm-benchmark --config experiment.yaml --verbose
```

The runner will execute the pipeline as defined: run the baseline, then run the
20-trial hyperparameter search. All results will be saved as JSON files in the
`benchmark_results/gsm8k_qwen` directory.

Every finished response is saved in its `responses` directory, with the
reasoning, the number of tokens and backtracks, and whether `max_new_tokens` cut
it off. If a run is interrupted, start it again with the same configuration to
continue. Delete that directory to generate everything again, for example after
changing a policy file that an operator loads.

`limit` always uses the first questions. To choose them yourself, for example to
keep tuning and final questions apart, list their numbers for each task instead:

```yaml
evaluation:
  tasks: ["mmlu_pro_math", "mmlu_pro_law"]
  samples:
    mmlu_pro_math: [0, 5, 10]
    mmlu_pro_law: [3, 4]
```

For a model that thinks before it answers, turn thinking on and name the token
that ends it. Only the text after this token is scored:

```yaml
evaluation:
  tasks: ["aime25"]
  apply_chat_template: true
  enable_thinking: true
  think_end_token: "</think>"
```

Only tasks that generate text are supported.

The tasks `ifbench` and `livecodebench_v6` need their official scorers, which
come from [IFBench](https://github.com/allenai/IFBench) and
[LiveCodeBench](https://github.com/LiveCodeBench/LiveCodeBench). The runner only
saves the responses. LiveCodeBench runs the generated code, so score them in a
container without network access. With Docker, run this from a clone of this
repository, with `sudo` where your system needs it:

```bash
python scripts/score_benchmarks.py prepare benchmark_results
docker build --tag scorers scripts/scorers
docker run --rm --network=none --cap-drop=ALL --pids-limit=512 --memory=8g \
    --security-opt=no-new-privileges --user="$(id -u):$(id -g)" \
    --volume="$PWD/scoring:/jobs" scorers
python scripts/score_benchmarks.py collect benchmark_results
```

`prepare` copies all responses without a score to the directory `scoring`, which
is the only one that the container can access. It also downloads 4.5 GB of test
cases for LiveCodeBench. `collect` copies the results next to the responses.
Delete `scoring` afterwards.

The IFBench scorer counts prompts without a response as failed, but the
comparison below only uses the prompts that were answered.

Then compare the finished runs with the baseline of the same model:

```bash
python scripts/compare_benchmarks.py benchmark_results/final
```

It prints the difference for each operator with a 95% interval. An interval that
contains 0 means that the difference can be due to chance. "Unfinished" is the
share of answers that `max_new_tokens` cut off.

`scripts/run_benchmarks.py` runs our own benchmarks this way, for four small
models on one GPU with 8 GB:

```bash
python scripts/run_benchmarks.py tune --dry-run  # only lists the jobs
python scripts/run_benchmarks.py tune
python scripts/compare_benchmarks.py benchmark_results/tune
# Add the best settings to CHOSEN_CONFIGURATIONS in the script, then:
python scripts/run_benchmarks.py final
python scripts/run_benchmarks.py thinking
```

Run a command again to continue after an interruption, or to retry failed jobs.
Compare each phase on its own. The comparison stops with an error if a directory
contains several phases, or the same answer twice.

With `--baseline-only`, a phase runs without operators, and needs no chosen
settings. The phase `aime` runs AIME for Qwen3.5-2B with up to 32,768 tokens per
answer, and needs a GPU with 16 GB. The phase `validate` runs IFEval, to compare with published
scores. It needs `uv pip install langdetect immutabledict`.

To load a model in 4 bits, add:

```yaml
model_kwargs:
  quantization_config:
    quant_method: bitsandbytes
    load_in_4bit: true
    bnb_4bit_compute_dtype: bfloat16
```

## Reinforcement Learning (RL) Training

You can train a custom neural network policy to control backtracking, rather
than relying on fixed heuristics. The library provides a complete training
pipeline using Proximal Policy Optimization (PPO).

**1. Prepare Data**

Create a JSON Lines file with a `prompt` and its correct `answer` on every line.
A generation is rewarded if its final answer is correct: the content of the last
`\boxed{}`, or else the last number.

Prompts reach the model unchanged, so apply the chat template of
instruction-tuned models yourself. For example, with the GSM8K training set
(requires `pip install datasets`):

```python
import json

from datasets import load_dataset
from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained('Qwen/Qwen2.5-0.5B-Instruct')

with open('prompts.jsonl', 'w', encoding='utf-8') as f:
    for row in load_dataset('openai/gsm8k', 'main', split='train'):
        question = (f'{row["question"]}\n'
                    'Put your final answer within \\boxed{}.')
        prompt = tokenizer.apply_chat_template([{
            'role': 'user',
            'content': question
        }],
                                               tokenize=False,
                                               add_generation_prompt=True)
        f.write(json.dumps({'prompt': prompt, 'answer': row['answer']}) + '\n')
```

Never train on questions that you use for benchmarking.

**2. Create Configuration**

Create a `rl_config.yaml` file:

```yaml
model_name_or_path: "Qwen/Qwen2.5-0.5B-Instruct"
output_dir: "rl_output"
device: "cuda"

env:
  max_backtrack: 5
  max_seq_length: 128
  # Use the same settings as for generation with the trained policy
  temperature: 0.7
  top_k: 20
  top_p: 0.8
  # For prompts that turn thinking on: score only the text after this token
  # think_end_token: "</think>"

training:
  total_timesteps: 10000
  learning_rate: 0.0003

shaping:
  backtrack_action_penalty: 0.05
  repetition_penalty_weight: 0.1
```

To train on text without a correct answer, let an LLM score it from 1 to 10. The
prompts can then also be in a plain text file with one prompt per line:

```yaml
judge:
  model: "gpt-4.1"
  api_key: "sk-..."  # Or set OPENAI_API_KEY env var
```

**3. Run Training**

```bash
backtracking-llm-train-rl --config rl_config.yaml --prompts prompts.jsonl
```

This will save a `policy.zip` file in your output directory, and a checkpoint in
`checkpoints/` after every `n_steps` training steps.

**4. Use the Trained Policy**

You can load the trained policy using the `RlPolicyOperator`:

```python
from pathlib import Path
from backtracking_llm.generation import Generator
from backtracking_llm.rl.operators import RlPolicyOperator

generator = Generator.from_pretrained('Qwen/Qwen2.5-0.5B-Instruct')

# Use the `max_seq_length` and the sampling settings from training
rl_operator = RlPolicyOperator(policy_path=Path('rl_output/policy.zip'),
                               max_seq_length=128)

completion = generator.generate(
    'Once upon a time',
    operator=rl_operator,
    max_new_tokens=100,
    temperature=0.7,
    top_k=20,
    top_p=0.8
)
```

## Examples

Check the `examples/` directory for runnable scripts:

-   `basic_generation.py`: How to generate with backtracking enabled.
-   `interactive_chat.py`: How to have an interactive conversation with
    backtracking enabled.
-   `basic_benchmarking.py`: Programmatic benchmarking workflow.
-   `rl_training.py`: How to launch RL training from Python code.

## Available Backtracking Operators

You can pass any of these operators to the `Generator`. The CLI option
`--operator` accepts all of them except `RlPolicyOperator`, in lowercase with
underscores, e.g. `ngram_overlap`.

| Operator                  | Description                                                                  |
| ------------------------- | ---------------------------------------------------------------------------- |
| `ProbabilityThreshold`    | Backtracks if a chosen token's probability is below a threshold.             |
| `EntropyThreshold`        | Backtracks if the probability distribution is too uncertain (high entropy).  |
| `ProbabilityMargin`       | Backtracks if the confidence margin between the top two tokens is too small. |
| `ProbabilityDrop`         | Backtracks if the probability drops sharply compared to the previous token.  |
| `ProbabilityTrend`        | Backtracks if probability drops below a moving average of recent tokens.     |
| `Repetition`              | Backtracks on excessive consecutive token repetitions.                       |
| `NGramOverlap`            | Backtracks when a sequence of N tokens is repeated.                          |
| `LogitThreshold`          | Backtracks if a chosen token's logit is below a threshold.                   |
| `CycleRepetition`         | Backtracks when the same sequence of tokens keeps repeating in a loop.       |
| `WindowedSurprisal`       | Backtracks if a whole span of recent tokens is unlikely on average.          |
| `RlPolicyOperator`        | Uses a trained Stable Baselines 3 policy to decide.                          |

## Contributing

Contributions are welcome! Please see the [CONTRIBUTING.md](CONTRIBUTING.md)
file.

## License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file
for details.
