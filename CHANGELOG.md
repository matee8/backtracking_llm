# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

-   `presence_penalty` lowers the logits of tokens that the generated text
    already contains. The published scores of Qwen3.5 0.8B and 2B were measured
    with a value of 1.5. It is off by default, and also available for
    benchmarks.

### Changed

-   Operators raise an `IndexError` if `position` is too high, instead of
    logging a warning and not backtracking. The `Generator` always passes a
    valid position.

### Fixed

-   Tokens are sampled from 32-bit logits, as in `transformers`. At 16-bit,
    rounding slightly changed the probabilities, so models in half precision can
    now generate other texts with the same seed.
-   With `apply_chat_template`, benchmarks stop again at stop texts that cut out
    a short answer, such as the "." of `triviaqa`. Version 0.4.1 ignored all
    stop texts. Those that separate questions, such as "Question:", are still
    ignored, and with `enable_thinking` all of them are.
-   Benchmarks write their results file last and in one step. After an
    interruption, it could be incomplete, or exist without the files for the
    IFBench and LiveCodeBench scorers.
-   `backtracking-llm-benchmark` rejects unknown settings at the top level of
    the configuration file. A misspelled `operator_to_tune` was ignored, so
    only the baseline ran.
-   Benchmark configurations with both `operator_params` and `hpo` are rejected.
    Tuning ignored `operator_params`. To keep a parameter fixed while tuning,
    give it a range with two equal values in `search_space`.
-   `backtracking-llm --verbose` shows log messages again.
-   The default model of the LLM judge is `gpt-4.1`, because OpenAI shut down
    `gpt-4-turbo-preview`.

## [0.4.1] - 2026-12-27

### Fixed

-   With `apply_chat_template`, the tasks `aime24` and `aime25` now ask for the
    answer in `\boxed{}`. Correct answers in other formats were scored as
    wrong.
-   With `apply_chat_template`, benchmarks no longer stop at the stop texts of a
    task. Answers of chat models that contained "Question:" were cut off.

## [0.4.0] - 2026-12-26

**Repeat benchmarks from earlier versions.** They ignored the configured
`temperature`, `top_k` and `backtrack_every_n`, and always sampled with a
temperature of 1.0 and a `top_k` of 50. Generations that failed were scored as
wrong answers.

### Migration

-   Use Python 3.11 or newer, `transformers` 5.27 to 5.39 and `torch` 2.6 or
    newer.
-   Add a `reset()` method to custom operators. It is called before every
    generation and must clear all state. `backtrack()` is now required too.
-   In custom operators, only revert state in `backtrack()`, because a requested
    backtrack may be ignored. Operators are now called for every token, whatever
    the value of `backtrack_every_n`.
-   Pass `evaluation` to `BenchmarkingConfig` as a keyword argument, with at
    least one task. Both are now required.
-   Choose benchmark tasks that generate text. Tasks that compare likelihoods,
    such as most multiple-choice tasks, are rejected, because backtracking never
    affected their scores.
-   Train RL policies again, because observations now have five values. Remove
    `policy_type` from RL configurations.
-   Provide RL prompts with answers in a `.jsonl` file, or configure a `judge`.
    There is no default LLM judge any more.
-   Custom judges receive an `Example` as the first argument of `score()`,
    prompt providers return `Example` objects, and `BacktrackingEnv` takes a
    `prompt_provider`. Its sessions must stop after `max_seq_length` new tokens.

### Added

-   Batched generation with `Generator.generate_batch()` and `stream_batch()`.
    Every prompt backtracks independently.
-   Support for models with sliding window, recurrent and convolutional layers,
    such as Qwen3.5.
-   `CycleRepetition` operator, which stops loops that repeat up to 1,024
    tokens, and `WindowedSurprisal` operator, which removes unlikely spans of
    tokens.
-   Generation options `top_p`, `seed`, `think_end_token` and
    `max_backtracks_per_position`, and the CLI option `--top-p`.
-   Benchmark options `apply_chat_template`, `enable_thinking`,
    `think_end_token`, `batch_size`, `seed` and `samples`, which selects
    questions by number.
-   Benchmarks save every finished response, so an interrupted run can continue.
    The files also contain the reasoning, the number of tokens and backtracks,
    and whether the token limit cut the response off.
-   Benchmark tasks `ifbench` and `livecodebench_v6`, which save responses for
    the official scorers.
-   Loading models in 4 bits for benchmarks with `bitsandbytes`.
-   RL rewards for correct answers, without an LLM.
-   RL options `temperature`, `top_k`, `top_p` and `think_end_token`, and
    checkpoints during training.

### Changed

-   The first removed token cannot be chosen again at its position until an
    earlier token changes. Generation returns to the same position at most
    `max_backtracks_per_position` times, so it always ends.
-   RL training uses PPO with a small MLP instead of a recurrent policy, and a
    default `gamma` of 0.999.
-   RL episodes end after at most twice `max_seq_length` steps, and policies see
    the probability of the chosen token.
-   The LLM judge sees the prompt, and uses the retries of the OpenAI client.
-   A failed generation or tuning trial stops a benchmark instead of counting as
    a bad score. Wrong operator names, operator parameters and tuning tasks are
    reported before the model is loaded.
-   Benchmark models are loaded directly onto `device`.
-   Operators are dataclasses.

### Removed

-   `MockJudge`, which was only meant for tests.
-   `SB3LstmWrapper` and the dependencies `sb3-contrib` and `tenacity`.

### Fixed

-   A temperature of 0 now always selects the most likely token. It sampled with
    a temperature of 1.0 before.
-   The prompt was processed twice after all generated tokens were removed,
    which changed the following text.
-   Generation now stops at every end token of a model, not only at the one of
    its tokenizer.
-   `Generator.from_pretrained()` did not pass `trust_remote_code` to the
    tokenizer, so models with custom tokenizer code could not be loaded.
-   Prompts with a chat template no longer start with two BOS tokens.
-   Operators kept state from earlier generations, and did not restore it
    correctly after backtracking.
-   `NGramOverlap` forgot every n-gram after backtracking.
-   A `top_k` of 1 crashed operators.
-   Trained RL policies could not be used for generation, because they were
    saved and loaded with different algorithms.
-   RL policies saw other repetition values during generation than in training
    when several tokens decode to the same text, as in emoji.
-   RL training crashed with `device: auto`, and stopped at random during the
    environment check.
-   The settings `judge_prompt_template` and `max_retries` had no effect.
-   `--shuffle-prompts` ignored the training seed.
-   The LLM judge read "Based on 3 criteria: 8/10" as a score of 3.

## [0.3.1] - 2025-12-01

### Added

-   Added "Single Evaluation" mode to the benchmarking pipeline.
-   Added `model_kwargs` to `RLConfig`.
-   Updated benchmark operator resolution to support classes from `backtracking_llm.rl.operators`.

### Fixed

-   Fixed `RlPolicyOperator` initialization to correctly accept file paths as
    strings (previously required `pathlib.Path` objects).

## [0.3.0] - 2025-11-19

### Added

-   Full Reinforcement Learning pipeline for training custom backtracking policies (`backtracking-llm-train-rl`).
-   `RlPolicyOperator` for executing trained PPO policies during inference.
-   Gymnasium environment with LLM-as-a-Judge scoring and intermediate reward shaping.
-   `GenerationSession` class for fine-grained, stateful control over the generation loop.

### Fixed

-   Fixed critical state leakage in CLI chat sessions where operators retained history between turns.
-   Fixed "amnesia" bug in `NGramOverlap` where backtracking erased too much history.
-   Fixed greedy decoding to be truly deterministic when `temperature` is set to 0.

## [0.2.3] - 2025-10-19

### Fixed

-   Removed memory profiling from main benchmarking script.

## [0.2.2] - 2025-10-18

### Added

-   Added configuration option for passing keyword arguments to model loading.
-   Every hyperparameter search trial is saved in a CSV file.

### Fixed

-   Allowed code execution within benchmarks.
-   Best results are now correctly saved in a JSON file.

## [0.2.1] - 2025-10-07

### Fixed

-   Changed path of benchmarking script to actual path in the library.

## [0.2.0] - 2025-10-03

### Added

-   Introduced a configuration-driven benchmarking module for evaluating
    backtracking performance.
-   Integration with `lm-evaluation-harness` for running standardized NLP
    benchmarks.
-   Hyperparameter optimization using `optuna` to find the best `Operator`
    settings.
-   New CLI script for launching benchmark runs from a YAML configuration file.

### Fixed

-   Corrected the stop sequence handling to robustly and automatically stop on
    both the model's EOS token and user-defined sequences, preventing premature
    generation termination.

## [0.1.0] - 2025-09-04

### Added

- Initial public release.
- Core `Generator` class for text eneration with a novel backtracking mechanism.
- A suite of `Operator` classes for controlling backtracking logic.
- Stateless `ChatPipeline` for easy, multi-turn conversational interactions.
- Interactive `backtracking-llm` CLI for local-first chatting.

[Unreleased]: https://github.com/matee8/backtracking_llm/compare/v0.4.1...HEAD
[0.1.0]: https://github.com/matee8/backtracking_llm/releases/tag/v0.1.0
[0.2.0]: https://github.com/matee8/backtracking_llm/releases/tag/v0.2.0
[0.2.1]: https://github.com/matee8/backtracking_llm/releases/tag/v0.2.1
[0.2.2]: https://github.com/matee8/backtracking_llm/releases/tag/v0.2.2
[0.3.0]: https://github.com/matee8/backtracking_llm/releases/tag/v0.3.0
[0.3.1]: https://github.com/matee8/backtracking_llm/releases/tag/v0.3.1
[0.4.0]: https://github.com/matee8/backtracking_llm/releases/tag/v0.4.0
[0.4.1]: https://github.com/matee8/backtracking_llm/releases/tag/v0.4.1
