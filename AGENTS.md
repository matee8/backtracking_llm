# Agent instructions

`backtracking_llm` is a Python library that generates text with Hugging Face
models and can remove tokens it already generated. An `Operator` decides when.

If `PLANS.md` exists, read it before starting planned work. It lists the open
commits in order, what each must achieve, and the decisions already made. It is
a local file that git does not track, so it may be missing.

## Commands

Set up the environment with `uv sync --all-extras`. Then use `--no-sync`, so
that running a check never changes installed packages.

```bash
uv run --no-sync pytest tests/test_cache.py            # one file
uv run --no-sync pytest tests/test_cache.py -k retried # matching tests

# All of these must pass before work is reported as done
uv run --no-sync python -m compileall -q src
uv run --no-sync pytest
uv run --no-sync ruff check src tests                  # finds mistakes
uv run --no-sync ty check src                          # checks types
uv run --no-sync yapf -dr src tests                    # prints nothing if clean
```

Tool calls sent together may still run one after another. To save time, start
independent checks in one command with `&` and `wait`, for example the tests in
a few parts. Subagents share one machine, so avoid heavy checks in several of
them at once, and do not measure speed next to other work.

`uv run --no-sync yapf -ir src tests` fixes formatting. Do not use
`ruff format`, which would reformat most files.

## Workflow

- Work on one planned commit at a time, then stop so it can be reviewed.
- Leave staging, committing, branching and pushing to the maintainer. Read-only
  git commands are fine. Finish with the `git add` and `git commit` commands to
  run, naming every new file.
- Work directly on `main`.
- Ask before changing dependencies, `uv.lock` or the installed environment.
- Investigate before asking. Then ask everything that would change the result
  in one message, with a suggested default for each question.
- Before planning a larger change, compare at least three realistic approaches,
  including the smallest direct one.
- Keep unrelated fixes out of a commit. Report them instead.
- Report failed, skipped and untested checks plainly. Compare results with a
  baseline before calling a failure new.
- When a commit in `PLANS.md` is finished, update its status there.

## Commit messages

- Use Conventional Commits: `<type>(<scope>): <imperative summary>`. Aim for 50
  characters, never exceed 72, and use no trailing period.
- Add a body only when the reason is not obvious, wrapped at 72 characters with
  `-` bullets. Breaking changes need `!` and a body with migration notes.
- Do not add AI attribution.

## Code

- Write the smallest design that solves today's problem. Prefer plain functions
  and concrete types. Add options, abstractions and extension points only when
  current work needs them.
- Give modules, classes and functions Google-style docstrings with type hints.
  Comment only to explain a reason the code cannot show.
- Import modules or classes, not functions. Existing `typing` imports such as
  `List` and `Optional` are the project style.
- Validate user input early, with errors that name the argument in backticks.
  Catch only specific exceptions.
- Use lazy logging arguments: `logger.info('Read %d files', n)`.
- Measure before optimizing, and include the measurement in the report.

## Tests

- Ship every behavior change with its tests, including failure cases.
- Test behavior, not private attributes or mocked internal calls.
- For a bug fix, confirm that the new test fails on the old code.
- Use tiny randomly initialized models, as in `tests/test_cache.py`. Tests must
  not download models or call external services.
- Set `eos_token_id` explicitly in fixtures. A randomly sampled EOS token ends
  generation early and makes tests flaky.

## Things that are easy to break

- **Cache length:** between steps, the cache holds every token except the
  newest. After a backtrack in a recurrent model it can hold fewer, and the next
  step processes the rest. A row must catch up before it joins a batch. A cache
  of `None` means the whole text is processed again.
- **Correctness check:** output after a backtrack must match the same model run
  without a cache. Test cache changes on every layer type in
  `tests/test_cache.py`.
- **Recurrent layers:** models overwrite their state in place, so snapshots must
  be cloned when saved and when restored.
- **Termination:** token bans and `max_backtracks_per_position` guarantee that
  generation ends. Do not bypass them.
- **Operator state:** operators see every token, but a request to backtrack may
  be ignored. Change state for removed tokens only in `backtrack()`, and clear
  it in `reset()`.
- **`transformers` upper bound:** Nanbeige's custom model code needs the
  `past_key_values` argument, which transformers removes in 5.40.
- **Optional extras:** the core and `benchmark` packages must import without the
  `rl` extra installed.
