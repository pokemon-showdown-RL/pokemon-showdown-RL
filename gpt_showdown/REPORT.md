GPT Showdown lives in `gpt_showdown/` within this repository. The copied
environment, setup scripts, documentation paths, and test instructions were
repaired for this checkout on 2026-11-02.
The source and pinned dependency definitions belong in the repository. The
Python environment, local server, and generated results are excluded by
`.gitignore` and are created locally when setting up or running the project.

The runner supports `gpt-6-luna`, `gpt-6.1-terra`, `gpt-6.1-sol`, and
`gpt-6-astra` through `--model`, with Luna as the default. `--battles` selects the
total battle count and `--concurrency` selects how many run at once. Each model
plays against poke-env's `SimpleHeuristicsPlayer` in `gen9randombattle`.

The completed live runs saved in the project show the following outcomes. All
three used `low` reasoning, a 40-call limit per battle, a 1,024-output-token limit
per request, a 30-second timeout, and zero configured retries.

| Run | Completed | Wins | Losses | Win rate | API calls | Model decisions | Fallbacks | Estimated cost |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Initial Luna smoke test | 1 | 1 | 0 | 100% | 23 | 23 | 0 | $0.0113264 |
| Luna batch, concurrency 20 | 20 | 11 | 9 | 55% | 505 | 505 | 0 | $0.25761035 |
| Sol batch, concurrency 20 | 20 | 19 | 1 | 95% | 456 | 456 | 0 | $3.943821 |

All listed runs completed with zero recorded battle errors and complete API usage
accounting. Each completed battle has a saved summary, readable log, protocol
log, decision trace, and HTML replay. The batches used independently generated
random teams.

| Token usage | Luna smoke | Luna batch | Sol batch |
|---|---:|---:|---:|
| Total input | 69,509 | 1,530,078 | 1,414,410 |
| Cached input reads | 0 | 0 | 0 |
| Cache writes, included in input | 69,440 | 1,528,563 | 1,413,042 |
| Total output | 5,279 | 132,777 | 40,848 |
| Reasoning, included in output | 4,888 | 124,226 | 33,272 |

The costs above are the estimates saved with each run, using verified standard
rates for its selected model. Cache writes and reasoning are accounted for within
the appropriate input and output totals. Estimates exclude taxes and
account-specific billing adjustments. Pricing was verified on 2026-11-02.
[Official pricing](https://developers.openai.com/api/docs/pricing).

An earlier Luna sequence saved four completed battles from a requested 20,
with three wins, one loss, 101 API calls, zero fallbacks, and a recorded estimate
of $0.05183968. Its batch summary represents the four recorded completions.
Partial sequence summary (`results/20261102-142026-244952/batch-summary.json`).

The current validation record includes the following checks.

| Validation | Result |
|---|---|
| Automated test suite after checkout repair | All 19 tests passed, covering model selection, model-specific pricing and reasoning settings, legal actions and Tera, privacy, API failures, timeouts, retry and call budgets, batch output, concurrency, and stopping queued work after failures. |
| Live Luna API and localhost connection | Verified by the smoke test and completed 20-battle batch. |
| Live Sol API and localhost connection | Verified by the completed 20-battle batch. |
| Unpaid localhost baseline | Heuristic-versus-heuristic battle completed in 20 turns. |
| Sequential batch runner | Two unpaid heuristic battles completed with separate outputs. |
| Concurrent batch runner | All 20 unpaid heuristic battles completed, with 10 wins and 10 losses for the first player and zero errors. |
| Simulator-pipe integration | Completed a heuristic battle and a mocked model battle, including forced switches, Terastallization, and fallback after the call cap. |

The implementation uses separate player observations, poke-env's legal-action
mapping, a strict action-ID output schema, and bounded API calls. Cost estimates,
player names, logs, and summaries reflect the selected model. Completed results
are saved after each battle, and the batch summary is replaced atomically.

The historical live artifacts are available locally at the following paths.
These generated files are excluded from Git, so fresh clones create their own
artifacts by running battles.

- Initial Luna summary (`results/20261102-140920-354701/summary.json`)
- Initial Luna readable log (`results/20261102-140920-354701/battle.txt`)
- Initial Luna replay (`results/20261102-140920-354701/replay.html`)
- Completed Luna batch (`results/20261102-142836-725287/batch-summary.json`)
- Completed Sol batch (`results/20261102-144040-298665/batch-summary.json`)
- Sequential runner verification (`results/multi-battle-verified/batch-summary.json`)
- Concurrent runner verification (`results/concurrent-20-verified/batch-summary.json`)
- Model-selection test log (`results/model-selection-tests.log`)
- Tests after directory rename (`results/rename-tests.log`)

Each 20-battle directory contains `battle-001` through `battle-020`, with a
`replay.html` and `summary.json` in each subdirectory. The README contains the
current setup and run commands using the new directory name.
[README](README.md).

Live account access for Terra and Astra remains unverified. Their request
configuration, validation, labels, and cost accounting have been tested with
mocked API responses. Fresh online installation remains unverified because the
environment was prepared using cached Python wheels and a local Showdown checkout.

The repaired repository checkout passed all 19 automated tests and a real local
server check on 2026-11-02. Two concurrent heuristic battles completed with zero
API calls and zero battle errors. The server started with zero crash diagnostics.
Python, pip, activation scripts, and dependency checks resolve to this checkout.
Missing setup scripts, tests, and server runtime files were restored from the
original project copy. Optional filesystem REPL sockets are disabled to avoid
socket path errors in longer checkout paths. The setup script applies this
setting to fresh server installations.

Local validation artifacts are under
`results/checkout-validation-20261102-151158/`, including `unit-tests.log`,
`server.log`, and `battles/batch-summary.json`. Git ignore checks confirmed that
the virtual environment, server, generated results, and `.env` files are excluded.
Git index and HEAD verification matched the initial snapshot.
