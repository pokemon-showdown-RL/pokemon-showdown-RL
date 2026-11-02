GPT Showdown lets an OpenAI model play against poke-env's `SimpleHeuristicsPlayer`
on a local Pokémon Showdown server. It uses `gen9randombattle`, defaults to
`gpt-6-luna`, and supports single battles, sequential batches, and concurrent
batches. The project directory is `gpt_showdown`.

The installed environment was tested on Fedora 44 with Python 3.14.8 and Node
26.11.0. Use Python 3.14 and Node >=22.18.0. Python dependencies are pinned in
`requirements.txt`, and Showdown is pinned in `SHOWDOWN_COMMIT`.

Start at the root of your `pokemon-showdown-RL` checkout. For a fresh setup, run

```bash
cd gpt_showdown
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
./setup_server.sh
```

The `.venv/`, `server/`, and `results/` directories are local generated files
excluded by `.gitignore`. Each fresh clone creates its own Python environment
and server using the commands above. Recreate the virtual environment after
moving a checkout to another machine.

From the repository root in terminal 1, start Showdown and leave it running.

```bash
cd gpt_showdown
./start_server.sh
```

The server listens on `127.0.0.1:8000`. The startup script uses `--no-security`
to permit local bot accounts. Optional filesystem REPL sockets are disabled.
Use Ctrl-C to stop it. To select another port, use
`./start_server.sh 8001` and pass `--port 8001` to the Python runner.
[Poke-env server setup](https://poke-env.readthedocs.io/en/latest/getting_started.html).

From the repository root in terminal 2, set the API key for that terminal session.

```bash
cd gpt_showdown
read -r -s -p 'OpenAI API key: ' OPENAI_API_KEY
```

Paste the key and press Enter. Input stays hidden. Then export it and run one
Luna battle.

```bash
printf '\n'
export OPENAI_API_KEY
.venv/bin/python run.py
```

The program reads the key from `OPENAI_API_KEY`. An absent key produces a labeled
heuristic-only run.

For 20 sequential Luna battles, run

```bash
.venv/bin/python run.py --battles 20
```

For 20 concurrent battles, select the model and concurrency explicitly.

```bash
.venv/bin/python run.py --model gpt-6.1-sol --battles 20 --concurrency 20
```

Replace the model ID with any supported option below. Pricing was verified on
2026-11-02. Rates are USD per million tokens under standard processing.

| Model ID | Ordinary input | Cached input | Output |
|---|---:|---:|---:|
| `gpt-6-luna` (default) | $0.10 | $0.01 | $0.50 |
| `gpt-6.1-terra` | $1.00 | $0.05 | $5.00 |
| `gpt-6.1-sol` | $2.00 | $0.10 | $10.00 |
| `gpt-6-astra` | $10.00 | $1.00 | $50.00 |

Requests, player names, decision logs, summaries, and cost estimates use the
selected model. The selection applies to every battle in that invocation.
[Official pricing](https://developers.openai.com/api/docs/pricing).

Defaults are one battle, concurrency one, 40 API attempts per battle, `low`
reasoning, 1,024 output tokens per attempt, a 30-second API timeout, zero retries,
and a 30-minute deadline per battle. Output limits include reasoning tokens.
These settings can be changed with the corresponding flags.

```bash
.venv/bin/python run.py --model gpt-6-luna --battles 20 --concurrency 4 \
  --max-calls 40 --reasoning-effort low --max-output-tokens 1024 \
  --api-timeout 30 --battle-timeout 1800 --retries 0
```

Each battle has separate players, history, API counters, logs, and a replay. The
40-call budget resets for each battle, allowing up to 800 attempts for 20 games.
Retries count toward the budget. API failures, refusals, invalid actions, and an
exhausted budget use legal heuristic fallback. Combined runs are labeled mixed.
The terminal prints progress as battles finish. A failed or incomplete battle
stops queued battles and allows active battles to finish.

Account request and token limits apply across concurrent calls. `--concurrency 4`
limits the runner to four active battles. Luna and Terra support reasoning
`none`, `low`, `medium`, `high`, `xhigh`, and `max`. Sol and Astra support `low`,
`medium`, `high`, `xhigh`, and `max`. Invalid combinations are rejected before
opening a connection.
[Rate limits](https://developers.openai.com/api/docs/guides/rate-limits),
[model guide](https://developers.openai.com/api/docs/guides/latest-model).

Use `--mode heuristic` for an unpaid heuristic baseline, or `--max-calls 0` to
exercise the model player's fallback. The default mode is `model`. Legacy
`--mode luna` and `--mode astra` flags are aliases for model mode. Model selection
always comes from `--model`, whose default is Luna.

Each invocation creates a new `results/<timestamp>/` directory. `--output` can
specify a new directory. Multi-battle runs use `battle-001`, `battle-002`, and
subsequent subdirectories, with an aggregate `batch-summary.json` updated after
every completed attempt.

| File | Contents |
|---|---|
| `summary.json` | Battle outcome, selected model, decisions, tokens, and cost |
| `decisions.jsonl` | Model observations, actions, fallback reasons, and API usage |
| `battle.txt` | Readable battle events |
| `battle.log` | Showdown protocol events |
| `replay.html` | Browser-viewable replay, using Showdown assets from the internet |
| `batch-summary.json` | Aggregate wins, losses, draws, usage, costs, and individual results |
| `runner.log` | Run warnings and failures |

The Responses API receives a compact view of the acting player's information,
revealed opponents, field effects, recent history, and legal action IDs. Poke-env's
mask, strict action conversion, and valid orders handle moves, switches, forced
switches, Struggle, and Terastallization. Structured output returns one action ID.
The model receives only information available to its own player.
[Action mapping](https://poke-env.readthedocs.io/en/latest/examples/action_mapping_and_strict_modes.html),
[structured outputs](https://developers.openai.com/api/docs/guides/structured-outputs).

Costs include ordinary input, cache reads, cache writes, and output. Reasoning is
included in output. The requested 30-minute cache writes cost 1.25 times the
ordinary input rate. Twelve-hour writes cost 2.5 times that rate. Above 272K input
tokens, input rates double and output rates increase by 1.5 times. When usage is
missing, `cost_complete=false` marks the estimate as partial. Estimates exclude
taxes and account-specific billing adjustments.
[Cache accounting](https://developers.openai.com/api/docs/guides/prompt-caching).

Run the tests and an unpaid server check with

```bash
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python run.py --mode heuristic --battles 2 --concurrency 2
```

Optional offline integration tests use the real Showdown simulator with mocked
model responses.

```bash
.venv/bin/python tests/pipe_battle.py --output results/new-pipe-baseline
.venv/bin/python tests/pipe_battle.py --adapter --output results/new-pipe-adapter
```

The latest completed live batches recorded 11 wins from 20 for Luna at an
estimated $0.25761035, and 19 wins from 20 for Sol at $3.943821. Both used `low`
reasoning, concurrency 20, and zero fallbacks. Full results, token usage, test
coverage, and local artifact paths are in the report. Generated battle artifacts
are available on the machine that ran the battles.
[Report](REPORT.md).
