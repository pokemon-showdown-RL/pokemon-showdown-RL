# Pokemon Showdown RL Agent

The `gpt_showdown/` prototype runs selectable OpenAI models against a heuristic
Pokémon bot, with batch execution, concurrency, usage accounting, and replays.
Its setup instructions use paths relative to this checkout.
[GPT Showdown setup and usage](gpt_showdown/README.md).

## Server Setup

Training runs against a local [Pokémon Showdown](https://github.com/smogon/pokemon-showdown)
server extended with a custom chat plugin (`plugins/rlspawn.ts`) that mass-spawns self-play
battles. Showdown itself lives **outside this repo** — we only keep the plugin here and
symlink it into a checkout.

**Requirements:** Node.js **v22+** and `git`.

### Quick start

```bash
# Clones Showdown (if needed), symlinks the plugin, installs config.js, and builds.
scripts/setup-showdown.sh /path/to/pokemon-showdown
```

Then launch a server:

```bash
cd /path/to/pokemon-showdown
node pokemon-showdown start --no-security --port 8000
```

`--no-security` lets the RL bot accounts log in freely. A healthy boot ends with
`Worker 1 now listening on 0.0.0.0:8000`.

### Layout

| Path | What it is |
| :--- | :--- |
| `plugins/rlspawn.ts` | The **canonical** plugin — the only copy you edit. |
| `showdown-config.js` | Server config used by the setup script (REPL disabled). |
| `scripts/setup-showdown.sh` | Reproducible setup: clone + symlink + config + build. |
| `<external>/pokemon-showdown/` | The Showdown checkout (gitignored; **not** in this repo). |

The plugin is symlinked to `server/chat-plugins/rlspawn.ts` in the checkout, so there is a
single source of truth. Its `../rooms` / `../users` imports require the top-level
`chat-plugins/` location — don't move it into a subdirectory.

### Editing the plugin

Edit `plugins/rlspawn.ts`, then rebuild the checkout so the change compiles into `dist/`:

```bash
cd /path/to/pokemon-showdown && node build
```

### Custom commands added by the plugin

| Command | Purpose |
| :--- | :--- |
| `/rlautospawn u1, u2, format, N` | Keep **N** live battles running between two bot accounts. |
| `/rlactive` | Return a CSV of the caller's active battle room IDs (reconciliation). |
| `/rlrescue <room>` | Force-expire a stalled room. |
| `/rlautooff u1, u2, format` | Stop the autospawner for a pair. |

Point your training code's `PS_DIR` at the external checkout.