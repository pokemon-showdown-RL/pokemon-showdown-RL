"""Head-to-head arena: the RL agent, the fine-tuned Qwen adapter, and an OpenAI model (Sol by default)
play one-on-one gen9randombattle games on a local Pokémon Showdown server.

Start the server first (terminal 1):   api/start_server.sh
Then, from the repository root (terminal 2):
    read -r -s -p 'OpenAI API key: ' OPENAI_API_KEY; printf '\\n'; export OPENAI_API_KEY
    finetune/.venv/bin/python arena/run.py --games 40

Each game uses fresh player objects, so Sol's per-battle API call budget resets every game.
Results go to arena/results/<timestamp>/ (all JSON, written as each game finishes):
  summary.json         win rates, CIs, spend per pairing (rewritten after every game)
  games.jsonl          one line per game: winner, turns, seconds, Sol calls/tokens/cost
  games/<id>.json      everything about one game: both teams, every decision from both sides
                       (RL: full legal-action probabilities + value estimate; Sol: observation,
                       chosen action, per-call token usage and cost; Qwen: options + choice),
                       per-turn HP/remaining timeline, structured events, raw protocol lines
  decisions.jsonl      every decision from every game, one per line (easy to load into pandas)
  replays/<id>.html    Showdown replay viewer for each finished game
  sol/<id>/decisions.jsonl  the API agent's raw log (source for the Sol part of games/<id>.json)
"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import math
import os
import secrets
import sys
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for extra in (ROOT, ROOT / "api", ROOT / "finetune"):
    sys.path.insert(0, str(extra))

AGENTS = ("rl", "qwen", "sol")
LABELS = {"rl": "RL", "qwen": "Qwen", "sol": "Sol"}
DEFAULT_PAIRINGS = "rl-sol,rl-qwen,qwen-sol"


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="One-on-one matches between the RL, Qwen and OpenAI agents.")
    p.add_argument("--games", type=int, default=40, help="Games per pairing (default 40)")
    p.add_argument("--pairings", default=DEFAULT_PAIRINGS,
                   help=f"Comma-separated pairs from {AGENTS} (default {DEFAULT_PAIRINGS})")
    p.add_argument("--rl", default=str(ROOT / "models" / "states-000200000000.pt"), help="RL checkpoint")
    p.add_argument("--rl-greedy", action="store_true",
                   help="RL picks its top action instead of sampling (sampling matches rl/ evaluation)")
    p.add_argument("--qwen", default=str(ROOT / "finetune" / "outputs" / "qwen-pokemon" / "adapter-nov29"),
                   help="Local LoRA adapter folder (or a Hugging Face repo id)")
    p.add_argument("--sol-model", default="gpt-6.1-sol", help="OpenAI model for the API agent")
    p.add_argument("--reasoning-effort", default="low")
    p.add_argument("--max-calls", type=int, default=100,
                   help="API calls per game before heuristic fallback (default 100, enough for a full game)")
    p.add_argument("--max-output-tokens", type=int, default=1024)
    p.add_argument("--api-timeout", type=float, default=30.0)
    p.add_argument("--max-cost", type=float, default=25.0,
                   help="Stop starting new games once estimated API spend reaches this many USD (default 25)")
    p.add_argument("--max-api-errors", type=int, default=3,
                   help="Stop starting new games when one game gets this many HTTP errors from the API")
    p.add_argument("--allow-no-key", action="store_true",
                   help="Run API pairings without OPENAI_API_KEY (that side plays the heuristic fallback)")
    p.add_argument("--concurrency", type=int, default=4, help="Games played at once within a pairing")
    p.add_argument("--battle-timeout", type=float, default=1800.0, help="Seconds before a game is abandoned")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--device", default="cpu")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--output", help="Results directory (default arena/results/<timestamp>)")
    args = p.parse_args(argv)
    pairs = []
    for raw in args.pairings.split(","):
        a, _, b = raw.strip().partition("-")
        if a not in AGENTS or b not in AGENTS or a == b:
            p.error(f"Bad pairing {raw!r}; use two different agents from {AGENTS}, e.g. rl-sol")
        pairs.append((a, b))
    if min(args.games, args.concurrency) < 1:
        p.error("--games and --concurrency must be positive")
    args.pairs = pairs
    return args


ACTION_KINDS = {**{i: "move" for i in range(4)}, **{i: "switch" for i in range(4, 10)},
                **{i: "tera_move" for i in range(10, 14)}}


def _name(value):
    return value.name.lower() if hasattr(value, "name") else value


def order_label(choice, kwargs=None):
    """Readable label for a poke-env order target (Move or Pokemon)."""
    if choice == "DEFAULT" or choice is None:
        return "default"
    if hasattr(choice, "species"):
        return f"switch {choice.species}"
    label = f"move {getattr(choice, 'id', choice)}"
    return label + " (tera)" if kwargs and kwargs.get("terastallize") else label


def rl_player_class():
    """SavedModelPlayer that also logs every decision with its full policy distribution."""
    import torch
    from poke_env.player import DefaultBattleOrder
    from rl.src.algo.distributions import masked_logits, masked_sample
    from rl.src.env.players import SavedModelPlayer
    from rl.src.obs.actions import map_index_to_order

    class ArenaRLPlayer(SavedModelPlayer):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.decision_log = []

        async def choose_move(self, battle):
            observation = self.assembler.assemble(battle, events=self.pop_events(battle.battle_tag))
            obs = torch.from_numpy(observation[None]).to(self.device)
            with torch.no_grad():
                logits, _values, expected, *_ = self.model(obs)
                start, end = self.assembler.offsets["action_mask"]
                mask = obs[:, start:end]
                action, *_ = masked_sample(logits, mask, greedy=self.greedy)
                probs = torch.softmax(masked_logits(logits, mask), dim=-1)[0]
            self.decisions += 1
            index = int(action)
            choice, kwargs = map_index_to_order(index, battle)
            legal = []
            for i in range(probs.shape[0]):
                if mask[0, i] > 0.5:
                    target, extra = map_index_to_order(i, battle)
                    legal.append(dict(index=i, kind=ACTION_KINDS.get(i), label=order_label(target, extra),
                                      prob=round(float(probs[i]), 5)))
            self.decision_log.append(dict(
                agent="rl", turn=battle.turn, source="model", action_index=index,
                action_kind=ACTION_KINDS.get(index), choice=order_label(choice, kwargs),
                chosen_prob=round(float(probs[index]), 5),
                entropy=round(float(-(probs.clamp_min(1e-12).log() * probs).sum()), 5),
                expected_value=round(float(expected.reshape(-1)[0]), 5),
                greedy=self.greedy, legal_actions=legal,
                active=getattr(battle.active_pokemon, "species", None),
                opponent_active=getattr(battle.opponent_active_pokemon, "species", None)))
            return DefaultBattleOrder() if choice == "DEFAULT" else self.create_order(choice, **kwargs)

    return ArenaRLPlayer


def qwen_player_class():
    """QwenPlayer that logs the numbered options it saw and the one it picked."""
    from qwen_pokemon.players import make_players
    from qwen_pokemon.prompts import describe

    _, QwenPlayer = make_players()

    class ArenaQwenPlayer(QwenPlayer):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.decision_log = []

        async def choose_move(self, battle):
            text, options = describe(battle)
            if not options or len(options) > 9:
                source, idx = "random_fallback", None
                order = self.choose_random_move(battle)
            elif len(options) == 1:
                source, idx = "only_option", 0
                order = self.create_order(options[0])
            else:
                source, idx = "model", await self.batcher.ask(text, len(options))
                order = self.create_order(options[idx])
            self.decision_log.append(dict(
                agent="qwen", turn=battle.turn, source=source, choice_index=idx,
                choice=order.message, options=[order_label(o) for o in options or []], prompt=text,
                active=getattr(battle.active_pokemon, "species", None),
                opponent_active=getattr(battle.opponent_active_pokemon, "species", None)))
            return order

    return ArenaQwenPlayer


def team_record(battle):
    team = []
    for mon in battle.team.values():
        team.append(dict(
            species=mon.species, level=mon.level,
            types=[_name(t) for t in (getattr(mon, "base_types", None) or mon.types) if t],
            tera_type=_name(getattr(mon, "tera_type", None)), item=mon.item, ability=mon.ability,
            moves=list(mon.moves), final_hp_fraction=round(mon.current_hp_fraction, 4),
            fainted=mon.fainted, status=_name(mon.status), terastallized=getattr(mon, "is_terastallized", False)))
    return team


def parse_events(lines):
    """Protocol lines -> structured events plus a per-turn HP/remaining-Pokémon timeline."""
    events, timeline = [], []
    hp = {"p1": {}, "p2": {}}
    fainted = {"p1": set(), "p2": set()}
    turn = 0

    def side_mon(ident):
        side, _, name = ident.partition(": ")
        return side[:2], name

    def hp_value(text):
        value = text.split()[0] if text else ""
        if value == "0" or value.endswith("fnt"):
            return 0.0
        if "/" in value:
            cur, mx = value.split("/")
            try:
                return float(cur) / float(mx)
            except ValueError:
                return None
        return None

    def snapshot(at_turn):
        timeline.append({"turn": at_turn, **{side: dict(
            remaining=6 - len(fainted[side]), fainted=len(fainted[side]),
            seen=len(hp[side]),
            # Unseen Pokémon count as full HP.
            total_hp_fraction=round(sum(hp[side].values()) + (6 - len(hp[side])), 4))
            for side in ("p1", "p2")}})

    for line in lines:
        parts = line.split("|")
        if len(parts) < 2 or not parts[1]:
            continue
        kind, args = parts[1], parts[2:]
        if kind == "turn":
            turn = int(args[0])
            snapshot(turn - 1)
        events.append(dict(turn=turn, type=kind, args=args))
        if kind in ("switch", "drag", "replace") and len(args) >= 3:
            side, mon = side_mon(args[0])
            value = hp_value(args[2])
            if value is not None:
                hp[side][mon] = value
        elif kind in ("-damage", "-heal", "-sethp") and len(args) >= 2:
            side, mon = side_mon(args[0])
            value = hp_value(args[1])
            if value is not None:
                hp[side][mon] = value
        elif kind == "faint" and args:
            side, mon = side_mon(args[0])
            hp[side][mon] = 0.0
            fainted[side].add(mon)
    snapshot(turn)
    return events, timeline


def read_jsonl(path):
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def wilson(wins, n, z=1.96):
    if n == 0:
        return None
    phat = wins / n
    denom = 1 + z * z / n
    centre = (phat + z * z / (2 * n)) / denom
    half = z * math.sqrt(phat * (1 - phat) / n + z * z / (4 * n * n)) / denom
    return [round(centre - half, 4), round(centre + half, 4)]


class Arena:
    def __init__(self, args):
        self.args = args
        self.run_id = secrets.token_hex(2)
        self.out = Path(args.output or ROOT / "arena" / "results" / datetime.now().strftime("%Y%m%d-%H%M%S"))
        self.out.mkdir(parents=True, exist_ok=True)
        self.games_path = self.out / "games.jsonl"
        self.results: list[dict] = []
        self.spent = 0.0
        self.stopped_reason = None
        self.started = time.monotonic()
        self.needed = {agent for pair in args.pairs for agent in pair}
        self.rl_model = self.qwen_batcher = self.api_key = None

    # ---------- loading ----------
    def load(self):
        import random
        import torch

        random.seed(self.args.seed)
        torch.manual_seed(self.args.seed)
        if "rl" in self.needed:
            from rl.src.models.serialization import load_model

            print(f"Loading RL checkpoint {self.args.rl} ...", flush=True)
            self.rl_model = load_model(self.args.rl, self.args.device)
            self.rl_model.requires_grad_(False)
        if "qwen" in self.needed:
            from peft import PeftModel
            from qwen_pokemon.inference import Batcher
            from qwen_pokemon.modeling import load_base

            print(f"Loading Qwen3-0.6B + adapter {self.args.qwen} ...", flush=True)
            model, tok, _ = load_base(self.args.device)
            model = PeftModel.from_pretrained(model, self.args.qwen).eval()
            self.qwen_batcher = Batcher(model, tok, self.args.device)
        if "sol" in self.needed:
            from adapter import Settings

            self.settings = Settings(self.args.max_calls, self.args.reasoning_effort,
                                     self.args.max_output_tokens, self.args.api_timeout, 0,
                                     model=self.args.sol_model)
            self.api_key = os.environ.get("OPENAI_API_KEY")
            if not self.api_key and not self.args.allow_no_key:
                raise SystemExit("OPENAI_API_KEY is not set. Export it first, or pass --allow-no-key to "
                                 "let the API side play the heuristic fallback (labelled in results).")

    # ---------- players ----------
    def make_player(self, agent, name, options, game_dir):
        from poke_env import AccountConfiguration

        account = AccountConfiguration(name, None)
        if agent == "rl":
            return rl_player_class()(self.rl_model, self.args.device, greedy=self.args.rl_greedy,
                                     account_configuration=account, **options), None
        if agent == "qwen":
            return qwen_player_class()(batcher=self.qwen_batcher, account_configuration=account,
                                       **options), None
        from adapter import ModelPlayer, ResponsesAPI

        api = ResponsesAPI(self.api_key, self.settings.timeout) if self.api_key else None
        player = ModelPlayer(api=api, settings=self.settings, output_dir=game_dir,
                             account_configuration=account, **options)
        return player, api

    # ---------- one game ----------
    async def play(self, a, b, index):
        from poke_env import ServerConfiguration

        port = self.args.port
        server = ServerConfiguration(f"ws://127.0.0.1:{port}/showdown/websocket",
                                     f"http://127.0.0.1:{port}/action.php?")
        options = dict(battle_format="gen9randombattle", max_concurrent_battles=1,
                       server_configuration=server, loop=asyncio.get_running_loop(),
                       start_timer_on_battle_start=False, log_level=logging.ERROR,
                       accept_open_team_sheet=False)
        game_id = f"{a}-{b}-{index:03d}"
        game_dir = self.out / "sol" / game_id
        players, apis = {}, []
        error = None
        started = time.monotonic()
        try:
            for agent in (a, b):
                name = f"{LABELS[agent]}{self.run_id}{a[0]}{b[0]}{index:03d}"
                players[agent], api = self.make_player(agent, name, options, game_dir)
                if api:
                    apis.append(api)
            # Alternate which side issues the challenge.
            first, second = (players[a], players[b]) if index % 2 else (players[b], players[a])
            try:
                await asyncio.wait_for(first.battle_against(second, n_battles=1), self.args.battle_timeout)
            except Exception as exc:  # recorded, the series continues
                error = f"{type(exc).__name__}: {exc}"[:300]
            battle = next(iter(players[a].battles.values()), None)
            finished = bool(battle and battle.finished)
            if finished and battle.won:
                winner = a
            elif finished and battle.lost:
                winner = b
            else:
                winner = "tie" if finished else None
            result = dict(game=game_id, pairing=f"{a}-{b}", a=a, b=b, winner=winner,
                          completed=finished, turns=battle.turn if battle else 0,
                          battle_tag=battle.battle_tag if battle else None,
                          seconds=round(time.monotonic() - started, 1), error=error)
            sol = players.get("sol")
            if sol is not None:
                summary = sol.summary()
                result["sol"] = {k: summary[k] for k in ("run_label", "api_calls", "model_decisions",
                                 "fallback_decisions", "fallback_reasons", "estimated_cost_usd",
                                 "cost_complete", "tokens")}
                self.spent += summary["estimated_cost_usd"]
            try:
                self.save_game_record(result, players, battle)
            except Exception as exc:  # never lose the tally because a detail file failed
                result["record_error"] = f"{type(exc).__name__}: {exc}"[:300]
            return result
        finally:
            for player in players.values():
                try:
                    await asyncio.wait_for(player.ps_client.stop_listening(), 3)
                except Exception:
                    pass
            for api in apis:
                await api.close()

    # ---------- full per-game record ----------
    def save_game_record(self, result, players, battle):
        """games/<id>.json: everything about one game; decisions.jsonl: every decision, flat."""
        decisions = []
        sides = {}
        for agent, player in players.items():
            own = next(iter(player.battles.values()), None)
            sides[agent] = dict(username=player.username,
                                side=getattr(own, "player_role", None) if own else None,
                                team=team_record(own) if own else [])
            if agent == "sol":
                for event in read_jsonl(self.out / "sol" / result["game"] / "decisions.jsonl"):
                    decisions.append(dict(agent="sol", **event))
            else:
                decisions.extend(getattr(player, "decision_log", []))
        lines = battle._build_replay_events() if battle else []
        events, timeline = parse_events(lines)
        record = dict(**result, sides=sides, hp_timeline=timeline, decisions=decisions,
                      events=events, protocol=lines)
        games_dir = self.out / "games"
        games_dir.mkdir(exist_ok=True)
        (games_dir / f"{result['game']}.json").write_text(json.dumps(record, indent=1), encoding="utf-8")
        with (self.out / "decisions.jsonl").open("a", encoding="utf-8") as f:
            for d in decisions:
                f.write(json.dumps(dict(game=result["game"], pairing=result["pairing"],
                                        winner=result["winner"], **d)) + "\n")
        if battle and battle.finished:
            replays = self.out / "replays"
            replays.mkdir(exist_ok=True)
            battle.save_replay(replays / f"{result['game']}.html")

    # ---------- bookkeeping ----------
    def record(self, result):
        self.results.append(result)
        with self.games_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(result) + "\n")
        self.write_summary("running")
        a, b = result["a"], result["b"]
        tally = self.tally(f"{a}-{b}")
        outcome = (f"{LABELS[result['winner']]} wins" if result["winner"] in LABELS
                   else "tie" if result["winner"] == "tie" else f"not completed ({result['error']})")
        cost = f" | Sol ${result['sol']['estimated_cost_usd']:.3f}" if "sol" in result else ""
        print(f"[{result['game']}] {outcome} in {result['turns']} turns{cost} | "
              f"{LABELS[a]} {tally['wins'][a]}-{tally['wins'][b]} {LABELS[b]} | API spend ${self.spent:.2f}",
              flush=True)

    def tally(self, pairing):
        games = [r for r in self.results if r["pairing"] == pairing]
        a, b = pairing.split("-")
        done = [r for r in games if r["completed"]]
        wins = {a: sum(r["winner"] == a for r in done), b: sum(r["winner"] == b for r in done)}
        ties = sum(r["winner"] == "tie" for r in done)
        out = dict(pairing=f"{LABELS[a]} vs {LABELS[b]}", played=len(games), completed=len(done),
                   wins=wins, ties=ties, incomplete=len(games) - len(done),
                   win_rate={a: round(wins[a] / len(done), 4) if done else None,
                             b: round(wins[b] / len(done), 4) if done else None},
                   win_rate_95ci={a: wilson(wins[a], len(done)), b: wilson(wins[b], len(done))},
                   avg_turns=round(sum(r["turns"] for r in done) / len(done), 1) if done else None)
        sol_games = [r["sol"] for r in games if "sol" in r]
        if sol_games:
            out["sol"] = dict(cost_usd=round(sum(s["estimated_cost_usd"] for s in sol_games), 4),
                              api_calls=sum(s["api_calls"] for s in sol_games),
                              model_decisions=sum(s["model_decisions"] for s in sol_games),
                              fallback_decisions=sum(s["fallback_decisions"] for s in sol_games),
                              cost_complete=all(s["cost_complete"] for s in sol_games))
        return out

    def write_summary(self, status):
        summary = dict(status=status, stopped_reason=self.stopped_reason,
                       created_utc=datetime.now(timezone.utc).isoformat(),
                       seconds=round(time.monotonic() - self.started, 1),
                       format="gen9randombattle", games_per_pairing=self.args.games,
                       agents=dict(rl=dict(checkpoint=self.args.rl, greedy=self.args.rl_greedy),
                                   qwen=dict(adapter=self.args.qwen),
                                   sol=dict(model=self.args.sol_model, api_key_present=bool(self.api_key),
                                            settings=asdict(self.settings) if hasattr(self, "settings") else None)),
                       estimated_api_spend_usd=round(self.spent, 4),
                       pairings=[self.tally(f"{a}-{b}") for a, b in self.args.pairs])
        tmp = self.out / "summary.json.tmp"
        tmp.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        tmp.replace(self.out / "summary.json")
        return summary

    # ---------- series ----------
    async def series(self, a, b):
        sem = asyncio.Semaphore(self.args.concurrency)
        uses_api = "sol" in (a, b) and self.api_key

        async def one(index):
            async with sem:
                if self.stopped_reason:
                    return
                if uses_api and self.spent >= self.args.max_cost:
                    self.stopped_reason = f"API spend reached --max-cost ${self.args.max_cost:.2f}"
                    print(f"Stopping new games: {self.stopped_reason}", flush=True)
                    return
                result = await self.play(a, b, index)
                self.record(result)
                # Stop instead of silently playing the heuristic once the API stops answering
                # (e.g. HTTP 429 credit_balance_exhausted, or a revoked key).
                reasons = result.get("sol", {}).get("fallback_reasons", {})
                api_errors = sum(n for r, n in reasons.items() if r.startswith("http_"))
                if uses_api and not self.stopped_reason and api_errors >= self.args.max_api_errors:
                    self.stopped_reason = (f"{result['game']}: {api_errors} API errors {reasons} "
                                           "(out of credit or rate limited?)")
                    print(f"Stopping new games: {self.stopped_reason}", flush=True)

        print(f"\n=== {LABELS[a]} vs {LABELS[b]}: {self.args.games} games, "
              f"{self.args.concurrency} at a time ===", flush=True)
        await asyncio.gather(*(one(i) for i in range(1, self.args.games + 1)))

    async def run(self):
        for a, b in self.args.pairs:
            await self.series(a, b)
        summary = self.write_summary("stopped" if self.stopped_reason else "complete")
        print("\n=== Results ===")
        for t in summary["pairings"]:
            a, b = list(t["wins"])
            line = (f"{t['pairing']}: {t['wins'][a]}-{t['wins'][b]}"
                    + (f" ({t['ties']} ties)" if t["ties"] else "")
                    + f" over {t['completed']} completed games")
            if t["incomplete"]:
                line += f", {t['incomplete']} incomplete"
            if "sol" in t:
                line += f" | Sol cost ${t['sol']['cost_usd']:.2f}, {t['sol']['fallback_decisions']} fallback moves"
            print(line)
        print(f"Saved to {self.out}")


def load_dotenv(path=ROOT / ".env"):
    """Read KEY=VALUE lines from the repo-root .env. Variables already set in the shell win."""
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.removeprefix("export ").partition("=")
        key, value = key.strip(), value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "'\"":
            value = value[1:-1]
        if key and value:
            os.environ.setdefault(key, value)


def main(argv=None):
    load_dotenv()
    args = parse_args(argv)
    logging.basicConfig(level=logging.ERROR, format="%(levelname)s %(message)s")
    from runtime import close_unused_loop

    close_unused_loop()
    try:  # Answer Showdown "[Invalid choice]" with /choose default instead of stalling a game.
        from rl.src.env.patches import patch_invalid_choice

        patch_invalid_choice()
    except Exception:
        pass
    arena = Arena(args)
    arena.load()
    try:
        asyncio.run(arena.run())
    except KeyboardInterrupt:
        arena.stopped_reason = "interrupted"
        arena.write_summary("stopped")
        print(f"\nInterrupted. Partial results saved to {arena.out}")


if __name__ == "__main__":
    main()
