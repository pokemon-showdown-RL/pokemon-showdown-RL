"""Run local battles with configurable concurrency. Heuristic mode is free."""

import argparse
import asyncio
from dataclasses import asdict
from datetime import datetime, timezone
from importlib.metadata import version
import json
import logging
import os
from pathlib import Path
import socket

from poke_env import AccountConfiguration, ServerConfiguration
from poke_env.player import SimpleHeuristicsPlayer

from adapter import MODEL, MODELS, REASONING_EFFORTS, ModelPlayer, ResponsesAPI, Settings
from runtime import close_unused_loop


def readable_log(lines):
    readable = []
    for line in lines:
        parts = line.split("|")
        if len(parts) < 3:
            continue
        kind, fields = parts[1], parts[2:]
        if kind == "turn":
            readable.append(f"\nTurn {fields[0]}")
        elif kind == "move" and len(fields) >= 3:
            readable.append(f"{fields[0]} used {fields[1]} on {fields[2]}.")
        elif kind in {"switch", "drag"} and len(fields) >= 3:
            readable.append(f"{fields[0]} entered ({fields[1]}); HP {fields[2]}.")
        elif kind in {"-damage", "-heal"} and len(fields) >= 2:
            readable.append(f"{fields[0]} HP -> {fields[1]}.")
        elif kind == "faint":
            readable.append(f"{fields[0]} fainted.")
        elif kind == "win":
            readable.append(f"\nWinner: {fields[0]}")
        elif kind.startswith("-") or kind in {"cant", "tie"}:
            readable.append(f"{kind.lstrip('-')}: {'; '.join(fields)}")
    return "\n".join(readable) + "\n"


def save_result(player, opponent_name, battle, output, extra=None, *, quiet=False):
    result = dict(created_utc=datetime.now(timezone.utc).isoformat(),
                  format="gen9randombattle", player=player.username, opponent=opponent_name,
                  completed=bool(battle and battle.finished),
                  battle_tag=battle.battle_tag if battle else None,
                  turns=battle.turn if battle else 0,
                  outcome=("win" if battle.won else "loss" if battle.lost else "draw")
                  if battle and battle.finished else "unfinished",
                  versions={p: version(p) for p in ["poke-env", "httpx", "numpy"]})
    if isinstance(player, ModelPlayer):
        result.update(player.summary(), settings=asdict(player.settings))
    else:
        result.update(run_label="heuristic vs heuristic", model=None, api_calls=0,
                      model_decisions=0, fallback_decisions=0,
                      tokens=dict(input_tokens=0, cached_input_tokens=0, cache_write_tokens=0,
                                  output_tokens=0, reasoning_tokens=0), estimated_cost_usd=0)
    result.update(extra or {})
    if battle:
        # Requests and opponent pending orders are never included in this log.
        lines = battle._build_replay_events()
        if battle.finished:
            battle.save_replay(output / "replay.html")
        (output / "battle.log").write_text("\n".join(lines) + "\n")
        (output / "battle.txt").write_text(readable_log(lines))
    (output / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    if not quiet:
        print(json.dumps(result, indent=2), flush=True)
    return result


async def run_battle(args):
    settings = Settings(args.max_calls, args.reasoning_effort, args.max_output_tokens,
                        args.api_timeout, args.retries, model=getattr(args, "model", MODEL))
    api = None
    players = []
    server = ServerConfiguration(f"ws://127.0.0.1:{args.port}/showdown/websocket",
                                 f"http://127.0.0.1:{args.port}/action.php?")
    options = dict(battle_format="gen9randombattle", max_concurrent_battles=1,
                   server_configuration=server, loop=asyncio.get_running_loop(),
                   start_timer_on_battle_start=False, log_level=logging.WARNING,
                   accept_open_team_sheet=False)
    suffix = datetime.now().strftime("%H%M%S%f")
    error = None
    try:
        if args.mode != "heuristic":
            key = os.environ.get("OPENAI_API_KEY")
            if key and args.max_calls:
                api = ResponsesAPI(key, settings.timeout)
            if not key:
                logging.warning("OPENAI_API_KEY absent: this battle uses heuristic fallback only.")
            player_name = MODELS[settings.model]["label"] + suffix
            player = ModelPlayer(api=api, settings=settings, output_dir=args.output,
                                 account_configuration=AccountConfiguration(player_name, None), **options)
        else:
            player = SimpleHeuristicsPlayer(
                account_configuration=AccountConfiguration(f"HeurA{suffix}", None), **options)
        players.append(player)
        opponent = SimpleHeuristicsPlayer(
            account_configuration=AccountConfiguration(f"HeurB{suffix}", None), **options)
        players.append(opponent)
        try:
            await asyncio.wait_for(player.battle_against(opponent, n_battles=1), args.battle_timeout)
        except Exception as exc:
            error = type(exc).__name__
            logging.error("Battle did not complete: %s", error)
        battle = next(iter(player.battles.values()), None)
        result = save_result(player, opponent.username, battle, args.output,
                             dict(transport="localhost WebSocket", error=error,
                                  battle_number=args.battle_number),
                             quiet=args.battles > 1)
        return result
    finally:
        for player in players:
            try:
                await asyncio.wait_for(player.ps_client.stop_listening(), 3)
            except Exception:
                logging.warning("Client cleanup did not finish for %s", player.username)
        if api:
            await api.close()


def save_series_result(output, requested, results, concurrency=1):
    completed = sum(result["completed"] for result in results)
    wins = sum(result["outcome"] == "win" for result in results)
    summary = dict(
        requested=requested,
        model=results[0].get("model"),
        concurrency=concurrency,
        attempted=len(results),
        completed=completed,
        wins=wins,
        losses=sum(result["outcome"] == "loss" for result in results),
        draws=sum(result["outcome"] == "draw" for result in results),
        errors=sum(bool(result.get("error")) or not result["completed"] for result in results),
        win_rate=wins / completed if completed else None,
        api_calls=sum(result["api_calls"] for result in results),
        model_decisions=sum(result["model_decisions"] for result in results),
        fallback_decisions=sum(result["fallback_decisions"] for result in results),
        mixed_battles=sum(result["model_decisions"] > 0 and result["fallback_decisions"] > 0
                          for result in results),
        tokens={key: sum(result["tokens"][key] for result in results)
                for key in results[0]["tokens"]},
        estimated_cost_usd=round(sum(result["estimated_cost_usd"] for result in results), 8),
        cost_complete=all(result.get("cost_complete", True) for result in results),
        calls_without_usage=sum(result.get("calls_without_usage", 0) for result in results),
        battle_results=results,
    )
    # Replace atomically so an interrupted write preserves the previous completed results.
    temporary_path = output / "batch-summary.json.tmp"
    temporary_path.write_text(json.dumps(summary, indent=2) + "\n")
    temporary_path.replace(output / "batch-summary.json")
    return summary


async def run(args):
    concurrency = min(getattr(args, "concurrency", 1), args.battles)
    results = {}
    next_number = 1
    failed = False
    summary = None

    async def worker():
        nonlocal next_number, failed, summary
        while next_number <= args.battles and not failed:
            # Reserving a number and saving results happen without awaits on this loop.
            number = next_number
            next_number += 1
            battle_args = argparse.Namespace(**vars(args))
            battle_args.battle_number = number
            if args.battles > 1:
                battle_args.output = args.output / f"battle-{number:03d}"
                battle_args.output.mkdir(exist_ok=False)
            player_kind = "heuristic" if args.mode == "heuristic" else getattr(args, "model", MODEL)
            print(f"Starting battle {number}/{args.battles} ({player_kind}).", flush=True)
            # Each battle creates fresh players, API counters, and decision logs.
            result = await run_battle(battle_args)
            result["battle_number"] = number
            results[number] = result
            if args.battles > 1:
                ordered_results = [results[index] for index in sorted(results)]
                summary = save_series_result(args.output, args.battles, ordered_results, concurrency)
                print(f"Battle {number}/{args.battles} finished with {result['outcome']} "
                      f"in {result['turns']} turns. Running record "
                      f"{summary['wins']} wins, {summary['losses']} losses, {summary['draws']} draws. "
                      f"Estimated total cost ${summary['estimated_cost_usd']:.6f}.", flush=True)
            if not result["completed"] or result.get("error"):
                failed = True
                print("A battle failed. Active battles will finish and queued battles will stop.", flush=True)

    async with asyncio.TaskGroup() as group:
        for _ in range(concurrency):
            group.create_task(worker())

    if args.battles > 1:
        print(f"Completed {summary['completed']}/{args.battles} battles. "
              f"Record {summary['wins']} wins, {summary['losses']} losses, {summary['draws']} draws. "
              f"Summary saved to {args.output / 'batch-summary.json'}", flush=True)
    return 1 if failed else 0


def main():
    close_unused_loop()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["model", "heuristic", "luna", "astra"], default="model",
                        help="model uses --model. Legacy luna and astra modes also use the selected model")
    parser.add_argument("--model", choices=list(MODELS), default=MODEL,
                        help="OpenAI model for every battle in this run (default gpt-6-luna)")
    parser.add_argument("--battles", type=int, default=1,
                        help="total number of battles (default 1)")
    parser.add_argument("--concurrency", type=int, default=1,
                        help="maximum battles running at once (default 1)")
    parser.add_argument("--max-calls", type=int, default=40,
                        help="maximum API attempts per battle, including retries (default 40)")
    parser.add_argument("--reasoning-effort", choices=REASONING_EFFORTS, default="low")
    parser.add_argument("--max-output-tokens", type=int, default=1024)
    parser.add_argument("--retries", type=int, default=0)
    parser.add_argument("--api-timeout", type=float, default=30)
    parser.add_argument("--battle-timeout", type=float, default=1800)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if (args.battles < 1 or args.concurrency < 1 or args.max_calls < 0
            or args.retries < 0 or args.max_output_tokens < 16
            or args.api_timeout <= 0 or args.battle_timeout <= 0 or not 1 <= args.port <= 65535):
        parser.error("Invalid battle count, limit, timeout, or port")
    try:
        Settings(model=args.model, reasoning_effort=args.reasoning_effort)
    except ValueError as exc:
        parser.error(str(exc))
    args.output = args.output or Path(__file__).parent / "results" / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    args.output.mkdir(parents=True, exist_ok=False)
    logging.basicConfig(level=logging.WARNING, handlers=[logging.StreamHandler(),
                        logging.FileHandler(args.output / "runner.log")])
    # Fail promptly before creating clients if localhost is unavailable.
    try:
        with socket.create_connection(("127.0.0.1", args.port), timeout=3):
            pass
    except OSError as exc:
        failure = dict(completed=False, transport="localhost WebSocket", api_calls=0,
                       outcome="not_started", error=type(exc).__name__, detail=str(exc))
        (args.output / "summary.json").write_text(json.dumps(failure, indent=2) + "\n")
        print("Cannot connect to local Showdown. Start ./start_server.sh; see summary.json.")
        return 1
    return asyncio.run(run(args))


if __name__ == "__main__":
    raise SystemExit(main())
