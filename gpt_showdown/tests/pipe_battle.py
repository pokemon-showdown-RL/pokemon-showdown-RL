"""No-network integration test against the REAL simulator; not a server test.

Run from gpt_showdown: .venv/bin/python tests/pipe_battle.py [--adapter]
"""

import argparse
import asyncio
import inspect
import json
import logging
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from poke_env import AccountConfiguration
from poke_env.battle import Battle
from poke_env.player import SimpleHeuristicsPlayer
from adapter import LunaPlayer, Settings, legal_actions, observation
from run import save_result
from runtime import close_unused_loop


class MockAPI:
    async def create(self, payload):
        actions = json.loads(payload["input"])["legal_actions"]
        # Deterministic choice for exercising the adapter with mocked responses.
        action = max(actions, key=lambda a: a["move"]["power"] + 0.1 * a["terastallize"]
                     if a["kind"] == "move" else -1 + a["hp_percent"] / 1000)
        return {"status": "completed", "output": [{"type": "message", "content": [
            {"type": "output_text", "text": json.dumps({"action_id": action["action_id"]})}]}]}


async def main(args):
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    options = dict(start_listening=False, loop=asyncio.get_running_loop(),
                   battle_format="gen9randombattle", log_level=logging.WARNING)
    p1 = (LunaPlayer(api=MockAPI(), settings=Settings(max_calls=4), output_dir=output,
                      account_configuration=AccountConfiguration("TestA", None), **options)
          if args.adapter else SimpleHeuristicsPlayer(
              account_configuration=AccountConfiguration("TestA", None), **options))
    p2 = SimpleHeuristicsPlayer(account_configuration=AccountConfiguration("TestB", None), **options)
    players = dict(p1=p1, p2=p2)
    battles = {side: Battle(battle_tag="battle-gen9randombattle-pipe", username=p.username,
                           logger=logging.getLogger(side), save_replays=False, gen=9)
               for side, p in players.items()}
    counts = dict(decisions=0, switches=0, forced_switches=0, terastallizations=0)
    with (output / "simulator-stderr.log").open("w") as stderr:
        proc = await asyncio.create_subprocess_exec(
            "node", str(Path(__file__).with_name("simulator.cjs")), str(Path(args.server).resolve()),
            stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=stderr)
        try:
            async with asyncio.timeout(90):
                while not all(b.finished for b in battles.values()):
                    raw = await proc.stdout.readline()
                    if not raw:
                        raise RuntimeError("Simulator closed before the battle finished")
                    packet = json.loads(raw)
                    side = packet["side"]
                    battle, player = battles[side], players[side]
                    for line in packet["data"].splitlines():
                        event = line.split("|")
                        if len(event) < 2:
                            continue
                        kind = event[1]
                        if kind == "request":
                            request = json.loads(event[2])
                            battle.parse_request(request)
                            if battle.wait:
                                continue
                            orders, actions = legal_actions(battle)
                            assert {o.message for o in orders.values()} == {o.message for o in battle.valid_orders}
                            state = observation(battle, actions)
                            assert len(state["own_team"]) == 6
                            assert all("stats" not in p and "max_hp" not in p
                                       for p in state["revealed_opponents"])
                            order = player.choose_move(battle)
                            if inspect.isawaitable(order):
                                order = await order
                            assert order.message in {o.message for o in battle.valid_orders}
                            counts["decisions"] += 1
                            counts["switches"] += "switch" in order.message
                            counts["forced_switches"] += bool(battle.force_switch)
                            counts["terastallizations"] += "terastallize" in order.message
                            command = {"side": side, "choice": order.message.removeprefix("/choose ")}
                            proc.stdin.write((json.dumps(command) + "\n").encode())
                            await proc.stdin.drain()
                        elif kind == "win":
                            battle.won_by(event[2])
                        elif kind == "tie":
                            battle.tied()
                        elif kind == "error":
                            raise RuntimeError(line)
                        elif kind not in player.MESSAGES_TO_IGNORE:
                            battle.parse_message(event)
            extra = dict(transport="Showdown simulator pipes (NOT WebSocket server)",
                         validation_counts_both_players=counts, paid_api_calls=0)
            if args.adapter:
                extra.update(run_label="MOCK API / heuristic integration test",
                             mock_api_calls=p1.calls, mock_decisions=p1.model_decisions,
                             api_calls=0, model_decisions=0, calls_without_usage=0,
                             cost_complete=True)
                log = output / "decisions.jsonl"
                records = [json.loads(line) for line in log.read_text().splitlines()]
                for record in records:
                    if record.get("source") == "model":
                        record["source"] = "mock_api"
                log.write_text("".join(json.dumps(r) + "\n" for r in records))
            save_result(p1, p2.username, battles["p1"], output, extra)
        finally:
            if proc.returncode is None:
                proc.terminate()
            await proc.wait()


if __name__ == "__main__":
    close_unused_loop()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", action="store_true")
    parser.add_argument("--server", default="server")
    parser.add_argument("--output", default="results/pipe-heuristic")
    asyncio.run(main(parser.parse_args()))
