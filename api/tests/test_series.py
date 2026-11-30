import argparse
import asyncio
from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, patch

import run
from adapter import ModelPlayer
from test_adapter import ScriptedAPI, fixture, response


def result(completed=True, outcome="win", error=None):
    return dict(completed=completed, outcome=outcome, error=error, turns=1,
                api_calls=1, model_decisions=1, fallback_decisions=0,
                tokens=dict(input_tokens=100, output_tokens=10),
                estimated_cost_usd=0.00002)


class SeriesTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.args = argparse.Namespace(
            battles=2, mode="luna", output=Path(self.directory.name), port=8000,
            max_calls=1, reasoning_effort="low", max_output_tokens=1024,
            api_timeout=1, retries=0, battle_timeout=5,
        )

    async def test_each_battle_gets_fresh_budget_and_separate_results(self):
        self.args.concurrency = 2
        self.args.model = "gpt-6.1-sol"
        players = []
        clients = []

        class OfflineModelPlayer(ModelPlayer):
            def __init__(self, **kwargs):
                super().__init__(start_listening=False, **kwargs)
                self.ps_client.stop_listening = AsyncMock()
                players.append(self)

            async def battle_against(self, opponent, n_battles):
                assert n_battles == 1
                battle, _ = fixture()
                battle._player_username = self.username
                battle._opponent_username = opponent.username
                self.battles[battle.battle_tag] = battle
                await asyncio.sleep(0)
                await self.choose_move(battle)
                await self.choose_move(battle)
                battle.won_by(self.username)

        def api_factory(*_):
            client = ScriptedAPI(response())
            client.close = AsyncMock()
            clients.append(client)
            return client

        def opponent_factory(**kwargs):
            return SimpleNamespace(
                username=kwargs["account_configuration"].username,
                ps_client=SimpleNamespace(stop_listening=AsyncMock()),
            )

        with patch.dict("os.environ", {"OPENAI_API_KEY": "unit-test-placeholder"}), \
             patch.object(run, "ModelPlayer", OfflineModelPlayer), \
             patch.object(run, "ResponsesAPI", side_effect=api_factory), \
             patch.object(run, "SimpleHeuristicsPlayer", side_effect=opponent_factory):
            self.assertEqual(await run.run(self.args), 0)

        self.assertEqual(len(players), 2)
        self.assertEqual([player.calls for player in players], [1, 1])
        self.assertEqual([player.model_decisions for player in players], [1, 1])
        self.assertEqual([player.fallback_decisions for player in players], [1, 1])
        self.assertEqual([player.settings.model for player in players], ["gpt-6.1-sol"] * 2)
        self.assertTrue(all(player.username.startswith("Sol") for player in players))
        for player in players:
            player.ps_client.stop_listening.assert_awaited_once()
        for client in clients:
            client.close.assert_awaited_once()
            self.assertEqual(client.payloads[0]["model"], "gpt-6.1-sol")
        for number in [1, 2]:
            folder = self.args.output / f"battle-{number:03d}"
            saved = json.loads((folder / "summary.json").read_text())
            self.assertEqual(saved["api_calls"], 1)
            self.assertEqual(saved["run_label"], "mixed Sol/heuristic")
            self.assertEqual(saved["model"], "gpt-6.1-sol")
            self.assertTrue((folder / "replay.html").exists())
            records = [json.loads(line) for line in (folder / "decisions.jsonl").read_text().splitlines()]
            self.assertEqual(sum(record["kind"] == "decision" for record in records), 2)
        summary = json.loads((self.args.output / "batch-summary.json").read_text())
        self.assertEqual(summary["completed"], 2)
        self.assertEqual(summary["model"], "gpt-6.1-sol")
        self.assertEqual(summary["concurrency"], 2)
        self.assertEqual(summary["wins"], 2)
        self.assertEqual(summary["api_calls"], 2)
        self.assertEqual(summary["mixed_battles"], 2)
        self.assertEqual(summary["tokens"]["input_tokens"], 2000)
        self.assertAlmostEqual(summary["estimated_cost_usd"], 0.00554)

    async def test_failed_battle_stops_and_preserves_completed_results(self):
        self.args.battles = 3
        failure = result(completed=False, outcome="unfinished", error="TimeoutError")
        with patch.object(run, "run_battle", new_callable=AsyncMock,
                          side_effect=[result(), failure]) as battle_runner:
            self.assertEqual(await run.run(self.args), 1)
        self.assertEqual(battle_runner.await_count, 2)
        summary = json.loads((self.args.output / "batch-summary.json").read_text())
        self.assertEqual(summary["requested"], 3)
        self.assertEqual(summary["attempted"], 2)
        self.assertEqual(summary["completed"], 1)
        self.assertEqual(summary["errors"], 1)
        self.assertEqual(summary["api_calls"], 2)
        self.assertEqual(len(summary["battle_results"]), 2)
        self.assertFalse((self.args.output / "battle-003").exists())

    async def test_single_battle_preserves_original_output_directory(self):
        self.args.battles = 1
        with patch.object(run, "run_battle", new_callable=AsyncMock,
                          return_value=result()) as battle_runner:
            self.assertEqual(await run.run(self.args), 0)
        self.assertEqual(battle_runner.await_args.args[0].output, self.args.output)
        self.assertFalse((self.args.output / "batch-summary.json").exists())

    async def test_concurrency_limit_and_out_of_order_completion(self):
        self.args.battles = 5
        self.args.concurrency = 2
        active = 0
        peak = 0
        finished = []

        async def battle_runner(args):
            nonlocal active, peak
            active += 1
            peak = max(peak, active)
            try:
                await asyncio.sleep(.05 if args.battle_number == 1 else .001)
                finished.append(args.battle_number)
                return result()
            finally:
                active -= 1

        with patch.object(run, "run_battle", side_effect=battle_runner):
            self.assertEqual(await run.run(self.args), 0)
        self.assertEqual(peak, 2)
        self.assertEqual(active, 0)
        self.assertEqual(finished[-1], 1)
        summary = json.loads((self.args.output / "batch-summary.json").read_text())
        self.assertEqual(summary["completed"], 5)
        self.assertEqual([r["battle_number"] for r in summary["battle_results"]], [1, 2, 3, 4, 5])
        self.assertEqual(summary["api_calls"], 5)

    async def test_failure_allows_active_battle_to_finish_and_stops_queue(self):
        self.args.battles = 5
        self.args.concurrency = 2
        started = []

        async def battle_runner(args):
            started.append(args.battle_number)
            if args.battle_number == 1:
                await asyncio.sleep(.001)
                return result(completed=False, outcome="unfinished", error="TimeoutError")
            await asyncio.sleep(.03)
            return result()

        with patch.object(run, "run_battle", side_effect=battle_runner):
            self.assertEqual(await run.run(self.args), 1)
        self.assertEqual(started, [1, 2])
        summary = json.loads((self.args.output / "batch-summary.json").read_text())
        self.assertEqual(summary["completed"], 1)
        self.assertEqual(summary["attempted"], 2)
        self.assertEqual(summary["errors"], 1)
        self.assertFalse((self.args.output / "battle-003").exists())


class ModelCliTests(unittest.TestCase):
    def test_model_selection_reaches_runner_and_defaults_to_luna(self):
        selections = [([], "gpt-6-luna"),
                      (["--model", "gpt-6.1-sol"], "gpt-6.1-sol"),
                      (["--model", "gpt-6.1-terra"], "gpt-6.1-terra"),
                      (["--model", "gpt-6-astra"], "gpt-6-astra"),
                      (["--mode", "astra"], "gpt-6-luna")]
        for flags, model in selections:
            with self.subTest(flags=flags), tempfile.TemporaryDirectory() as directory:
                arguments = ["run.py", *flags, "--battles", "20", "--concurrency", "4",
                             "--output", str(Path(directory) / "run")]
                with patch("sys.argv", arguments), patch.object(run, "close_unused_loop"), \
                     patch.object(run.logging, "basicConfig"), patch.object(run.logging, "FileHandler"), \
                     patch.object(run.socket, "create_connection"), \
                     patch.object(run, "run", new_callable=AsyncMock, return_value=0) as runner:
                    self.assertEqual(run.main(), 0)
                settings = runner.await_args.args[0]
                self.assertEqual(settings.model, model)
                self.assertEqual(settings.battles, 20)
                self.assertEqual(settings.concurrency, 4)
                self.assertEqual(settings.reasoning_effort, "low")

    def test_invalid_model_settings_fail_before_network_or_output_creation(self):
        selections = [["--model", "unknown-model"],
                      ["--model", "gpt-6-astra", "--reasoning-effort", "none"],
                      ["--model", "gpt-6.1-sol", "--reasoning-effort", "none"]]
        for flags in selections:
            with self.subTest(flags=flags), tempfile.TemporaryDirectory() as directory:
                output = Path(directory) / "run"
                with patch("sys.argv", ["run.py", *flags, "--output", str(output)]), \
                     patch.object(run, "close_unused_loop"), \
                     patch.object(run.socket, "create_connection") as connect, \
                     redirect_stderr(io.StringIO()), redirect_stdout(io.StringIO()):
                    with self.assertRaises(SystemExit) as stopped:
                        run.main()
                self.assertEqual(stopped.exception.code, 2)
                connect.assert_not_called()
                self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
