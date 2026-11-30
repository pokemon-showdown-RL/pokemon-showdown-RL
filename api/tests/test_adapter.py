import asyncio
import copy
import json
import logging
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import httpx
from poke_env import AccountConfiguration
from poke_env.battle import Battle
from adapter import MODELS, LunaPlayer, ResponsesAPI, Settings, legal_actions, observation, usage_and_cost
from runtime import close_unused_loop

close_unused_loop()


def fixture():
    battle = Battle(battle_tag="battle-gen9randombattle-test", username="TestA",
                    logger=logging.getLogger("test"), save_replays=False, gen=9)
    for line in ["|player|p1|TestA|", "|player|p2|TestB|", "|teamsize|p1|2",
                 "|teamsize|p2|6", "|gen|9", "|tier|[Gen 9] Random Battle",
                 "|switch|p1a: Pikachu|Pikachu, L80, M|200/200",
                 "|switch|p2a: Blastoise|Blastoise, L80, M|100/100", "|turn|1"]:
        battle.parse_message(line.split("|"))
    def mon(species, moves, active):
        return dict(ident=f"p1: {species}", details=f"{species}, L80, M", condition="200/200",
                    active=active, stats=dict(atk=120, def_=100, spa=120, spd=100, spe=120),
                    moves=moves, baseAbility="static" if active else "blaze",
                    ability="static" if active else "blaze", item="lightball" if active else "heavydutyboots",
                    pokeball="pokeball", teraType="Electric" if active else "Fire")
    request = dict(rqid=1, active=[dict(moves=[
        dict(move="Thunderbolt", id="thunderbolt", pp=24, maxpp=24, target="normal", disabled=False),
        dict(move="Volt Switch", id="voltswitch", pp=32, maxpp=32, target="normal", disabled=False),
    ], canTerastallize="Electric")], side=dict(name="TestA", id="p1", pokemon=[
        mon("Pikachu", ["thunderbolt", "voltswitch"], True), mon("Charizard", ["flamethrower"], False)]))
    for p in request["side"]["pokemon"]:
        p["stats"]["def"] = p["stats"].pop("def_")
    battle.parse_request(request)
    return battle, request


def response(action_id="a6", **overrides):
    return dict(status="completed", output=[dict(type="message", content=[
        dict(type="output_text", text=json.dumps({"action_id": action_id}))])],
        usage=dict(input_tokens=1000, input_tokens_details=dict(cached_tokens=200, cache_write_tokens=300),
                   output_tokens=100, output_tokens_details=dict(reasoning_tokens=80)), **overrides)


class ScriptedAPI:
    def __init__(self, *responses):
        self.responses = iter(responses)
        self.payloads = []

    async def create(self, payload):
        self.payloads.append(copy.deepcopy(payload))
        result = next(self.responses)
        if isinstance(result, Exception):
            raise result
        return result


class AdapterTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.battle, self.request = fixture()

    def player(self, api, *, output_dir=None, **settings):
        return LunaPlayer(api=api, output_dir=output_dir or self.tmp.name, settings=Settings(**settings),
                           account_configuration=AccountConfiguration("TestA", None),
                           start_listening=False, loop=asyncio.get_running_loop())

    async def test_rest_schema_and_valid_tera(self):
        seen = []
        def handler(request):
            seen.append(request)
            return httpx.Response(200, json=response("a22"))
        api = ResponsesAPI("unit-test-placeholder", 1, httpx.MockTransport(handler))
        self.addAsyncCleanup(api.close)
        player = self.player(api)
        order = await player.choose_move(self.battle)
        self.assertTrue(order.terastallize)
        payload = json.loads(seen[0].content)
        self.assertEqual(str(seen[0].url), "https://api.openai.com/v1/responses")
        self.assertEqual(payload["model"], "gpt-6-luna")
        self.assertEqual(payload["reasoning"], {"effort": "low"})
        schema = payload["text"]["format"]["schema"]
        self.assertEqual(schema["required"], ["action_id"])
        self.assertFalse(schema["additionalProperties"])
        self.assertEqual(set(schema["properties"]["action_id"]["enum"]), set(legal_actions(self.battle)[0]))
        self.assertEqual(player.model_decisions, 1)
        self.assertEqual(player.summary()["model"], "gpt-6-luna")
        self.assertEqual(player.summary()["model_decisions"], 1)
        self.assertAlmostEqual(player.estimated_cost, .0001395)
        self.assertEqual(player.usage["reasoning_tokens"], 80)

    async def test_switch_force_trap_and_special_move(self):
        orders, _ = legal_actions(self.battle)
        self.assertEqual(orders["a1"].order.species, "charizard")
        self.assertEqual({o.message for o in orders.values()}, {o.message for o in self.battle.valid_orders})
        forced = copy.deepcopy(self.request)
        forced.pop("active")
        forced["forceSwitch"] = [True]
        forced["side"]["pokemon"][0]["condition"] = "0 fnt"
        self.battle.parse_request(forced)
        orders, actions = legal_actions(self.battle)
        self.assertEqual(list(orders), ["a1"])
        self.assertEqual(actions[0]["kind"], "switch")
        order = await self.player(ScriptedAPI(response("a1"))).choose_move(self.battle)
        self.assertIn("switch", order.message)
        battle, request = fixture()
        request["active"][0]["trapped"] = True
        request["active"][0]["moves"] = [dict(move="Struggle", id="struggle", pp=1, maxpp=1,
                                             target="randomNormal", disabled=False)]
        battle.parse_request(request)
        orders, actions = legal_actions(battle)
        self.assertTrue(all(a["kind"] == "move" for a in actions))
        self.assertEqual({o.message for o in orders.values()}, {o.message for o in battle.valid_orders})

    async def test_visible_state_history_and_privacy(self):
        for line in ["|-boost|p1a: Pikachu|spa|1", "|-status|p2a: Blastoise|par",
                     "|-weather|RainDance", "|-fieldstart|move: Electric Terrain",
                     "|-sidestart|p1: TestA|Stealth Rock", "|-sidestart|p2: TestB|Spikes",
                     "|move|p2a: Blastoise|Hydro Pump|p1a: Pikachu"]:
            self.battle.parse_message(line.split("|"))
        self.battle._replay_data.append(["", "request", "SECRET_OTHER_PENDING_MOVE"])
        api = ScriptedAPI(response())
        await self.player(api).choose_move(self.battle)
        state = json.loads(api.payloads[0]["input"])
        opponent = state["revealed_opponents"]
        self.assertEqual(len(opponent), 1)
        self.assertEqual([m["id"] for m in opponent[0]["moves"]], ["hydropump"])
        self.assertIsNone(opponent[0]["ability"])
        self.assertNotIn("tera_type", opponent[0])
        self.assertNotIn("stats", opponent[0])
        self.assertNotIn("max_hp", opponent[0])
        self.assertNotIn("SECRET_OTHER", api.payloads[0]["input"])
        self.assertEqual(state["own_team"][0]["boosts"], {"spa": 1})
        self.assertTrue(state["weather_started_turn"])
        self.assertTrue(state["field_started_turn"])
        self.assertIn("stealth_rock", state["own_side_conditions"])
        self.assertIn("spikes", state["opponent_side_conditions"])

    async def test_bad_responses_fall_back_legally(self):
        incomplete = response()
        incomplete["status"] = "incomplete"
        refusal = response()
        refusal["output"][0]["content"] = [dict(type="refusal", refusal="no")]
        malformed = response()
        malformed["output"][0]["content"][0]["text"] = "not JSON"
        extra = response()
        extra["output"][0]["content"][0]["text"] = '{"action_id":"a6","explanation":"no"}'
        for r in [incomplete, refusal, malformed, extra, response("not-legal"),
                  httpx.ConnectError("test"), TimeoutError(), None]:
            with self.subTest(response_type=type(r).__name__):
                player = self.player(ScriptedAPI(r))
                order = await asyncio.wait_for(player.choose_move(self.battle), .5)
                self.assertIn(order.message, {o.message for o in self.battle.valid_orders})
                self.assertEqual(player.fallback_decisions, 1)
                self.assertEqual(player.model_decisions, 0)

    async def test_timeout_is_bounded(self):
        class SlowAPI:
            async def create(self, _):
                await asyncio.sleep(100)
        player = self.player(SlowAPI(), timeout=.01)
        await asyncio.wait_for(player.choose_move(self.battle), .2)
        self.assertEqual(player.fallback_reasons["api_timeout"], 1)

    async def test_retry_counts_and_limit_finishes_with_fallback(self):
        api = ScriptedAPI(TimeoutError(), response())
        player = self.player(api, max_calls=2, retries=5)
        await player.choose_move(self.battle)
        await player.choose_move(self.battle)
        self.assertEqual(len(api.payloads), 2)
        self.assertEqual(player.calls, 2)
        self.assertEqual(player.model_decisions, 1)
        self.assertEqual(player.fallback_reasons["call_limit"], 1)
        self.assertEqual(player.summary()["run_label"], "mixed Luna/heuristic")
        self.assertFalse(player.summary()["cost_complete"])

    async def test_http_error_and_permanent_circuit_breaker(self):
        seen = []
        def handler(request):
            seen.append(request)
            return httpx.Response(401, json={"error": {"message": "DO_NOT_LOG_THIS_BODY"}})
        api = ResponsesAPI("unit-test-placeholder", 1, httpx.MockTransport(handler))
        self.addAsyncCleanup(api.close)
        player = self.player(api, retries=3)
        await player.choose_move(self.battle)
        await player.choose_move(self.battle)
        self.assertEqual(len(seen), 1)
        self.assertEqual(player.fallback_reasons["http_401"], 2)
        log = (Path(self.tmp.name) / "decisions.jsonl").read_text()
        self.assertNotIn("DO_NOT_LOG_THIS_BODY", log)
        self.assertNotIn("unit-test-placeholder", log)

    async def test_no_key_no_calls(self):
        player = self.player(None)
        await player.choose_move(self.battle)
        self.assertEqual(player.calls, 0)
        self.assertEqual(player.summary()["estimated_cost_usd"], 0)

    async def test_usage_cache_write_and_long_context(self):
        counts, cost, complete = usage_and_cost(response()["usage"])
        self.assertTrue(complete)
        self.assertEqual(counts["cache_write_tokens"], 300)
        self.assertAlmostEqual(cost, .0001395)
        usage = dict(input_tokens=300000, output_tokens=100,
                     input_tokens_details=dict(cached_tokens=100000, cache_write_tokens=100000,
                         cache_write_tokens_details=dict(ttl_30m_tokens=40000, ttl_12h_tokens=60000)))
        _, cost, _ = usage_and_cost(usage)
        self.assertAlmostEqual(cost, .062075)

    async def test_concurrent_models_use_their_own_requests_labels_and_prices(self):
        expected_costs = {
            "gpt-6-luna": 0.0001395,
            "gpt-6.1-terra": 0.001385,
            "gpt-6.1-sol": 0.00277,
            "gpt-6-astra": 0.01395,
        }
        clients = {model: ScriptedAPI(response()) for model in expected_costs}
        players = {
            model: self.player(client, model=model, output_dir=Path(self.tmp.name) / model)
            for model, client in clients.items()
        }
        await asyncio.gather(*(player.choose_move(fixture()[0]) for player in players.values()))
        for model, player in players.items():
            with self.subTest(model=model):
                self.assertEqual(clients[model].payloads[0]["model"], model)
                self.assertEqual(clients[model].payloads[0]["reasoning"], {"effort": "low"})
                summary = player.summary()
                self.assertEqual(summary["model"], model)
                self.assertEqual(summary["run_label"], MODELS[model]["label"])
                self.assertEqual(summary["pricing"]["model"], model)
                self.assertAlmostEqual(summary["estimated_cost_usd"], expected_costs[model])
                records = [json.loads(line) for line in (player.output_dir / "decisions.jsonl").read_text().splitlines()]
                self.assertTrue(all(record["model"] == model for record in records))
                self.assertEqual(records[-1]["source"], "model")
                player.fallback(self.battle, legal_actions(self.battle)[0], "test")
                self.assertEqual(player.summary()["run_label"], f"mixed {MODELS[model]['label']}/heuristic")

    async def test_reasoning_settings_are_validated_for_each_model(self):
        for model in ["gpt-6-luna", "gpt-6.1-terra"]:
            api = ScriptedAPI(response())
            player = self.player(api, model=model, reasoning_effort="none")
            await player.choose_move(self.battle)
            self.assertEqual(api.payloads[0]["reasoning"], {"effort": "none"})
        for model in ["gpt-6.1-sol", "gpt-6-astra"]:
            with self.subTest(model=model), self.assertRaises(ValueError):
                Settings(model=model, reasoning_effort="none")
        with self.assertRaises(ValueError):
            Settings(model="unknown-model")

    async def test_long_context_prices_for_each_model(self):
        usage = dict(input_tokens=300000, output_tokens=100,
                     input_tokens_details=dict(cached_tokens=100000, cache_write_tokens=100000,
                         cache_write_tokens_details=dict(ttl_30m_tokens=40000, ttl_12h_tokens=60000)))
        expected_costs = {"gpt-6-luna": .062075, "gpt-6.1-terra": .61075,
                          "gpt-6.1-sol": 1.2215, "gpt-6-astra": 6.2075}
        for model, expected in expected_costs.items():
            with self.subTest(model=model):
                _, cost, complete = usage_and_cost(usage, model)
                self.assertAlmostEqual(cost, expected)
                self.assertTrue(complete)


if __name__ == "__main__":
    unittest.main()
