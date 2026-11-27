import unittest
from types import SimpleNamespace as Obj

from qwen_pokemon.prompts import describe, order_index


def mon(name, types):
    return Obj(species=name, types=types, current_hp_fraction=0.5, status=None,
               boosts={}, base_stats={"atk": 90, "spa": 50, "def": 80, "spd": 105, "spe": 96},
               fainted=False, damage_multiplier=lambda move: 2.0)


class PromptTests(unittest.TestCase):
    def test_move_before_switch_and_legal_numbering(self):
        ghost = Obj(name="GHOST")
        normal = Obj(name="NORMAL")
        physical = Obj(name="PHYSICAL")
        move = Obj(category=physical, type=ghost, base_power=40, accuracy=1.0,
                   id="shadowclaw", boosts=None)
        me = mon("mimikyu", [ghost])
        opp = mon("greedent", [normal])
        sub = mon("alcremie", [normal])
        battle = Obj(active_pokemon=me, opponent_active_pokemon=opp, available_moves=[move],
                     available_switches=[sub], team={"a": me, "b": sub},
                     opponent_team={"a": opp}, side_conditions=[],
                     opponent_side_conditions=[], turn=13)
        text, options = describe(battle)
        self.assertEqual(options, [move, sub])
        self.assertIn("Pokémon battle (gen9randombattle), turn 13.", text)
        self.assertIn("1. Use shadowclaw", text)
        self.assertIn("2. Switch to alcremie", text)
        self.assertEqual(order_index(Obj(order=sub), options), 1)
        self.assertIsNone(order_index(Obj(order=Obj()), options))

    def test_empty_battle_options(self):
        battle = Obj(active_pokemon=None, opponent_active_pokemon=None, available_moves=[],
                     available_switches=[], team={}, opponent_team={}, side_conditions=[],
                     opponent_side_conditions=[], turn=0)
        text, options = describe(battle)
        self.assertEqual(options, [])
        self.assertIn("Reply with the number", text)


if __name__ == "__main__":
    unittest.main()
