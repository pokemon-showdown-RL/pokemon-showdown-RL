"""Convert poke-env battle state into numbered choices for Qwen.

The wording and ordering here deliberately match the upstream training data.
Changing the prompt is an experiment, not a cosmetic refactor.
"""
from __future__ import annotations

from .config import BATTLE_FORMAT


def _types(mon) -> str:
    return "/".join(t.name.title() for t in mon.types if t is not None)


def _status(mon) -> str:
    bits = [f"{round(100 * mon.current_hp_fraction)}% HP"]
    if mon.status is not None:
        bits.append(mon.status.name.lower())
    boosts = [f"{k.capitalize()} {v:+d}" for k, v in mon.boosts.items() if v]
    if boosts:
        bits.append(", ".join(boosts))
    return ", ".join(bits)


def _mult(x: float) -> str:
    return f"x{x:g}"


def describe(battle) -> tuple[str, list]:
    """Return (text, options) where options are moves followed by switches."""
    me, opp = battle.active_pokemon, battle.opponent_active_pokemon
    moves = list(battle.available_moves)
    switches = list(battle.available_switches)
    options = moves + switches
    lines = [f"Pokémon battle ({BATTLE_FORMAT}), turn {battle.turn}."]
    if me is not None:
        s = me.base_stats
        lines.append(f"Your active: {me.species} ({_types(me)}), {_status(me)}. "
                     f"Base Atk {s['atk']}, SpA {s['spa']}, Def {s['def']}, SpD {s['spd']}, Spe {s['spe']}.")
    if opp is not None:
        s = opp.base_stats
        lines.append(f"Opponent active: {opp.species} ({_types(opp)}), {_status(opp)}. "
                     f"Base Atk {s['atk']}, SpA {s['spa']}, Def {s['def']}, SpD {s['spd']}, Spe {s['spe']}.")
    mine_left = sum(not m.fainted for m in battle.team.values())
    theirs_left = 6 - sum(m.fainted for m in battle.opponent_team.values())
    lines.append(f"Pokémon left: you {mine_left}, opponent {theirs_left}.")
    if battle.side_conditions:
        lines.append("Your side: " + ", ".join(c.name.lower() for c in battle.side_conditions) + ".")
    if battle.opponent_side_conditions:
        lines.append("Opponent side: " + ", ".join(c.name.lower() for c in battle.opponent_side_conditions) + ".")
    lines.append("Options:")
    for i, move in enumerate(moves, 1):
        if move.category.name == "STATUS":
            desc = f"{move.type.name.title()}, status"
            if move.boosts and move.target == "self":
                desc += ", raises " + ", ".join(f"{k.capitalize()} {v:+d}" for k, v in move.boosts.items())
        else:
            desc = f"{move.type.name.title()}, {move.category.name.lower()}, power {move.base_power}"
            if me is not None and move.type in me.types:
                desc += " (same type)"
            if opp is not None:
                desc += f", {_mult(opp.damage_multiplier(move))} vs {opp.species}"
        acc = move.accuracy
        if acc is not True and acc < 1:
            desc += f", {round(100 * acc)}% accuracy"
        lines.append(f"{i}. Use {move.id}: {desc}.")
    for i, mon in enumerate(switches, len(moves) + 1):
        desc = f"{_types(mon)}, {_status(mon)}"
        if opp is not None:
            hit = max(opp.damage_multiplier(t) for t in mon.types if t is not None)
            taken = max(mon.damage_multiplier(t) for t in opp.types if t is not None)
            desc += f"; its types hit {opp.species} {_mult(hit)}, {opp.species}'s types hit it {_mult(taken)}"
            desc += f"; base Spe {mon.base_stats['spe']}"
        lines.append(f"{i}. Switch to {mon.species}: {desc}.")
    lines.append("Reply with the number of the best option.")
    return "\n".join(lines), options


def order_index(order, options) -> int | None:
    target = getattr(order, "order", None)
    for i, opt in enumerate(options):
        if opt is target:
            return i
    return None
