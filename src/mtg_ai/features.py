from __future__ import annotations

from .core import GameState, LegalAction, Permanent, PlayerState
from .policy import DRAW_HINTS, PROTECT_HINTS, RAMP_HINTS, REMOVAL_HINTS


FEATURE_NAMES = [
    "bias",
    "turn_norm",
    "active_life_norm",
    "lowest_opponent_life_norm",
    "opponent_creature_count_norm",
    "available_mana_norm",
    "hand_size_norm",
    "own_creature_count_norm",
    "state_confidence",
    "action_play_land",
    "action_cast_spell",
    "action_attack",
    "action_activate",
    "action_pass",
    "mana_spent_ratio",
    "spell_is_creature",
    "spell_is_removal",
    "spell_is_ramp",
    "spell_is_draw",
    "spell_is_protection",
    "target_low_life_norm",
    "target_board_creatures_norm",
    "target_is_own_permanent",
    "target_is_opponent_permanent",
    "target_permanent_priority_norm",
    "target_is_commander",
    "target_missing_public_card",
]


def feature_vector(state: GameState, action: LegalAction) -> list[float]:
    active = state.active
    target = _find_player(state, action.target_player)
    lowest_opponent_life = min((p.life for p in state.opponents), default=40)
    opponent_creatures = sum(
        1 for p in state.opponents for permanent in p.battlefield if permanent.card.is_creature
    )
    own_creatures = sum(1 for permanent in active.battlefield if permanent.card.is_creature)
    card_text = (action.card.oracle_text if action.card else "").lower()
    target_owner, target_permanent = _find_permanent(state, action.target_player, action.target_card)
    target_is_own = bool(target_owner and target_owner.name == active.name)
    target_is_opponent = bool(target_owner and target_owner.name != active.name)
    target_priority = _permanent_priority(target_owner, target_permanent) if target_owner and target_permanent else 0.0
    target_is_commander = bool(
        target_owner
        and target_owner.commander
        and target_permanent
        and target_owner.commander.name == target_permanent.card.name
    )
    target_missing_public_card = bool(action.target_card and not target_permanent)

    values = {
        "bias": 1.0,
        "turn_norm": _clamp(state.turn / 12),
        "active_life_norm": _clamp(active.life / 40),
        "lowest_opponent_life_norm": _clamp(lowest_opponent_life / 40),
        "opponent_creature_count_norm": _clamp(opponent_creatures / 12),
        "available_mana_norm": _clamp(active.available_mana / 10),
        "hand_size_norm": _clamp(len(active.hand) / 10),
        "own_creature_count_norm": _clamp(own_creatures / 12),
        "state_confidence": _clamp(state.confidence),
        "action_play_land": _flag(action.kind == "play_land"),
        "action_cast_spell": _flag(action.kind == "cast_spell"),
        "action_attack": _flag(action.kind == "attack"),
        "action_activate": _flag(action.kind == "activate"),
        "action_pass": _flag(action.kind == "pass"),
        "mana_spent_ratio": _clamp(action.mana_cost / max(active.available_mana, 1)),
        "spell_is_creature": _flag(bool(action.card and action.card.is_creature)),
        "spell_is_removal": _flag(any(hint in card_text for hint in REMOVAL_HINTS)),
        "spell_is_ramp": _flag(any(hint in card_text for hint in RAMP_HINTS)),
        "spell_is_draw": _flag(any(hint in card_text for hint in DRAW_HINTS)),
        "spell_is_protection": _flag(any(hint in card_text for hint in PROTECT_HINTS)),
        "target_low_life_norm": _clamp((40 - target.life) / 40) if target else 0.0,
        "target_board_creatures_norm": _clamp(_creature_count(target) / 12) if target else 0.0,
        "target_is_own_permanent": _flag(target_is_own),
        "target_is_opponent_permanent": _flag(target_is_opponent),
        "target_permanent_priority_norm": _clamp(target_priority / 20),
        "target_is_commander": _flag(target_is_commander),
        "target_missing_public_card": _flag(target_missing_public_card),
    }
    return [values[name] for name in FEATURE_NAMES]


def features_as_dict(state: GameState, action: LegalAction) -> dict[str, float]:
    return dict(zip(FEATURE_NAMES, feature_vector(state, action), strict=True))


def _flag(value: bool) -> float:
    return 1.0 if value else 0.0


def _clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return min(max(float(value), low), high)


def _find_player(state: GameState, name: str | None) -> PlayerState | None:
    if not name:
        return None
    for player in state.players:
        if player.name == name:
            return player
    return None


def _creature_count(player: PlayerState | None) -> int:
    if not player:
        return 0
    return sum(1 for permanent in player.battlefield if permanent.card.is_creature)


def _find_permanent(
    state: GameState,
    owner_name: str | None,
    card_name: str | None,
) -> tuple[PlayerState | None, Permanent | None]:
    if not card_name:
        return None, None
    players = state.players
    if owner_name:
        players = [player for player in state.players if player.name == owner_name]
    for player in players:
        for permanent in player.battlefield:
            if permanent.card.name == card_name:
                return player, permanent
    return None, None


def _permanent_priority(owner: PlayerState, permanent: Permanent) -> float:
    card = permanent.card
    text = card.oracle_text.lower()
    score = card.mana_value
    if card.is_creature:
        score += (permanent.power or 0) + (permanent.toughness or 0) * 0.5
    if owner.commander and card.name == owner.commander.name:
        score += 8
    for hint in ("create", "draw", "destroy", "exile", "sacrifice", "whenever", "double", "token"):
        if hint in text:
            score += 1.5
    if permanent.tapped:
        score -= 0.5
    return max(score, 0.0)
