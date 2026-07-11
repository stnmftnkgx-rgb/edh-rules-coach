from __future__ import annotations

from typing import Protocol

from .core import CardRef, GameState, LegalAction, Permanent, PlayerState


class RulesEngine(Protocol):
    """Produces legal actions. Replace this with a deeper Forge/XMage bridge."""

    def legal_actions(self, state: GameState) -> list[LegalAction]:
        ...


class ManualRulesEngine:
    """Conservative fallback before a full MTG rules engine is exposed.

    If the state file already provides ``legal_actions``, those are trusted by
    default. When no legal actions are present, this produces useful candidates
    from public board state: land drops, affordable spells, obvious targets,
    attacks, and simple tap abilities. It is intentionally marked as a fallback
    and should not be mistaken for full Magic rules enforcement.
    """

    def __init__(self, trust_provided_actions: bool = True) -> None:
        self.trust_provided_actions = trust_provided_actions

    def legal_actions(self, state: GameState) -> list[LegalAction]:
        if self.trust_provided_actions and state.legal_actions:
            return state.legal_actions

        active = state.active
        actions: list[LegalAction] = []

        actions.extend(_land_actions(state, active))
        actions.extend(_commander_actions(state, active))
        actions.extend(_spell_actions(state, active))
        actions.extend(_attack_actions(state, active))
        actions.extend(_activation_actions(state, active))
        actions.append(
            LegalAction(
                kind="pass",
                text="Pass the turn",
                metadata={"source": "manual_fallback"},
            )
        )
        return _dedupe_actions(actions)


def card_from_name(name: str, mana_value: float = 0, types: list[str] | None = None) -> CardRef:
    return CardRef(name=name, mana_value=mana_value, types=types or [])


def _land_actions(state: GameState, active: PlayerState) -> list[LegalAction]:
    if state.visible_stack or not _is_main_phase(state) or active.lands_played_this_turn >= _land_drop_limit(active):
        return []
    return [
        LegalAction(
            kind="play_land",
            text=f"Play {card.name}",
            card=card,
            mana_cost=0,
            metadata={"source": "manual_fallback", "timing": "main_phase"},
        )
        for card in active.hand
        if card.is_land
    ]


def _commander_actions(state: GameState, active: PlayerState) -> list[LegalAction]:
    commander = active.commander
    if not commander or not _is_main_phase(state) or state.visible_stack:
        return []
    if _commander_is_visible_outside_command_zone(active):
        return []

    commander_tax = 2 * max(active.commander_casts, 0)
    total_cost = commander.mana_value + commander_tax
    if total_cost > active.available_mana:
        return []

    return [
        LegalAction(
            kind="cast_spell",
            text=f"Cast {commander.name} from command zone",
            card=commander,
            mana_cost=total_cost,
            metadata={
                "source": "manual_fallback",
                "zone": "command_zone",
                "commander_tax": commander_tax,
                "commander_casts": active.commander_casts,
            },
        )
    ]


def _spell_actions(state: GameState, active: PlayerState) -> list[LegalAction]:
    actions: list[LegalAction] = []
    for card in active.hand:
        if card.is_land or card.mana_value > active.available_mana:
            continue
        if not _can_cast_now(state, card):
            continue

        targets = _spell_targets(state, card)
        if targets:
            for target_player, target_card in targets:
                label = target_card or target_player
                actions.append(
                    LegalAction(
                        kind="cast_spell",
                        text=f"Cast {card.name} targeting {label}",
                        card=card,
                        target_player=target_player,
                        target_card=target_card,
                        mana_cost=card.mana_value,
                        metadata={"source": "manual_fallback", "targeting": "inferred"},
                    )
                )
        elif _requires_target(card):
            continue
        else:
            actions.append(
                LegalAction(
                    kind="cast_spell",
                    text=f"Cast {card.name}",
                    card=card,
                    mana_cost=card.mana_value,
                    metadata={"source": "manual_fallback"},
                )
            )
    return actions


def _attack_actions(state: GameState, active: PlayerState) -> list[LegalAction]:
    if not _is_attack_phase(state):
        return []
    attackers = [
        permanent
        for permanent in active.battlefield
        if _can_attack(permanent, active)
    ]
    if not attackers:
        return []

    attacker_names = [permanent.card.name for permanent in attackers[:6]]
    grouped_names = ", ".join(attacker_names)
    opponents = sorted(state.opponents, key=lambda player: _player_threat_score(player), reverse=True)
    actions = []
    for opponent in opponents:
        actions.append(
            LegalAction(
                kind="attack",
                text=f"Attack {opponent.name} with {grouped_names}",
                target_player=opponent.name,
                metadata={
                    "source": "manual_fallback",
                    "attackers": attacker_names,
                    "target_threat_score": round(_player_threat_score(opponent), 3),
                },
            )
        )
    return actions


def _activation_actions(state: GameState, active: PlayerState) -> list[LegalAction]:
    actions: list[LegalAction] = []
    for permanent in active.battlefield:
        if permanent.tapped or not _has_tap_ability(permanent.card):
            continue
        if _has_summoning_sickness_for_tap_or_attack(permanent):
            continue
        if _activation_requires_sorcery_timing(permanent.card) and not _can_use_sorcery_timing(state):
            continue
        text = permanent.card.oracle_text.lower()
        if "add " in text or "add {" in text:
            actions.append(
                LegalAction(
                    kind="activate",
                    text=f"Activate {permanent.card.name} for mana",
                    card=permanent.card,
                    metadata={"source": "manual_fallback", "ability": "mana"},
                )
            )
            continue

        targets = _ability_targets(state, permanent.card)
        if targets:
            for target_player, target_card in targets:
                label = target_card or target_player
                actions.append(
                    LegalAction(
                        kind="activate",
                        text=f"Activate {permanent.card.name} targeting {label}",
                        card=permanent.card,
                        target_player=target_player,
                        target_card=target_card,
                        metadata={"source": "manual_fallback", "targeting": "inferred"},
                    )
                )
        else:
            if _requires_target(permanent.card):
                continue
            actions.append(
                LegalAction(
                    kind="activate",
                    text=f"Activate {permanent.card.name}",
                    card=permanent.card,
                    metadata={"source": "manual_fallback"},
                )
            )
    return actions


def _spell_targets(state: GameState, card: CardRef) -> list[tuple[str | None, str | None]]:
    text = card.oracle_text.lower()
    if "counter target" in text or "target spell" in text:
        return [
            (None, stack_card.name)
            for stack_card in state.visible_stack[:4]
            if not _spell_cannot_be_countered(stack_card)
        ]
    if not _requires_target(card):
        return []

    targets: list[tuple[str | None, str | None]] = []
    if "you control" in text:
        targets.extend(_own_targets(state, card, text))
    else:
        targets.extend(_opponent_permanent_targets(state, card, text))
        if _mentions_player_target(text):
            targets.extend((player.name, None) for player in _sorted_opponents(state))
    return _dedupe_targets(targets)


def _spell_cannot_be_countered(card: CardRef) -> bool:
    text = card.oracle_text.lower()
    return "can't be countered" in text or "cannot be countered" in text


def _ability_targets(state: GameState, card: CardRef) -> list[tuple[str | None, str | None]]:
    text = card.oracle_text.lower()
    if not _requires_target(card):
        return []
    targets: list[tuple[str | None, str | None]] = []
    if "you control" in text:
        targets.extend(_own_targets(state, card, text))
    else:
        targets.extend(_opponent_permanent_targets(state, card, text))
        if _mentions_player_target(text):
            targets.extend((player.name, None) for player in _sorted_opponents(state))
    return _dedupe_targets(targets)


def _opponent_permanent_targets(
    state: GameState,
    source_card: CardRef,
    target_text: str,
    max_targets: int = 5,
) -> list[tuple[str | None, str | None]]:
    candidates: list[tuple[float, PlayerState, Permanent]] = []
    for player in state.opponents:
        for permanent in player.battlefield:
            if not _targetable_by_active_player(permanent, source_card, target_is_own=False):
                continue
            if not _permanent_matches_target_text(permanent, target_text):
                continue
            candidates.append((_permanent_threat_score(player, permanent), player, permanent))

    candidates.sort(key=lambda item: item[0], reverse=True)
    return [(player.name, permanent.card.name) for _, player, permanent in candidates[:max_targets]]


def _own_targets(
    state: GameState,
    source_card: CardRef,
    target_text: str,
    max_targets: int = 5,
) -> list[tuple[str | None, str | None]]:
    active = state.active
    targets = [
        permanent
        for permanent in active.battlefield
        if permanent.card.name != source_card.name
        and _targetable_by_active_player(permanent, source_card, target_is_own=True)
        and _permanent_matches_target_text(permanent, target_text, allow_generic_you_control=True)
    ]
    targets.sort(key=lambda permanent: _permanent_threat_score(active, permanent), reverse=True)
    return [(active.name, permanent.card.name) for permanent in targets[:max_targets]]


def _targetable_by_active_player(permanent: Permanent, source_card: CardRef, target_is_own: bool) -> bool:
    card = permanent.card
    if _has_static_keyword(card, "shroud") or _has_self_cannot_be_targeted_by_anyone(card):
        return False
    if _has_protection_from_source(card, source_card):
        return False
    if not target_is_own and (
        _has_static_keyword(card, "hexproof") or _has_self_cannot_be_targeted_by_opponents(card)
    ):
        return False
    return True


def _has_static_keyword(card: CardRef, keyword: str) -> bool:
    card_name = card.name.lower()
    for raw_line in card.oracle_text.lower().splitlines():
        line = raw_line.strip()
        if keyword not in line:
            continue
        if f"gain {keyword}" in line or f"gains {keyword}" in line:
            continue
        if f"have {keyword}" in line or f"equipped creature has {keyword}" in line:
            continue
        if line.startswith(keyword) or f", {keyword}" in line or f"{keyword}," in line:
            return True
        if (line.startswith("this ") or line.startswith(card_name)) and f"has {keyword}" in line:
            return True
    return False


def _has_self_cannot_be_targeted_by_anyone(card: CardRef) -> bool:
    return _has_self_cannot_be_targeted(card, require_opponents_clause=False)


def _has_self_cannot_be_targeted_by_opponents(card: CardRef) -> bool:
    return _has_self_cannot_be_targeted(card, require_opponents_clause=True)


def _has_self_cannot_be_targeted(card: CardRef, require_opponents_clause: bool) -> bool:
    card_name = card.name.lower()
    for raw_line in card.oracle_text.lower().splitlines():
        line = raw_line.strip()
        if "can't be the target" not in line and "cannot be the target" not in line:
            continue
        if not (line.startswith("this ") or line.startswith(card_name)):
            continue
        has_opponents_clause = "opponents control" in line
        if require_opponents_clause:
            return has_opponents_clause
        if not has_opponents_clause:
            return True
    return False


def _has_protection_from_source(card: CardRef, source_card: CardRef) -> bool:
    source_colors = _source_color_words(source_card)
    source_types = {type_name.lower() for type_name in source_card.types}
    for protection_text in _self_protection_texts(card):
        if _protection_text_matches_source(protection_text, source_colors, source_types):
            return True
    return False


def _self_protection_texts(card: CardRef) -> list[str]:
    card_name = card.name.lower()
    protection_texts: list[str] = []
    for raw_line in card.oracle_text.lower().splitlines():
        line = raw_line.strip()
        marker = "protection from"
        if marker not in line:
            continue
        if "gain protection from" in line or "gains protection from" in line:
            continue
        if "have protection from" in line:
            continue
        if line.startswith(marker):
            protection_texts.append(line.split(marker, 1)[1])
            continue
        if (line.startswith("this ") or line.startswith(card_name)) and "has protection from" in line:
            protection_texts.append(line.split(marker, 1)[1])
    return protection_texts


def _source_color_words(source_card: CardRef) -> set[str]:
    color_names = {
        "W": "white",
        "U": "blue",
        "B": "black",
        "R": "red",
        "G": "green",
    }
    return {color_names[color] for color in source_card.colors if color in color_names}


def _protection_text_matches_source(
    protection_text: str,
    source_colors: set[str],
    source_types: set[str],
) -> bool:
    text = protection_text.lower()
    if "everything" in text:
        return True
    if "all colors" in text and source_colors:
        return True
    if "colorless" in text and not source_colors:
        return True
    if "multicolored" in text and len(source_colors) > 1:
        return True
    if "monocolored" in text and len(source_colors) == 1:
        return True
    if source_colors and any(color in text for color in source_colors):
        return True
    return any(type_name in text for type_name in source_types)


def _sorted_opponents(state: GameState) -> list[PlayerState]:
    return sorted(state.opponents, key=lambda player: _player_threat_score(player), reverse=True)


def _player_threat_score(player: PlayerState) -> float:
    board_score = sum(_permanent_threat_score(player, permanent) for permanent in player.battlefield)
    low_life_penalty = max(0, 40 - player.life) * -0.05
    commander_score = 2.0 if player.commander else 0.0
    return board_score + commander_score + low_life_penalty


def _permanent_threat_score(player: PlayerState, permanent: Permanent) -> float:
    card = permanent.card
    text = card.oracle_text.lower()
    score = card.mana_value
    if card.is_creature:
        score += (permanent.power or 0) + (permanent.toughness or 0) * 0.5
    if player.commander and card.name == player.commander.name:
        score += 5
    for hint in ("create", "draw", "destroy", "exile", "sacrifice", "whenever", "double", "token"):
        if hint in text:
            score += 1.5
    if permanent.tapped:
        score -= 0.5
    return score


def _can_cast_now(state: GameState, card: CardRef) -> bool:
    if _has_flash_timing(card) or _is_instant(card):
        return True
    return _is_main_phase(state) and not state.visible_stack


def _can_use_sorcery_timing(state: GameState) -> bool:
    return _is_main_phase(state) and not state.visible_stack


def _is_instant(card: CardRef) -> bool:
    return any(type_name.lower() == "instant" for type_name in card.types)


def _has_flash_timing(card: CardRef) -> bool:
    for line in card.oracle_text.lower().splitlines():
        text = line.strip()
        if text == "flash" or text.startswith("flash ") or text.startswith("flash("):
            return True
    return False


def _is_main_phase(state: GameState) -> bool:
    phase = state.phase.lower()
    return "main" in phase or phase in {"precombat_main", "postcombat_main"}


def _is_attack_phase(state: GameState) -> bool:
    phase = state.phase.lower().replace("-", "_").replace(" ", "_")
    if "main" in phase or "precombat" in phase or "postcombat" in phase:
        return False
    return (
        phase in {"combat", "combat_phase", "attack", "attackers", "declare_attackers"}
        or "declare_attack" in phase
    )


def _land_drop_limit(active: PlayerState) -> int:
    extra_land = sum(_extra_land_drops(permanent.card.oracle_text) for permanent in active.battlefield)
    return 1 + extra_land


def _extra_land_drops(oracle_text: str) -> int:
    text = oracle_text.lower()
    if "play any number of lands" in text:
        return 99
    if "three additional lands" in text or "up to three additional lands" in text:
        return 3
    if "two additional lands" in text or "up to two additional lands" in text:
        return 2
    if "additional land" in text:
        return 1
    return 0


def _commander_is_visible_outside_command_zone(active: PlayerState) -> bool:
    commander = active.commander
    if not commander:
        return False
    commander_name = commander.name
    return (
        any(card.name == commander_name for card in active.hand)
        or any(card.name == commander_name for card in active.graveyard)
        or any(permanent.card.name == commander_name for permanent in active.battlefield)
    )


def _has_tap_ability(card: CardRef) -> bool:
    text = card.oracle_text.lower()
    if "{t}" in text:
        return True
    return any(line.strip().startswith(("tap:", "tap :")) for line in text.splitlines())


def _activation_requires_sorcery_timing(card: CardRef) -> bool:
    text = card.oracle_text.lower()
    return "only as a sorcery" in text or "any time you could cast a sorcery" in text


def _can_attack(permanent: Permanent, active: PlayerState) -> bool:
    if not permanent.card.is_creature or permanent.tapped:
        return False
    if _has_summoning_sickness_for_tap_or_attack(permanent):
        return False
    has_defender = _has_defender(permanent.card)
    defender_attack_allowed = _card_allows_own_defender_to_attack(
        permanent.card
    ) or _battlefield_allows_defenders_to_attack(active)
    if has_defender and not defender_attack_allowed:
        return False
    if _has_cannot_attack_text(permanent.card, ignore_defender_reminder=has_defender and defender_attack_allowed):
        return False
    return True


def _has_cannot_attack_text(card: CardRef, ignore_defender_reminder: bool = False) -> bool:
    text = card.oracle_text.lower()
    if ignore_defender_reminder:
        for reminder in (
            "defender (this creature can't attack.)",
            "defender (this creature can’t attack.)",
            "defender (this creature cannot attack.)",
        ):
            text = text.replace(reminder, "defender")
    return "can't attack" in text or "can’t attack" in text or "cannot attack" in text


def _has_defender(card: CardRef) -> bool:
    return "defender" in card.oracle_text.lower()


def _card_allows_own_defender_to_attack(card: CardRef) -> bool:
    text = card.oracle_text.lower()
    return (
        "can attack as though it didn't have defender" in text
        or "can attack as though it doesn't have defender" in text
        or "can attack as though it did not have defender" in text
    )


def _battlefield_allows_defenders_to_attack(active: PlayerState) -> bool:
    for permanent in active.battlefield:
        text = permanent.card.oracle_text.lower()
        if "creatures you control with defender can attack as though" in text:
            return True
        if "creatures with defender can attack as though" in text:
            return True
    return False


def _requires_target(card: CardRef) -> bool:
    text = card.oracle_text.lower()
    if "target" not in text:
        return False
    target_requirement_phrases = (
        "any target",
        "counter target",
        "target spell",
        "target ability",
        "target activated",
        "target triggered",
        "target permanent",
        "target nonland permanent",
        "target noncreature",
        "target attacking",
        "target blocking",
        "target opponent",
        "target player",
        "target creature",
        "target artifact",
        "target enchantment",
        "target land",
        "target planeswalker",
        "target battle",
        "target card",
        "target instant",
        "target sorcery",
    )
    return any(phrase in text for phrase in target_requirement_phrases)


def _has_summoning_sickness_for_tap_or_attack(permanent: Permanent) -> bool:
    if not permanent.summoning_sick or not permanent.card.is_creature:
        return False
    return "haste" not in permanent.card.oracle_text.lower()


def _permanent_matches_target_text(
    permanent: Permanent,
    target_text: str,
    allow_generic_you_control: bool = False,
) -> bool:
    card_types = {card_type.lower() for card_type in permanent.card.types}
    if "target noncreature permanent" in target_text:
        return "creature" not in card_types
    if "target nonland permanent" in target_text:
        return "land" not in card_types
    if "target permanent" in target_text:
        return True
    if "any target" in target_text:
        return bool(card_types.intersection({"battle", "creature", "planeswalker"}))
    if "target attacking" in target_text or "target blocking" in target_text:
        # The fallback state does not yet track combat roles, so avoid fake combat-only targets.
        return False

    wanted_types = _wanted_target_types(target_text)
    if wanted_types:
        return bool(card_types.intersection(wanted_types))
    if allow_generic_you_control and "target" in target_text and "you control" in target_text:
        return True
    return False


def _wanted_target_types(target_text: str) -> set[str]:
    wanted: set[str] = set()
    for type_name in ("artifact", "battle", "creature", "enchantment", "land", "planeswalker"):
        if (
            f"target {type_name}" in target_text
            or f"target nonland {type_name}" in target_text
            or f", {type_name}" in target_text
            or f"or {type_name}" in target_text
        ):
            wanted.add(type_name)
    return wanted


def _mentions_player_target(text: str) -> bool:
    return (
        "any target" in text
        or "target opponent" in text
        or "target player" in text
        or "target player or planeswalker" in text
    )


def _dedupe_targets(targets: list[tuple[str | None, str | None]]) -> list[tuple[str | None, str | None]]:
    deduped: dict[tuple[str, str], tuple[str | None, str | None]] = {}
    for player_name, card_name in targets:
        key = (player_name or "", card_name or "")
        deduped.setdefault(key, (player_name, card_name))
    return list(deduped.values())


def _dedupe_actions(actions: list[LegalAction]) -> list[LegalAction]:
    deduped: dict[tuple[str, str, str, str], LegalAction] = {}
    for action in actions:
        key = (
            action.kind,
            action.text,
            action.card.name if action.card else "",
            action.target_card or action.target_player or "",
        )
        deduped.setdefault(key, action)
    return list(deduped.values())
