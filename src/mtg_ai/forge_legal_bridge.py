from __future__ import annotations

import json
import os
import subprocess
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .core import CardRef, GameState, LegalAction, Permanent, PlayerState


PROJECT_ROOT = Path(__file__).resolve().parents[2]
FORGE_HOME = PROJECT_ROOT / "tools" / "forge-release" / "forge-2.0.12"
FORGE_JAR = FORGE_HOME / "forge-gui-desktop-2.0.12-jar-with-dependencies.jar"
BRIDGE_ROOT = PROJECT_ROOT / "tools" / "forge-bridge"
BRIDGE_SRC = BRIDGE_ROOT / "src" / "MtgAiForgeProbe.java"
BRIDGE_CLASSES = BRIDGE_ROOT / "classes"


@dataclass(slots=True)
class ForgeProbeConfig:
    forge_home: Path = FORGE_HOME
    forge_jar: Path = FORGE_JAR
    bridge_src: Path = BRIDGE_SRC
    bridge_classes: Path = BRIDGE_CLASSES
    top_up_mana: bool = True


class ForgeProbeRulesEngine:
    """Uses a small headless Java bridge to ask Forge for playable abilities.

    This is not the final full-game-state API yet. It supports the useful
    public-state subset we can safely reconstruct today: players, life totals,
    active hand, battlefield, graveyard, phase, and an optional mana-source
    top-up based on ``available_mana``.
    """

    def __init__(self, config: ForgeProbeConfig | None = None) -> None:
        self.config = config or ForgeProbeConfig()

    def legal_actions(self, state: GameState) -> list[LegalAction]:
        scenario = state_to_forge_scenario_tsv(state, top_up_mana=self.config.top_up_mana)
        payload = run_forge_probe_scenario(scenario, self.config)
        return forge_probe_payload_to_actions(payload, state)


def state_to_forge_scenario_tsv(state: GameState, top_up_mana: bool = True) -> str:
    lines = [
        "SCENARIO\tstate_json",
        f"FORMAT\t{_state_format(state)}",
        f"ACTIVE\t{_clean_field(state.active_player)}",
        f"PHASE\t{_clean_field(state.phase)}",
    ]
    for player in state.players:
        lines.append(f"PLAYER\t{_clean_field(player.name)}\t{player.life}")

    for player in state.players:
        if player.commander:
            lines.append(f"COMMANDER\t{_clean_field(player.name)}\t{_clean_field(player.commander.name)}")
        for card in player.hand:
            lines.append(f"HAND\t{_clean_field(player.name)}\t{_clean_field(card.name)}")
        for permanent in player.battlefield:
            lines.append(
                "BATTLEFIELD\t"
                f"{_clean_field(player.name)}\t"
                f"{_clean_field(permanent.card.name)}\t"
                f"{str(permanent.tapped).lower()}"
            )
        for card in player.graveyard:
            lines.append(f"GRAVEYARD\t{_clean_field(player.name)}\t{_clean_field(card.name)}")

    if top_up_mana:
        active = state.active
        untapped_sources = sum(
            1
            for permanent in active.battlefield
            if not permanent.tapped and _looks_like_mana_source(permanent.card)
        )
        missing_sources = max(0, int(active.available_mana) - untapped_sources)
        for _ in range(missing_sources):
            # City of Brass is a compact way to represent already-counted flexible mana.
            lines.append(f"BATTLEFIELD\t{_clean_field(active.name)}\tCity of Brass\tfalse")

    return "\n".join(lines) + "\n"


def run_forge_probe_scenario(scenario_tsv: str, config: ForgeProbeConfig | None = None) -> dict[str, Any]:
    cfg = config or ForgeProbeConfig()
    _ensure_probe_compiled(cfg)
    scenario_path = cfg.bridge_classes / f"scenario_{os.getpid()}_{uuid.uuid4().hex}.tsv"
    scenario_path.write_text(scenario_tsv, encoding="utf-8")
    classpath = f"{cfg.bridge_classes};{cfg.forge_jar}"
    try:
        proc = subprocess.run(
            [
                "java",
                "-Djava.awt.headless=true",
                "-cp",
                classpath,
                "MtgAiForgeProbe",
                "--scenario-file",
                str(scenario_path),
            ],
            cwd=str(cfg.forge_home),
            check=False,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=180,
        )
    finally:
        scenario_path.unlink(missing_ok=True)
    if proc.returncode != 0:
        raise RuntimeError(
            "Forge probe failed with exit code "
            f"{proc.returncode}: {proc.stderr.strip() or proc.stdout.strip()}"
        )
    return _extract_probe_json(proc.stdout)


def forge_probe_payload_to_actions(payload: dict[str, Any], state: GameState) -> list[LegalAction]:
    actions = []
    for raw_action in payload.get("actions", []):
        host = str(raw_action.get("host", ""))
        if not host:
            continue
        is_land = bool(raw_action.get("is_land"))
        target_card = str(raw_action.get("target_card") or "") or None
        target_player = str(raw_action.get("target_player") or "") or _target_player_for_card(state, target_card)
        card = _find_card_ref(state, host)
        target_options = _target_options_from_raw(raw_action, state, target_player, target_card)
        if target_options:
            for option_player, option_card, selected_by_forge_ai in target_options:
                actions.append(
                    _probe_action(
                        raw_action,
                        card,
                        is_land,
                        target_player=option_player,
                        target_card=option_card,
                        targeting="forge_target_restrictions",
                        target_chosen_by_forge_ai=selected_by_forge_ai,
                        target_option_count=len(target_options),
                    )
                )
            continue

        inferred_targets = []
        if not is_land and not target_card and not target_player:
            inferred_targets = _infer_targets_after_forge_playability(
                state,
                card,
                str(raw_action.get("text", "")),
            )
        if inferred_targets:
            for inferred_player, inferred_card in inferred_targets:
                actions.append(
                    _probe_action(
                        raw_action,
                        card,
                        is_land,
                        target_player=inferred_player,
                        target_card=inferred_card,
                        targeting="inferred_after_forge_playability",
                    )
                )
            continue
        if not is_land and not target_card and not target_player and _requires_target_text(
            card, str(raw_action.get("text", ""))
        ):
            continue
        actions.append(
            _probe_action(
                raw_action,
                card,
                is_land,
                target_player=target_player,
                target_card=target_card,
                target_chosen_by_forge_ai=bool(target_card or target_player),
            )
        )
    if not actions:
        actions.append(
            LegalAction(
                kind="pass",
                text="Pass the turn",
                metadata={"source": "forge_probe", "reason": "Forge returned no playable actions."},
            )
        )
    return actions


def _probe_action(
    raw_action: dict[str, Any],
    card: CardRef,
    is_land: bool,
    target_player: str | None = None,
    target_card: str | None = None,
    targeting: str | None = None,
    target_chosen_by_forge_ai: bool = False,
    target_option_count: int | None = None,
) -> LegalAction:
    kind = "play_land" if is_land else "cast_spell"
    text = f"Play {card.name}" if is_land else f"Cast {card.name}"
    if target_card:
        text += f" targeting {target_card}"
    elif target_player:
        text += f" targeting {target_player}"
    metadata = {
        "source": "forge_probe",
        "forge_text": raw_action.get("text", ""),
        "chosen_by_forge_ai": bool(raw_action.get("chosen")),
    }
    if targeting:
        metadata["targeting"] = targeting
    if target_option_count is not None:
        metadata["target_option_count"] = target_option_count
    if target_chosen_by_forge_ai:
        metadata["target_chosen_by_forge_ai"] = True
    return LegalAction(
        kind=kind,
        text=text,
        card=card,
        target_player=target_player,
        target_card=target_card,
        mana_cost=card.mana_value,
        metadata=metadata,
    )


def _ensure_probe_compiled(config: ForgeProbeConfig) -> None:
    if not config.forge_jar.exists():
        raise FileNotFoundError(f"Forge jar not found: {config.forge_jar}")
    if not config.bridge_src.exists():
        raise FileNotFoundError(f"Forge bridge source not found: {config.bridge_src}")
    config.bridge_classes.mkdir(parents=True, exist_ok=True)
    class_file = config.bridge_classes / "MtgAiForgeProbe.class"
    if class_file.exists() and class_file.stat().st_mtime >= config.bridge_src.stat().st_mtime:
        return
    proc = subprocess.run(
        [
            "javac",
            "-encoding",
            "UTF-8",
            "-cp",
            str(config.forge_jar),
            "-d",
            str(config.bridge_classes),
            str(config.bridge_src),
        ],
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=60,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"Failed to compile Forge probe: {proc.stderr.strip()}")


def _extract_probe_json(stdout: str) -> dict[str, Any]:
    for line in stdout.splitlines():
        line = line.strip()
        if line.startswith("{") and '"engine":"forge"' in line:
            return json.loads(line)
    raise ValueError(f"Forge probe did not emit a JSON payload. stdout was:\n{stdout}")


def _find_card_ref(state: GameState, name: str) -> CardRef:
    for player in state.players:
        if player.commander and player.commander.name == name:
            return player.commander
        for card in player.hand:
            if card.name == name:
                return card
        for permanent in player.battlefield:
            if permanent.card.name == name:
                return permanent.card
        for card in player.graveyard:
            if card.name == name:
                return card
    return CardRef(name=name)


def _target_player_for_card(state: GameState, target_card: str | None) -> str | None:
    if not target_card:
        return None
    for player in state.players:
        if any(permanent.card.name == target_card for permanent in player.battlefield):
            return player.name
    return None


def _target_options_from_raw(
    raw_action: dict[str, Any],
    state: GameState,
    selected_player: str | None,
    selected_card: str | None,
) -> list[tuple[str | None, str | None, bool]]:
    raw_options = raw_action.get("target_options")
    if not isinstance(raw_options, list):
        return []

    options: list[tuple[str | None, str | None, bool]] = []
    for raw_option in raw_options:
        if not isinstance(raw_option, dict):
            continue
        option_type = str(raw_option.get("type", ""))
        option_name = str(raw_option.get("name", "")).strip()
        option_controller = str(raw_option.get("controller", "")).strip()
        if not option_name:
            continue
        if option_type == "player":
            option_player = option_name
            option_card = None
        else:
            option_player = option_controller or _target_player_for_card(state, option_name)
            option_card = option_name
            if not _target_card_is_public(state, option_player, option_card):
                continue
        selected = _option_matches_selected_target(option_player, option_card, selected_player, selected_card)
        options.append((option_player, option_card, selected))

    deduped: dict[tuple[str, str], tuple[str | None, str | None, bool]] = {}
    for option_player, option_card, selected in options:
        key = (option_player or "", option_card or "")
        if key not in deduped or selected:
            deduped[key] = (option_player, option_card, selected)

    return sorted(deduped.values(), key=lambda option: 0 if option[2] else 1)


def _option_matches_selected_target(
    option_player: str | None,
    option_card: str | None,
    selected_player: str | None,
    selected_card: str | None,
) -> bool:
    if selected_card:
        return option_card == selected_card
    if selected_player:
        return option_player == selected_player and option_card is None
    return False


def _target_card_is_public(state: GameState, owner_name: str | None, card_name: str) -> bool:
    players = state.players
    if owner_name:
        players = [player for player in state.players if player.name == owner_name]
    return any(
        permanent.card.name == card_name
        for player in players
        for permanent in player.battlefield
    )


def _infer_targets_after_forge_playability(
    state: GameState,
    card: CardRef,
    forge_text: str = "",
) -> list[tuple[str | None, str | None]]:
    text = f"{card.oracle_text} {forge_text}".lower()
    if not _requires_target_text(card, forge_text):
        return []

    targets: list[tuple[str | None, str | None]] = []
    if "counter target" in text or "target spell" in text:
        targets.extend(
            (None, stack_card.name)
            for stack_card in state.visible_stack[:4]
            if not _spell_cannot_be_countered(stack_card)
        )
    if "you control" in text:
        targets.extend(_own_permanent_targets(state, card, text))
    else:
        targets.extend(_opponent_permanent_targets(state, card, text))
        if _mentions_player_target(text):
            targets.extend((player.name, None) for player in _sorted_opponents(state))
    return _dedupe_targets(targets)


def _requires_target_text(card: CardRef, forge_text: str = "") -> bool:
    text = f"{card.oracle_text} {forge_text}".lower()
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


def _spell_cannot_be_countered(card: CardRef) -> bool:
    text = card.oracle_text.lower()
    return "can't be countered" in text or "cannot be countered" in text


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
            if _permanent_matches_target_text(permanent, target_text):
                candidates.append((_permanent_threat_score(player, permanent), player, permanent))

    candidates.sort(key=lambda item: item[0], reverse=True)
    return [(player.name, permanent.card.name) for _, player, permanent in candidates[:max_targets]]


def _own_permanent_targets(
    state: GameState,
    source_card: CardRef,
    target_text: str,
    max_targets: int = 5,
) -> list[tuple[str | None, str | None]]:
    active = state.active
    candidates = [
        permanent
        for permanent in active.battlefield
        if permanent.card.name != source_card.name
        and _targetable_by_active_player(permanent, source_card, target_is_own=True)
        and _permanent_matches_target_text(permanent, target_text)
    ]
    candidates.sort(key=lambda permanent: _permanent_threat_score(active, permanent), reverse=True)
    return [(active.name, permanent.card.name) for permanent in candidates[:max_targets]]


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


def _permanent_matches_target_text(permanent: Permanent, target_text: str) -> bool:
    card_types = {card_type.lower() for card_type in permanent.card.types}
    if "target noncreature permanent" in target_text:
        return "creature" not in card_types
    if "target nonland permanent" in target_text:
        return "land" not in card_types
    if "target permanent" in target_text:
        return True
    if "any target" in target_text:
        return bool(card_types.intersection({"creature", "planeswalker", "battle"}))
    if "target attacking" in target_text or "target blocking" in target_text:
        # The bridge state does not expose combat roles yet, so avoid guessing.
        return False

    wanted_types = _wanted_target_types(target_text)
    return bool(wanted_types and card_types.intersection(wanted_types))


def _wanted_target_types(target_text: str) -> set[str]:
    wanted_types: set[str] = set()
    for type_name in ("artifact", "battle", "creature", "enchantment", "land", "planeswalker"):
        if (
            f"target {type_name}" in target_text
            or f"target nonland {type_name}" in target_text
            or f", {type_name}" in target_text
            or f"or {type_name}" in target_text
        ):
            wanted_types.add(type_name)
    return wanted_types


def _mentions_player_target(target_text: str) -> bool:
    return (
        "any target" in target_text
        or "target opponent" in target_text
        or "target player" in target_text
        or "target player or planeswalker" in target_text
    )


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


def _dedupe_targets(targets: list[tuple[str | None, str | None]]) -> list[tuple[str | None, str | None]]:
    deduped: dict[tuple[str, str], tuple[str | None, str | None]] = {}
    for player_name, card_name in targets:
        key = (player_name or "", card_name or "")
        deduped.setdefault(key, (player_name, card_name))
    return list(deduped.values())


def _looks_like_mana_source(card: CardRef) -> bool:
    text = card.oracle_text.lower()
    return card.is_land or "add " in text or "add {" in text or "tap: add" in text


def _state_format(state: GameState) -> str:
    return "commander" if any(player.commander for player in state.players) else "constructed"


def _clean_field(value: str) -> str:
    return str(value).replace("\t", " ").replace("\r", " ").replace("\n", " ").strip()
