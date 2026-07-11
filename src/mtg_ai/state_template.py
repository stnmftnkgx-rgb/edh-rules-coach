from __future__ import annotations

import csv
from dataclasses import dataclass
from difflib import get_close_matches
import json
from pathlib import Path
import re
from typing import Any

from .card_db import CardDatabase, normalize_name, state_to_dict
from .core import CardRef, GameState, Permanent, PlayerState
from .decklist import load_decklist


OPPONENT_NAMES = ["Opponent A", "Opponent B", "Opponent C"]


@dataclass(slots=True)
class CardSpec:
    name: str
    tapped: bool = False
    summoning_sick: bool = False
    power: int | None = None
    toughness: int | None = None


@dataclass(slots=True)
class TTSAnnotationGroups:
    hand: list[str]
    battlefield: list[str]
    graveyard: list[str]
    stack: list[str]
    opponent_a_battlefield: list[str]
    opponent_b_battlefield: list[str]
    opponent_c_battlefield: list[str]
    notes: list[str]
    used_count: int
    skipped_count: int
    confidence_cap: float = 1.0


def create_personal_state_template(
    manifest_path: str | Path,
    db_path: str | Path,
    out_path: str | Path,
    turn: int = 1,
    phase: str = "precombat_main",
    life: int = 40,
    available_mana: int = 0,
    lands_played_this_turn: int = 0,
    commander_casts: int = 0,
    confidence: float = 0.85,
    hand: list[str] | None = None,
    battlefield: list[str] | None = None,
    graveyard: list[str] | None = None,
    stack: list[str] | None = None,
    opponent_a_battlefield: list[str] | None = None,
    opponent_b_battlefield: list[str] | None = None,
    opponent_c_battlefield: list[str] | None = None,
    opponent_a_life: int = 40,
    opponent_b_life: int = 40,
    opponent_c_life: int = 40,
    source: str = "personal_manifest_template",
    extra_notes: list[str] | None = None,
) -> Path:
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8-sig"))
    db = CardDatabase.load(db_path)
    commander_names = list(manifest.get("deck", {}).get("commanders", []))
    known_deck_names = _known_deck_names_from_manifest(manifest)
    own_battlefield = parse_card_specs(battlefield)
    opponent_a_permanents = parse_card_specs(opponent_a_battlefield)
    opponent_b_permanents = parse_card_specs(opponent_b_battlefield)
    opponent_c_permanents = parse_card_specs(opponent_c_battlefield)
    unknown_cards = _unknown_card_report(
        db,
        [
            *commander_names[:1],
            *(hand or []),
            *(graveyard or []),
            *(stack or []),
            *(spec.name for spec in own_battlefield),
            *(spec.name for spec in opponent_a_permanents),
            *(spec.name for spec in opponent_b_permanents),
            *(spec.name for spec in opponent_c_permanents),
        ],
    )
    deck_mismatches = _known_deck_mismatch_report(
        known_deck_names,
        {
            "hand": hand or [],
            "graveyard": graveyard or [],
        },
    )
    effective_confidence = min(confidence, 0.45) if unknown_cards or deck_mismatches else confidence
    commander = _card(commander_names[0], db) if commander_names else None

    players = [
        PlayerState(
            name="You",
            life=life,
            commander=commander,
            hand=[_card(name, db) for name in hand or []],
            battlefield=[_permanent(spec, "You", db) for spec in own_battlefield],
            graveyard=[_card(name, db) for name in graveyard or []],
            available_mana=available_mana,
            lands_played_this_turn=lands_played_this_turn,
            commander_casts=commander_casts,
            known_deck=True,
        ),
        _opponent("Opponent A", opponent_a_life, opponent_a_permanents, db),
        _opponent("Opponent B", opponent_b_life, opponent_b_permanents, db),
        _opponent("Opponent C", opponent_c_life, opponent_c_permanents, db),
    ]
    state = GameState(
        turn=turn,
        active_player="You",
        phase=phase,
        players=players,
        visible_stack=[_card(name, db) for name in stack or []],
        legal_actions=[],
        source=source,
        confidence=effective_confidence,
        notes=[
            f"Created from personal deck manifest: {manifest_path}",
            "Fill or edit this JSON with TTS/manual public information, then run recommend --generate-actions.",
            "Opponents are treated as unknown decklists; only public battlefield/life data is included.",
            *(extra_notes or []),
            *_unknown_card_notes(unknown_cards),
            *_known_deck_mismatch_notes(deck_mismatches),
        ],
    )
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(state_to_dict(state), ensure_ascii=False, indent=2), encoding="utf-8")
    return out


def create_personal_state_from_tts_annotations(
    annotations_path: str | Path,
    manifest_path: str | Path,
    db_path: str | Path,
    out_path: str | Path,
    turn: int = 1,
    phase: str = "precombat_main",
    life: int = 40,
    available_mana: int = 0,
    lands_played_this_turn: int = 0,
    commander_casts: int = 0,
    confidence: float = 0.85,
    opponent_a_life: int = 40,
    opponent_b_life: int = 40,
    opponent_c_life: int = 40,
) -> Path:
    rows = load_tts_annotation_rows(annotations_path)
    grouped = _group_tts_annotation_rows(rows)
    effective_confidence = min(confidence, grouped.confidence_cap)
    notes = [
        f"Created from reviewed TTS annotations: {annotations_path}",
        f"Used {grouped.used_count} labeled TTS rows; skipped {grouped.skipped_count} unlabeled/ignored rows.",
        *grouped.notes,
    ]
    return create_personal_state_template(
        manifest_path=manifest_path,
        db_path=db_path,
        out_path=out_path,
        turn=turn,
        phase=phase,
        life=life,
        available_mana=available_mana,
        lands_played_this_turn=lands_played_this_turn,
        commander_casts=commander_casts,
        confidence=effective_confidence,
        hand=grouped.hand,
        battlefield=grouped.battlefield,
        graveyard=grouped.graveyard,
        stack=grouped.stack,
        opponent_a_battlefield=grouped.opponent_a_battlefield,
        opponent_b_battlefield=grouped.opponent_b_battlefield,
        opponent_c_battlefield=grouped.opponent_c_battlefield,
        opponent_a_life=opponent_a_life,
        opponent_b_life=opponent_b_life,
        opponent_c_life=opponent_c_life,
        source="personal_tts_annotations",
        extra_notes=notes,
    )


def load_tts_annotation_rows(path: str | Path) -> list[dict[str, Any]]:
    annotation_path = Path(path)
    if not annotation_path.exists():
        raise FileNotFoundError(annotation_path)
    if annotation_path.suffix.lower() == ".csv":
        with annotation_path.open(newline="", encoding="utf-8-sig") as handle:
            return [dict(row) for row in csv.DictReader(handle)]

    data = json.loads(annotation_path.read_text(encoding="utf-8-sig"))
    if isinstance(data, list):
        rows = data
    else:
        rows = data.get("detections", [])
    if not isinstance(rows, list):
        raise ValueError("TTS annotations JSON must contain a detections list.")
    return [dict(row) for row in rows]


def _group_tts_annotation_rows(rows: list[dict[str, Any]]) -> TTSAnnotationGroups:
    groups = TTSAnnotationGroups(
        hand=[],
        battlefield=[],
        graveyard=[],
        stack=[],
        opponent_a_battlefield=[],
        opponent_b_battlefield=[],
        opponent_c_battlefield=[],
        notes=[],
        used_count=0,
        skipped_count=0,
    )

    for row in rows:
        card_name = str(row.get("card_name") or row.get("name") or "").strip()
        review_status = str(row.get("review_status") or "").strip().lower()
        if not card_name or review_status in {"skip", "skipped", "ignore", "ignored", "uncertain"}:
            groups.skipped_count += 1
            continue

        destination = _annotation_zone_destination(str(row.get("zone") or ""))
        if not destination:
            groups.skipped_count += 1
            groups.confidence_cap = min(groups.confidence_cap, 0.45)
            groups.notes.append(
                f"TTS annotation row {row.get('id', '?')} has card_name '{card_name}' but an unknown zone: {row.get('zone', '')}."
            )
            continue

        getattr(groups, destination).append(_annotation_card_spec(row, card_name))
        groups.used_count += 1

        row_confidence = _float_or_none(row.get("confidence"))
        zone_confidence = _float_or_none(row.get("zone_confidence"))
        if (row_confidence is not None and row_confidence < 0.5) or (
            zone_confidence is not None and zone_confidence < 0.5
        ):
            groups.confidence_cap = min(groups.confidence_cap, 0.45)
            groups.notes.append(
                f"TTS annotation row {row.get('id', '?')} used a low-confidence detection or zone guess."
            )

    if groups.used_count == 0:
        groups.confidence_cap = min(groups.confidence_cap, 0.45)
        groups.notes.append("No labeled TTS annotation rows were converted into the game state.")
    return groups


def _annotation_zone_destination(zone: str) -> str | None:
    key = zone.strip().lower().replace("-", "_").replace(" ", "_")
    aliases = {
        "you_hand": "hand",
        "your_hand": "hand",
        "hand": "hand",
        "you_battlefield": "battlefield",
        "your_battlefield": "battlefield",
        "you_board": "battlefield",
        "battlefield": "battlefield",
        "board": "battlefield",
        "you_graveyard": "graveyard",
        "your_graveyard": "graveyard",
        "graveyard": "graveyard",
        "stack": "stack",
        "visible_stack": "stack",
        "opponent_a": "opponent_a_battlefield",
        "opponent_a_board": "opponent_a_battlefield",
        "opponent_a_battlefield": "opponent_a_battlefield",
        "opponent_b": "opponent_b_battlefield",
        "opponent_b_board": "opponent_b_battlefield",
        "opponent_b_battlefield": "opponent_b_battlefield",
        "opponent_c": "opponent_c_battlefield",
        "opponent_c_board": "opponent_c_battlefield",
        "opponent_c_battlefield": "opponent_c_battlefield",
    }
    return aliases.get(key)


def _annotation_card_spec(row: dict[str, Any], card_name: str) -> str:
    parts = [card_name]
    tapped = str(row.get("tapped") or "").strip().lower()
    if "|" not in card_name:
        if tapped in {"true", "1", "yes", "y", "tapped", "tap"}:
            parts.append("tapped")
        elif tapped in {"false", "0", "no", "n", "untapped"}:
            parts.append("untapped")
        summoning_sick = str(
            row.get("summoning_sick") or row.get("summoningSick") or row.get("entered_this_turn") or ""
        ).strip().lower()
        if summoning_sick in {"true", "1", "yes", "y", "summoning_sick", "sick", "entered_this_turn"}:
            parts.append("summoning_sick")
        power = str(row.get("power") or "").strip()
        toughness = str(row.get("toughness") or "").strip()
        if power and toughness:
            parts.append(f"{power}/{toughness}")
    return "|".join(parts)


def _float_or_none(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def parse_card_args(values: list[str] | None) -> list[str]:
    cards: list[str] = []
    for value in values or []:
        cards.extend(card.strip() for card in value.split(";") if card.strip())
    return cards


def parse_card_specs(values: list[str] | None) -> list[CardSpec]:
    return [_parse_card_spec(value) for value in parse_card_args(values)]


def _parse_card_spec(value: str) -> CardSpec:
    parts = [part.strip() for part in value.split("|") if part.strip()]
    if not parts:
        return CardSpec(name="")
    spec = CardSpec(name=parts[0])
    for part in parts[1:]:
        lower = part.lower()
        if lower in {"tapped", "tap", "横置"}:
            spec.tapped = True
            continue
        if lower in {"untapped", "未横置"}:
            spec.tapped = False
            continue
        if lower in {"summoning_sick", "summoningsick", "sick", "entered_this_turn", "entered", "召唤失调"}:
            spec.summoning_sick = True
            continue
        if lower in {"not_sick", "ready", "haste", "no_summoning_sick", "不召唤失调"}:
            spec.summoning_sick = False
            continue
        match = re.fullmatch(r"(-?\d+)\s*/\s*(-?\d+)", part)
        if match:
            spec.power = int(match.group(1))
            spec.toughness = int(match.group(2))
    return spec


def _opponent(name: str, life: int, battlefield: list[CardSpec], db: CardDatabase) -> PlayerState:
    return PlayerState(
        name=name,
        life=life,
        commander=None,
        hand=[],
        battlefield=[_permanent(spec, name, db) for spec in battlefield],
        graveyard=[],
        available_mana=0,
        lands_played_this_turn=0,
        known_deck=False,
    )


def _permanent(spec: CardSpec, controller: str, db: CardDatabase) -> Permanent:
    return Permanent(
        card=_card(spec.name, db),
        controller=controller,
        tapped=spec.tapped,
        summoning_sick=spec.summoning_sick,
        power=spec.power,
        toughness=spec.toughness,
    )


def _card(name: str, db: CardDatabase) -> CardRef:
    record = db.lookup(name)
    if record:
        return record.to_card_ref(display_name=name)
    return CardRef(name=name)


def _unknown_card_report(db: CardDatabase, names: list[str]) -> list[dict[str, Any]]:
    report: list[dict[str, Any]] = []
    seen: set[str] = set()
    for name in names:
        key = name.strip().lower()
        if not key or key in seen or db.lookup(name):
            continue
        seen.add(key)
        report.append({"name": name, "suggestions": db.suggest_names(name, limit=3)})
    return report


def _unknown_card_notes(unknown_cards: list[dict[str, Any]]) -> list[str]:
    notes: list[str] = []
    for item in unknown_cards:
        suggestions = item.get("suggestions") or []
        if suggestions:
            notes.append(
                f"Unknown card name: {item['name']}. Did you mean: {', '.join(suggestions)}?"
            )
        else:
            notes.append(f"Unknown card name: {item['name']}. No close local card-name match found.")
    if unknown_cards:
        notes.append("State confidence was lowered because at least one card name could not be confirmed.")
    return notes


def _known_deck_names_from_manifest(manifest: dict[str, Any]) -> list[str]:
    deck = manifest.get("deck", {})
    manifest_names = deck.get("known_card_names") or []
    names = [str(name) for name in manifest_names if str(name).strip()]
    if names:
        return _unique_display_names(names)

    source = deck.get("source")
    if source and Path(str(source)).exists():
        try:
            return _unique_display_names(load_decklist(source).all_card_names())
        except OSError:
            return []
    return []


def _known_deck_mismatch_report(
    known_deck_names: list[str],
    zone_names: dict[str, list[str]],
) -> list[dict[str, Any]]:
    if not known_deck_names:
        return []

    known_by_key = {normalize_name(name): name for name in known_deck_names}
    known_keys = list(known_by_key)
    report: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for zone, names in zone_names.items():
        for name in names:
            key = normalize_name(name)
            if not key or key in known_by_key or (zone, key) in seen:
                continue
            seen.add((zone, key))
            suggestions = [known_by_key[match] for match in get_close_matches(key, known_keys, n=3, cutoff=0.55)]
            report.append({"zone": zone, "name": name, "suggestions": suggestions})
    return report


def _known_deck_mismatch_notes(mismatches: list[dict[str, Any]]) -> list[str]:
    notes: list[str] = []
    for item in mismatches:
        zone = item.get("zone", "private zone")
        suggestions = item.get("suggestions") or []
        if suggestions:
            notes.append(
                f"Card not found in your known decklist ({zone}): {item['name']}. "
                f"Did you mean: {', '.join(suggestions)}?"
            )
        else:
            notes.append(
                f"Card not found in your known decklist ({zone}): {item['name']}. "
                "Check whether this is an OCR/manual-input mistake."
            )
    if mismatches:
        notes.append("State confidence was lowered because your private-zone cards did not match the known personal decklist.")
    return notes


def _unique_display_names(names: list[str]) -> list[str]:
    unique: dict[str, str] = {}
    for name in names:
        if name.strip():
            unique.setdefault(normalize_name(name), name)
    return [unique[key] for key in sorted(unique)]
