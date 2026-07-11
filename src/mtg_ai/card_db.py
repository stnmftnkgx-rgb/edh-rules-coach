from __future__ import annotations

from dataclasses import dataclass
from difflib import get_close_matches
import json
from pathlib import Path
from typing import Any

from .core import CardRef, GameState, LegalAction, Permanent
from .decklist import Decklist, load_deck_folder, load_decklist


@dataclass(slots=True)
class CardRecord:
    name: str
    mana_value: float = 0
    types: list[str] | None = None
    colors: list[str] | None = None
    color_identity: list[str] | None = None
    oracle_text: str = ""
    type_line: str = ""
    layout: str = ""
    legalities: dict[str, str] | None = None
    image_uri: str = ""
    parent_name: str | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CardRecord":
        raw_color_identity = data.get("color_identity")
        return cls(
            name=str(data.get("name", "Unknown Card")),
            mana_value=float(data.get("mana_value", 0) or 0),
            types=list(data.get("types", [])),
            colors=list(data.get("colors", [])),
            color_identity=list(raw_color_identity) if raw_color_identity is not None else None,
            oracle_text=str(data.get("oracle_text", "")),
            type_line=str(data.get("type_line", "")),
            layout=str(data.get("layout", "")),
            legalities=dict(data.get("legalities", {})),
            image_uri=str(data.get("image_uri", "")),
            parent_name=data.get("parent_name"),
        )

    def to_card_ref(self, display_name: str | None = None) -> CardRef:
        return CardRef(
            name=display_name or self.name,
            mana_value=self.mana_value,
            types=list(self.types or []),
            colors=list(self.colors or []),
            oracle_text=self.oracle_text,
        )

    @property
    def commander_legal(self) -> bool:
        return (self.legalities or {}).get("commander") == "legal"


@dataclass(slots=True)
class DeckValidationResult:
    deck_name: str
    total_entries: int
    found: int
    missing: list[str]
    not_commander_legal: list[str]

    @property
    def ok(self) -> bool:
        return not self.missing and not self.not_commander_legal

    def to_dict(self) -> dict[str, Any]:
        return {
            "deck_name": self.deck_name,
            "total_entries": self.total_entries,
            "found": self.found,
            "missing": self.missing,
            "not_commander_legal": self.not_commander_legal,
            "ok": self.ok,
        }


class CardDatabase:
    def __init__(self, index: dict[str, dict[str, Any]]) -> None:
        self.index = index

    @classmethod
    def load(cls, path: str | Path) -> "CardDatabase":
        db_path = Path(path)
        if not db_path.exists():
            raise FileNotFoundError(
                f"Card database not found: {db_path}. Run `python -m mtg_ai download-data --cards --build-index` first."
            )
        return cls(json.loads(db_path.read_text(encoding="utf-8")))

    def lookup(self, name: str) -> CardRecord | None:
        data = self.index.get(normalize_name(name))
        return CardRecord.from_dict(data) if data else None

    def suggest_names(self, name: str, limit: int = 5) -> list[str]:
        matches = get_close_matches(normalize_name(name), self.index.keys(), n=limit, cutoff=0.6)
        suggestions: list[str] = []
        seen: set[str] = set()
        for match in matches:
            display = str(self.index[match].get("name", match))
            key = normalize_name(display)
            if key in seen:
                continue
            seen.add(key)
            suggestions.append(display)
        return suggestions

    def enrich_card(self, card: CardRef) -> CardRef:
        record = self.lookup(card.name)
        if not record:
            return card
        return record.to_card_ref(display_name=card.name)

    def validate_deck(
        self, deck: Decklist, check_commander_legal: bool = True
    ) -> DeckValidationResult:
        missing: list[str] = []
        not_commander_legal: list[str] = []
        found = 0
        unique_names = sorted(set(deck.all_card_names()))
        for card_name in unique_names:
            record = self.lookup(card_name)
            if not record:
                missing.append(card_name)
                continue
            found += 1
            if check_commander_legal and not record.commander_legal:
                not_commander_legal.append(card_name)
        return DeckValidationResult(
            deck_name=deck.name,
            total_entries=len(unique_names),
            found=found,
            missing=missing,
            not_commander_legal=not_commander_legal,
        )


def normalize_name(name: str) -> str:
    return " ".join(
        name.lower()
        .replace("\u2019", "'")
        .replace("\u2018", "'")
        .replace("\u201c", '"')
        .replace("\u201d", '"')
        .split()
    )


def validate_deck_file(deck_path: str | Path, db_path: str | Path) -> DeckValidationResult:
    return CardDatabase.load(db_path).validate_deck(load_decklist(deck_path))


def validate_deck_folder(folder: str | Path, db_path: str | Path) -> list[DeckValidationResult]:
    db = CardDatabase.load(db_path)
    return [db.validate_deck(deck) for deck in load_deck_folder(folder)]


def enrich_state(state: GameState, db: CardDatabase) -> GameState:
    for player in state.players:
        if player.commander:
            player.commander = db.enrich_card(player.commander)
        player.hand = [db.enrich_card(card) for card in player.hand]
        player.graveyard = [db.enrich_card(card) for card in player.graveyard]
        player.battlefield = [
            Permanent(
                card=db.enrich_card(permanent.card),
                controller=permanent.controller,
                tapped=permanent.tapped,
                summoning_sick=permanent.summoning_sick,
                power=permanent.power,
                toughness=permanent.toughness,
            )
            for permanent in player.battlefield
        ]
    state.visible_stack = [db.enrich_card(card) for card in state.visible_stack]
    state.legal_actions = [_enrich_action(action, db) for action in state.legal_actions]
    state.notes.append("Card metadata enriched from local card database.")
    return state


def enrich_state_file(state_path: str | Path, db_path: str | Path, out_path: str | Path) -> Path:
    from .coach import load_state

    state = enrich_state(load_state(state_path), CardDatabase.load(db_path))
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(state_to_dict(state), ensure_ascii=False, indent=2), encoding="utf-8")
    return out


def state_to_dict(state: GameState) -> dict[str, Any]:
    return {
        "turn": state.turn,
        "active_player": state.active_player,
        "phase": state.phase,
        "source": state.source,
        "confidence": state.confidence,
        "notes": state.notes,
        "players": [
            {
                "name": player.name,
                "life": player.life,
                "commander": player.commander.to_dict() if player.commander else None,
                "hand": [card.to_dict() for card in player.hand],
                "battlefield": [
                    {
                        "card": permanent.card.to_dict(),
                        "controller": permanent.controller,
                        "tapped": permanent.tapped,
                        "summoning_sick": permanent.summoning_sick,
                        "power": permanent.power,
                        "toughness": permanent.toughness,
                    }
                    for permanent in player.battlefield
                ],
                "graveyard": [card.to_dict() for card in player.graveyard],
                "available_mana": player.available_mana,
                "lands_played_this_turn": player.lands_played_this_turn,
                "commander_casts": player.commander_casts,
                "known_deck": player.known_deck,
            }
            for player in state.players
        ],
        "visible_stack": [card.to_dict() for card in state.visible_stack],
        "legal_actions": [action.to_dict() for action in state.legal_actions],
    }


def _enrich_action(action: LegalAction, db: CardDatabase) -> LegalAction:
    if action.card:
        action.card = db.enrich_card(action.card)
    return action
