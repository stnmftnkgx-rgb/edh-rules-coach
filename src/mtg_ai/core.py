from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


Zone = str
ActionKind = str


@dataclass(slots=True)
class CardRef:
    name: str
    mana_value: float = 0
    types: list[str] = field(default_factory=list)
    colors: list[str] = field(default_factory=list)
    oracle_text: str = ""

    @classmethod
    def from_dict(cls, data: dict[str, Any] | str) -> "CardRef":
        if isinstance(data, str):
            return cls(name=data)
        return cls(
            name=str(data.get("name", "Unknown Card")),
            mana_value=float(data.get("mana_value", data.get("cmc", 0)) or 0),
            types=list(data.get("types", [])),
            colors=list(data.get("colors", [])),
            oracle_text=str(data.get("oracle_text", "")),
        )

    @property
    def is_land(self) -> bool:
        return any(t.lower() == "land" for t in self.types)

    @property
    def is_creature(self) -> bool:
        return any(t.lower() == "creature" for t in self.types)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "mana_value": self.mana_value,
            "types": self.types,
            "colors": self.colors,
            "oracle_text": self.oracle_text,
        }


@dataclass(slots=True)
class Permanent:
    card: CardRef
    controller: str
    tapped: bool = False
    summoning_sick: bool = False
    power: int | None = None
    toughness: int | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Permanent":
        return cls(
            card=CardRef.from_dict(data.get("card", data.get("name", "Unknown Permanent"))),
            controller=str(data.get("controller", "")),
            tapped=bool(data.get("tapped", False)),
            summoning_sick=bool(
                data.get("summoning_sick", data.get("entered_this_turn", data.get("summoningSick", False)))
            ),
            power=data.get("power"),
            toughness=data.get("toughness"),
        )


@dataclass(slots=True)
class PlayerState:
    name: str
    life: int = 40
    commander: CardRef | None = None
    hand: list[CardRef] = field(default_factory=list)
    battlefield: list[Permanent] = field(default_factory=list)
    graveyard: list[CardRef] = field(default_factory=list)
    available_mana: int = 0
    lands_played_this_turn: int = 0
    commander_casts: int = 0
    known_deck: bool = False

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PlayerState":
        return cls(
            name=str(data.get("name", "Player")),
            life=int(data.get("life", 40)),
            commander=CardRef.from_dict(data["commander"]) if data.get("commander") else None,
            hand=[CardRef.from_dict(card) for card in data.get("hand", [])],
            battlefield=[Permanent.from_dict(p) for p in data.get("battlefield", [])],
            graveyard=[CardRef.from_dict(card) for card in data.get("graveyard", [])],
            available_mana=int(data.get("available_mana", 0)),
            lands_played_this_turn=int(data.get("lands_played_this_turn", 0)),
            commander_casts=int(data.get("commander_casts", data.get("commander_cast_count", 0)) or 0),
            known_deck=bool(data.get("known_deck", False)),
        )


@dataclass(slots=True)
class LegalAction:
    kind: ActionKind
    text: str
    card: CardRef | None = None
    target_player: str | None = None
    target_card: str | None = None
    mana_cost: float = 0
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "LegalAction":
        return cls(
            kind=str(data.get("kind", "pass")),
            text=str(data.get("text", "Pass the turn")),
            card=CardRef.from_dict(data["card"]) if data.get("card") else None,
            target_player=data.get("target_player"),
            target_card=data.get("target_card"),
            mana_cost=float(data.get("mana_cost", 0) or 0),
            metadata=dict(data.get("metadata", {})),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "text": self.text,
            "card": self.card.to_dict() if self.card else None,
            "target_player": self.target_player,
            "target_card": self.target_card,
            "mana_cost": self.mana_cost,
            "metadata": self.metadata,
        }


@dataclass(slots=True)
class GameState:
    turn: int
    active_player: str
    phase: str
    players: list[PlayerState]
    visible_stack: list[CardRef] = field(default_factory=list)
    legal_actions: list[LegalAction] = field(default_factory=list)
    source: str = "manual"
    confidence: float = 1.0
    notes: list[str] = field(default_factory=list)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "GameState":
        return cls(
            turn=int(data.get("turn", 1)),
            active_player=str(data.get("active_player", "You")),
            phase=str(data.get("phase", "main")),
            players=[PlayerState.from_dict(p) for p in data.get("players", [])],
            visible_stack=[CardRef.from_dict(card) for card in data.get("visible_stack", [])],
            legal_actions=[LegalAction.from_dict(a) for a in data.get("legal_actions", [])],
            source=str(data.get("source", "manual")),
            confidence=float(data.get("confidence", 1.0)),
            notes=list(data.get("notes", [])),
        )

    @property
    def active(self) -> PlayerState:
        for player in self.players:
            if player.name == self.active_player:
                return player
        raise ValueError(f"Active player {self.active_player!r} is not in players.")

    @property
    def opponents(self) -> list[PlayerState]:
        return [p for p in self.players if p.name != self.active_player]


@dataclass(slots=True)
class PolicyRecommendation:
    action: LegalAction
    score: float
    confidence: float
    reasons: list[str]
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "action": self.action.to_dict(),
            "score": round(self.score, 3),
            "confidence": round(self.confidence, 3),
            "reasons": self.reasons,
            "warnings": self.warnings,
        }
