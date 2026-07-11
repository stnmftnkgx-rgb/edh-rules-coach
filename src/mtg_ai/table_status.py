from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any


DEFAULT_TURN = 1
DEFAULT_PHASE = "precombat_main"
DEFAULT_LIFE = 40
DEFAULT_AVAILABLE_MANA = 0
DEFAULT_LANDS_PLAYED_THIS_TURN = 0
DEFAULT_COMMANDER_CASTS = 0
DEFAULT_CONFIDENCE = 0.85
DEFAULT_OPPONENT_LIFE = 40

OPPONENT_LABELS = {
    "opponent_a_life": "Opponent A",
    "opponent_b_life": "Opponent B",
    "opponent_c_life": "Opponent C",
}


@dataclass(slots=True)
class TableStatusValues:
    turn: int
    phase: str
    life: int
    available_mana: int
    lands_played_this_turn: int
    commander_casts: int
    confidence: float
    opponent_a_life: int
    opponent_b_life: int
    opponent_c_life: int

    def to_state_kwargs(self) -> dict[str, int | float | str]:
        return {
            "turn": self.turn,
            "phase": self.phase,
            "life": self.life,
            "available_mana": self.available_mana,
            "lands_played_this_turn": self.lands_played_this_turn,
            "commander_casts": self.commander_casts,
            "confidence": self.confidence,
            "opponent_a_life": self.opponent_a_life,
            "opponent_b_life": self.opponent_b_life,
            "opponent_c_life": self.opponent_c_life,
        }


def write_table_status_template(
    out_path: str | Path,
    turn: int = DEFAULT_TURN,
    phase: str = DEFAULT_PHASE,
    life: int = DEFAULT_LIFE,
    available_mana: int = DEFAULT_AVAILABLE_MANA,
    lands_played_this_turn: int = DEFAULT_LANDS_PLAYED_THIS_TURN,
    commander_casts: int = DEFAULT_COMMANDER_CASTS,
    confidence: float = DEFAULT_CONFIDENCE,
    opponent_a_life: int = DEFAULT_OPPONENT_LIFE,
    opponent_b_life: int = DEFAULT_OPPONENT_LIFE,
    opponent_c_life: int = DEFAULT_OPPONENT_LIFE,
) -> Path:
    payload = {
        "source": "mtg_ai_table_status",
        "description": "Edit this before running TTS recommendation. CLI values can still override these fields.",
        "turn": turn,
        "phase": phase,
        "life": life,
        "available_mana": available_mana,
        "lands_played_this_turn": lands_played_this_turn,
        "commander_casts": commander_casts,
        "confidence": confidence,
        "opponents": {
            "Opponent A": {"life": opponent_a_life},
            "Opponent B": {"life": opponent_b_life},
            "Opponent C": {"life": opponent_c_life},
        },
        "notes": [
            "This file is for non-card table status: life totals, available mana, turn, and phase.",
            "commander_casts means how many times your commander has already been cast from the command zone.",
            "Card names and zones still come from manual inputs or TTS annotations.",
            "Flat keys opponent_a_life/opponent_b_life/opponent_c_life are also accepted.",
        ],
    }
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return out


def load_table_status(path: str | Path) -> dict[str, Any]:
    status_path = Path(path)
    if not status_path.exists():
        raise FileNotFoundError(status_path)
    payload = json.loads(status_path.read_text(encoding="utf-8-sig"))
    if not isinstance(payload, dict):
        raise ValueError("Table status JSON must be an object.")
    return payload


def resolve_table_status_values(
    table_status_path: str | Path | None = None,
    *,
    turn: int | None = None,
    phase: str | None = None,
    life: int | None = None,
    available_mana: int | None = None,
    lands_played_this_turn: int | None = None,
    commander_casts: int | None = None,
    confidence: float | None = None,
    opponent_a_life: int | None = None,
    opponent_b_life: int | None = None,
    opponent_c_life: int | None = None,
) -> TableStatusValues:
    status = load_table_status(table_status_path) if table_status_path else {}
    return TableStatusValues(
        turn=_int_value(turn, _status_value(status, "turn"), DEFAULT_TURN),
        phase=_str_value(phase, _status_value(status, "phase"), DEFAULT_PHASE),
        life=_int_value(life, _status_value(status, "life"), DEFAULT_LIFE),
        available_mana=_int_value(
            available_mana,
            _status_value(status, "available_mana", "availableMana"),
            DEFAULT_AVAILABLE_MANA,
        ),
        lands_played_this_turn=_int_value(
            lands_played_this_turn,
            _status_value(status, "lands_played_this_turn", "landsPlayedThisTurn"),
            DEFAULT_LANDS_PLAYED_THIS_TURN,
        ),
        commander_casts=_int_value(
            commander_casts,
            _status_value(
                status,
                "commander_casts",
                "commander_cast_count",
                "commanderCastCount",
                "commanderCasts",
            ),
            DEFAULT_COMMANDER_CASTS,
        ),
        confidence=_float_value(confidence, _status_value(status, "confidence"), DEFAULT_CONFIDENCE),
        opponent_a_life=_int_value(
            opponent_a_life,
            _opponent_life_value(status, "opponent_a_life"),
            DEFAULT_OPPONENT_LIFE,
        ),
        opponent_b_life=_int_value(
            opponent_b_life,
            _opponent_life_value(status, "opponent_b_life"),
            DEFAULT_OPPONENT_LIFE,
        ),
        opponent_c_life=_int_value(
            opponent_c_life,
            _opponent_life_value(status, "opponent_c_life"),
            DEFAULT_OPPONENT_LIFE,
        ),
    )


def _status_value(status: dict[str, Any], *keys: str) -> Any:
    for key in keys:
        value = status.get(key)
        if value not in {None, ""}:
            return value
    return None


def _opponent_life_value(status: dict[str, Any], flat_key: str) -> Any:
    flat_value = _status_value(status, flat_key, _camel_case(flat_key))
    if flat_value is not None:
        return flat_value

    opponents = status.get("opponents") or {}
    if not isinstance(opponents, dict):
        return None

    label = OPPONENT_LABELS[flat_key]
    aliases = {
        label,
        label.lower(),
        label.replace(" ", "_").lower(),
        label.replace("Opponent ", "opponent_").lower(),
        flat_key.removesuffix("_life"),
        flat_key[-6],
    }
    for key, value in opponents.items():
        normalized_key = str(key).strip()
        if normalized_key in aliases or normalized_key.lower() in aliases:
            if isinstance(value, dict):
                life = value.get("life")
                return life if life not in {None, ""} else None
            return value
    return None


def _camel_case(key: str) -> str:
    parts = key.split("_")
    return parts[0] + "".join(part.capitalize() for part in parts[1:])


def _int_value(override: int | None, status_value: Any, default: int) -> int:
    if override is not None:
        return int(override)
    if status_value is not None:
        return int(status_value)
    return default


def _float_value(override: float | None, status_value: Any, default: float) -> float:
    if override is not None:
        return float(override)
    if status_value is not None:
        return float(status_value)
    return default


def _str_value(override: str | None, status_value: Any, default: str) -> str:
    if override:
        return str(override)
    if status_value not in {None, ""}:
        return str(status_value)
    return default
