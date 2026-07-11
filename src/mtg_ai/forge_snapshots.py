from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
from typing import Any

from .card_db import CardDatabase, state_to_dict
from .core import CardRef, GameState, LegalAction, Permanent, PlayerState
from .forge_adapter import parse_forge_log


ACTION_KINDS = {"play_land", "cast_spell"}


def forge_log_to_state_snapshots(
    log_path: str | Path,
    db_path: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Build lightweight state snapshots before each observed Forge action.

    These snapshots are not full Forge game states. They are intentionally
    conservative: battlefield contains lands and resolved permanents observed in
    the log, hidden zones stay unknown, and legal_actions contains the observed
    action plus pass. This creates a bridge from Forge logs to recommendation
    training data while the deeper Forge legal-action API is still being built.
    """

    db = CardDatabase.load(db_path) if db_path else None
    events = parse_forge_log(log_path)
    players = _discover_players(events)
    battlefield: dict[str, list[Permanent]] = {player: [] for player in players}
    current_turn = 0
    current_phase = ""
    current_player = players[0] if players else "Player"
    pending_casts: dict[str, str] = {}
    snapshots: list[dict[str, Any]] = []

    for event in events:
        kind = event["kind"]
        current_turn = int(event["turn"] or current_turn or 1)
        current_phase = event["phase"] or current_phase
        current_player = event["player"] or current_player
        battlefield.setdefault(current_player, [])

        if kind in ACTION_KINDS:
            action = _event_to_action(event, db)
            state = _make_state(
                players=players,
                active_player=current_player,
                turn=current_turn,
                phase=current_phase,
                battlefield=battlefield,
                observed_action=action,
                source=str(log_path),
            )
            snapshots.append(
                {
                    "source_log": str(log_path),
                    "line": event["line"],
                    "expected_action": action.to_dict(),
                    "state": state_to_dict(state),
                    "raw": event["raw"],
                }
            )

        if kind == "play_land":
            battlefield[current_player].append(
                Permanent(
                    card=_card_ref(event["card"], db),
                    controller=current_player,
                    tapped=False,
                )
            )
        elif kind == "cast_spell":
            pending_casts[event["card"]] = current_player
        elif kind == "resolve_stack":
            card_name = event["card"]
            controller = pending_casts.pop(card_name, current_player)
            card = _card_ref(card_name, db)
            if _is_permanent(card):
                battlefield.setdefault(controller, []).append(
                    Permanent(card=card, controller=controller, tapped=False)
                )

    return snapshots


def write_forge_state_snapshots_jsonl(
    log_path: str | Path,
    out_path: str | Path,
    db_path: str | Path | None = None,
) -> Path:
    snapshots = forge_log_to_state_snapshots(log_path, db_path=db_path)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        for snapshot in snapshots:
            fh.write(json.dumps(snapshot, ensure_ascii=False) + "\n")
    return out


def write_first_forge_state_json(
    snapshots_path: str | Path,
    out_path: str | Path,
    index: int = 0,
) -> Path:
    rows = [
        json.loads(line)
        for line in Path(snapshots_path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not rows:
        raise ValueError(f"No snapshots found in {snapshots_path}.")
    if index < 0 or index >= len(rows):
        raise IndexError(f"Snapshot index {index} out of range 0..{len(rows) - 1}.")
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows[index]["state"], ensure_ascii=False, indent=2), encoding="utf-8")
    return out


def _discover_players(events: list[dict[str, Any]]) -> list[str]:
    players: list[str] = []
    for event in events:
        player = event.get("player") or ""
        if player and player.startswith("Ai(") and player not in players:
            players.append(player)
    return players or ["Player A", "Player B"]


def _event_to_action(event: dict[str, Any], db: CardDatabase | None) -> LegalAction:
    card = _card_ref(event["card"], db)
    if event["kind"] == "play_land":
        return LegalAction(
            kind="play_land",
            text=f"Play {card.name}",
            card=card,
            mana_cost=0,
            metadata={"source": "forge_log"},
        )
    return LegalAction(
        kind="cast_spell",
        text=f"Cast {card.name}",
        card=card,
        mana_cost=card.mana_value,
        metadata={"source": "forge_log"},
    )


def _make_state(
    players: list[str],
    active_player: str,
    turn: int,
    phase: str,
    battlefield: dict[str, list[Permanent]],
    observed_action: LegalAction,
    source: str,
) -> GameState:
    states = []
    for name in players:
        states.append(
            PlayerState(
                name=name,
                life=40,
                hand=[],
                battlefield=deepcopy(battlefield.get(name, [])),
                available_mana=max(1, min(turn, 10)),
                lands_played_this_turn=0,
                known_deck=False,
            )
        )
    return GameState(
        turn=turn,
        active_player=active_player,
        phase=phase,
        players=states,
        legal_actions=[
            observed_action,
            LegalAction(kind="pass", text="Pass the turn", metadata={"source": "forge_log"}),
        ],
        source=f"forge_log:{source}",
        confidence=0.7,
        notes=[
            "Simplified state reconstructed from Forge log.",
            "Hidden zones and exact legal action set are not available yet.",
        ],
    )


def _card_ref(name: str, db: CardDatabase | None) -> CardRef:
    if db:
        record = db.lookup(name)
        if record:
            return record.to_card_ref(display_name=name)
    return CardRef(name=name)


def _is_permanent(card: CardRef) -> bool:
    permanent_types = {"Artifact", "Battle", "Creature", "Enchantment", "Land", "Planeswalker"}
    return any(type_name in permanent_types for type_name in card.types)
