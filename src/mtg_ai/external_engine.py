from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path

from .core import GameState, LegalAction


class ExternalJsonRulesEngine:
    """Adapter seam for Forge/XMage wrappers.

    The command should accept a state JSON path as its final argument and print
    a JSON array of legal actions to stdout.
    """

    def __init__(self, command: list[str], cwd: str | Path | None = None) -> None:
        if not command:
            raise ValueError("External rules engine command cannot be empty.")
        self.command = command
        self.cwd = Path(cwd) if cwd else None

    def legal_actions(self, state: GameState) -> list[LegalAction]:
        payload = _state_payload(state)
        with tempfile.TemporaryDirectory() as tmp:
            state_path = Path(tmp) / "state.json"
            state_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
            proc = subprocess.run(
                [*self.command, str(state_path)],
                cwd=str(self.cwd) if self.cwd else None,
                check=False,
                capture_output=True,
                text=True,
                encoding="utf-8",
            )
        if proc.returncode != 0:
            raise RuntimeError(
                "External rules engine failed with exit code "
                f"{proc.returncode}: {proc.stderr.strip()}"
            )
        actions = json.loads(proc.stdout)
        if not isinstance(actions, list):
            raise ValueError("External rules engine must output a JSON array.")
        return [LegalAction.from_dict(action) for action in actions]


def _state_payload(state: GameState) -> dict[str, object]:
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
