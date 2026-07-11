from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Any

from .forge_adapter import parse_forge_log


TRAINABLE_EVENT_KINDS = {"play_land", "cast_spell", "trigger"}


def forge_log_to_training_rows(log_path: str | Path) -> list[dict[str, Any]]:
    events = parse_forge_log(log_path)
    winner = _find_winner(events)
    rows: list[dict[str, Any]] = []
    for event in events:
        if event["kind"] not in TRAINABLE_EVENT_KINDS:
            continue
        reward = 1.0 if winner and event["player"] == winner else 0.0
        if event["kind"] == "trigger":
            reward *= 0.25
        rows.append(
            {
                "source_log": str(log_path),
                "turn": event["turn"],
                "player": event["player"],
                "winner": winner,
                "phase": event["phase"],
                "action_kind": event["kind"],
                "card": event["card"],
                "reward": reward,
                "raw": event["raw"],
            }
        )
    return rows


def write_forge_training_jsonl(log_path: str | Path, out_path: str | Path) -> Path:
    rows = forge_log_to_training_rows(log_path)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    return out


def _find_winner(events: list[dict[str, Any]]) -> str:
    for event in events:
        if event["kind"] != "game_outcome":
            continue
        match = re.search(r"Game Outcome:\s*(.+?)\s+has won", event["raw"], re.IGNORECASE)
        if match:
            return match.group(1)
    for event in events:
        if event["kind"] != "game_result":
            continue
        match = re.search(r"Game Result:.*?(.+?)\s+has won", event["raw"], re.IGNORECASE)
        if match:
            return match.group(1)
    return ""

