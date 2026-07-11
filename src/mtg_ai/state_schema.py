from __future__ import annotations

from dataclasses import dataclass
from importlib.resources import files
import json
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator


SCHEMA_RESOURCE = files("mtg_ai").joinpath("schemas/game-state.schema.json")


@dataclass(frozen=True, slots=True)
class StateValidationIssue:
    path: str
    message: str
    validator: str

    def to_dict(self) -> dict[str, str]:
        return {
            "path": self.path,
            "message": self.message,
            "validator": self.validator,
        }


@dataclass(frozen=True, slots=True)
class StateValidationResult:
    state: str
    schema: str
    errors: tuple[StateValidationIssue, ...]

    @property
    def valid(self) -> bool:
        return not self.errors

    def to_dict(self) -> dict[str, Any]:
        return {
            "valid": self.valid,
            "state": self.state,
            "schema": self.schema,
            "errors": [error.to_dict() for error in self.errors],
        }


def load_game_state_schema(schema_path: str | Path | None = None) -> dict[str, Any]:
    if schema_path:
        text = Path(schema_path).read_text(encoding="utf-8")
    else:
        text = SCHEMA_RESOURCE.read_text(encoding="utf-8")
    schema = json.loads(text)
    Draft202012Validator.check_schema(schema)
    return schema


def validate_game_state_payload(
    payload: Any,
    schema_path: str | Path | None = None,
) -> tuple[StateValidationIssue, ...]:
    validator = Draft202012Validator(load_game_state_schema(schema_path))
    errors = sorted(
        validator.iter_errors(payload),
        key=lambda error: (
            tuple(str(part) for part in error.absolute_path),
            error.message,
        ),
    )
    issues = [
        StateValidationIssue(
            path=_json_pointer(error.absolute_path),
            message=error.message,
            validator=str(error.validator),
        )
        for error in errors
    ]
    if isinstance(payload, dict):
        active_player = payload.get("active_player")
        players = payload.get("players")
        if isinstance(active_player, str) and isinstance(players, list):
            player_names = {
                player.get("name")
                for player in players
                if isinstance(player, dict) and isinstance(player.get("name"), str)
            }
            if player_names and active_player not in player_names:
                issues.append(
                    StateValidationIssue(
                        path="/active_player",
                        message="active_player must match one of the names in players",
                        validator="active_player",
                    )
                )
    return tuple(sorted(issues, key=lambda issue: (issue.path, issue.message)))


def validate_game_state_file(
    state_path: str | Path,
    schema_path: str | Path | None = None,
) -> StateValidationResult:
    path = Path(state_path)
    schema_label = str(Path(schema_path)) if schema_path else str(SCHEMA_RESOURCE)
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except OSError as error:
        issue = StateValidationIssue(
            path="$",
            message=f"Unable to read state file: {error}",
            validator="io",
        )
        return StateValidationResult(
            state=str(path),
            schema=schema_label,
            errors=(issue,),
        )
    except json.JSONDecodeError as error:
        issue = StateValidationIssue(
            path="$",
            message=(
                f"Invalid JSON at line {error.lineno}, column {error.colno}: "
                f"{error.msg}"
            ),
            validator="json",
        )
        return StateValidationResult(
            state=str(path),
            schema=schema_label,
            errors=(issue,),
        )
    return StateValidationResult(
        state=str(path),
        schema=schema_label,
        errors=validate_game_state_payload(payload, schema_path=schema_path),
    )


def _json_pointer(path: Any) -> str:
    parts = [str(part).replace("~", "~0").replace("/", "~1") for part in path]
    return "/" + "/".join(parts) if parts else "$"
