from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any

from .card_db import CardDatabase
from .core import CardRef, GameState, LegalAction, PolicyRecommendation
from .policy import DRAW_HINTS, HeuristicPolicy, PROTECT_HINTS, RAMP_HINTS, REMOVAL_HINTS


FORGE_PRIOR_FEATURE_NAMES = [
    "bias",
    "turn_norm",
    "phase_precombat_main",
    "phase_postcombat_main",
    "phase_combat",
    "action_play_land",
    "action_cast_spell",
    "action_trigger",
    "mana_value_norm",
    "card_is_land",
    "card_is_creature",
    "card_is_artifact",
    "card_is_enchantment",
    "card_is_instant_or_sorcery",
    "card_is_removal",
    "card_is_ramp",
    "card_is_draw",
    "card_is_protection",
]


@dataclass(slots=True)
class ForgePriorModel:
    feature_names: list[str] = field(default_factory=lambda: list(FORGE_PRIOR_FEATURE_NAMES))
    weights: list[float] = field(default_factory=lambda: [0.0 for _ in FORGE_PRIOR_FEATURE_NAMES])
    metadata: dict[str, Any] = field(default_factory=dict)

    def score_action(self, state: GameState, action: LegalAction, db: CardDatabase | None = None) -> float:
        vector = action_feature_vector(state, action, db)
        return sum(weight * value for weight, value in zip(self.weights, vector, strict=True))

    def save(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(
            json.dumps(
                {
                    "feature_names": self.feature_names,
                    "weights": self.weights,
                    "metadata": self.metadata,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        return out

    @classmethod
    def load(cls, path: str | Path) -> "ForgePriorModel":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        names = list(data.get("feature_names", []))
        if names != FORGE_PRIOR_FEATURE_NAMES:
            raise ValueError("Forge prior feature schema does not match this code version.")
        return cls(
            feature_names=names,
            weights=[float(value) for value in data.get("weights", [])],
            metadata=dict(data.get("metadata", {})),
        )


class ForgePriorPolicy:
    """Ranks legal actions with a prior trained from Forge sim logs."""

    def __init__(self, model: ForgePriorModel, db: CardDatabase | None = None) -> None:
        self.model = model
        self.db = db
        self.heuristic = HeuristicPolicy()

    def recommend(
        self, state: GameState, actions: list[LegalAction], top_k: int = 3
    ) -> list[PolicyRecommendation]:
        if not actions:
            return []

        heuristic_by_text = {
            rec.action.text: rec
            for rec in self.heuristic.recommend(state, actions, top_k=len(actions))
        }
        recommendations: list[PolicyRecommendation] = []
        for action in actions:
            prior_score = self.model.score_action(state, action, self.db)
            fallback = heuristic_by_text.get(action.text)
            heuristic_score = fallback.score if fallback else 0.0
            score = prior_score + heuristic_score * 0.01
            reasons = list(fallback.reasons) if fallback else ["Forge 对局先验认为这个动作值得考虑。"]
            warnings = list(fallback.warnings) if fallback else []
            reasons.insert(0, "排序结合了 Forge 真实规则引擎对局训练出的动作先验。")
            recommendations.append(
                PolicyRecommendation(
                    action=action,
                    score=score,
                    confidence=min(max(state.confidence, 0.05), 1.0),
                    reasons=reasons,
                    warnings=warnings,
                )
            )

        recommendations.sort(key=lambda item: item.score, reverse=True)
        return recommendations[:top_k]


def row_feature_vector(row: dict[str, Any], db: CardDatabase | None = None) -> list[float]:
    card = _card_from_name(str(row.get("card", "")), db)
    return _feature_vector(
        turn=int(row.get("turn") or 0),
        phase=str(row.get("phase", "")),
        action_kind=str(row.get("action_kind", "")),
        card=card,
    )


def action_feature_vector(
    state: GameState, action: LegalAction, db: CardDatabase | None = None
) -> list[float]:
    card = action.card or CardRef(name="")
    if db and card.name:
        card = db.enrich_card(card)
    return _feature_vector(
        turn=state.turn,
        phase=state.phase,
        action_kind=action.kind,
        card=card,
    )


def train_forge_prior_from_rows(
    rows: list[dict[str, Any]],
    db: CardDatabase | None = None,
    epochs: int = 30,
    learning_rate: float = 0.08,
) -> tuple[ForgePriorModel, dict[str, float]]:
    if not rows:
        raise ValueError("Cannot train Forge prior without rows.")

    model = ForgePriorModel()
    for _ in range(epochs):
        for row in rows:
            vector = row_feature_vector(row, db)
            label = float(row.get("reward", 0.0))
            prediction = sum(w * x for w, x in zip(model.weights, vector, strict=True))
            error = label - prediction
            for index, value in enumerate(vector):
                model.weights[index] += learning_rate * error * value

    errors = []
    correct_direction = 0
    for row in rows:
        prediction = sum(
            w * x for w, x in zip(model.weights, row_feature_vector(row, db), strict=True)
        )
        label = float(row.get("reward", 0.0))
        errors.append(abs(label - prediction))
        if (prediction >= 0.5) == (label >= 0.5):
            correct_direction += 1

    metrics = {
        "rows": float(len(rows)),
        "mean_absolute_error": sum(errors) / len(errors),
        "direction_accuracy": correct_direction / len(rows),
    }
    model.metadata = {
        "kind": "forge_action_prior",
        "trained_from": "forge_sim_training_rows",
        "feature_schema": "forge_prior_v1",
        "metrics": metrics,
    }
    return model, metrics


def train_forge_prior_file(
    rows_path: str | Path | list[str | Path],
    out_model: str | Path,
    report_path: str | Path,
    db_path: str | Path | None = None,
    epochs: int = 30,
    learning_rate: float = 0.08,
) -> dict[str, float]:
    row_paths = rows_path if isinstance(rows_path, list) else [rows_path]
    rows: list[dict[str, Any]] = []
    for path in row_paths:
        rows.extend(_load_rows(path))
    db = CardDatabase.load(db_path) if db_path else None
    model, metrics = train_forge_prior_from_rows(
        rows, db=db, epochs=epochs, learning_rate=learning_rate
    )
    model.save(out_model)
    report = {
        "model": str(out_model),
        "rows": [str(path) for path in row_paths],
        "db": str(db_path) if db_path else "",
        "feature_names": FORGE_PRIOR_FEATURE_NAMES,
        "metrics": metrics,
    }
    out = Path(report_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return metrics


def _load_rows(path: str | Path) -> list[dict[str, Any]]:
    rows = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def _feature_vector(turn: int, phase: str, action_kind: str, card: CardRef) -> list[float]:
    phase_lower = phase.lower()
    kind = action_kind.lower()
    card_text = card.oracle_text.lower()
    type_names = {type_name.lower() for type_name in card.types}
    values = {
        "bias": 1.0,
        "turn_norm": _clamp(turn / 12),
        "phase_precombat_main": _flag("precombat" in phase_lower or phase_lower == "main"),
        "phase_postcombat_main": _flag("postcombat" in phase_lower),
        "phase_combat": _flag("combat" in phase_lower and "main" not in phase_lower),
        "action_play_land": _flag(kind == "play_land"),
        "action_cast_spell": _flag(kind == "cast_spell"),
        "action_trigger": _flag(kind == "trigger"),
        "mana_value_norm": _clamp(card.mana_value / 10),
        "card_is_land": _flag("land" in type_names),
        "card_is_creature": _flag("creature" in type_names),
        "card_is_artifact": _flag("artifact" in type_names),
        "card_is_enchantment": _flag("enchantment" in type_names),
        "card_is_instant_or_sorcery": _flag("instant" in type_names or "sorcery" in type_names),
        "card_is_removal": _flag(any(hint in card_text for hint in REMOVAL_HINTS)),
        "card_is_ramp": _flag(any(hint in card_text for hint in RAMP_HINTS)),
        "card_is_draw": _flag(any(hint in card_text for hint in DRAW_HINTS)),
        "card_is_protection": _flag(any(hint in card_text for hint in PROTECT_HINTS)),
    }
    return [values[name] for name in FORGE_PRIOR_FEATURE_NAMES]


def _card_from_name(name: str, db: CardDatabase | None) -> CardRef:
    if db:
        record = db.lookup(name)
        if record:
            return record.to_card_ref(display_name=name)
    return CardRef(name=name)


def _flag(value: bool) -> float:
    return 1.0 if value else 0.0


def _clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return min(max(float(value), low), high)
