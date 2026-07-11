from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path

from .core import GameState, LegalAction, PolicyRecommendation
from .features import FEATURE_NAMES, feature_vector
from .policy import HeuristicPolicy


@dataclass(slots=True)
class LinearPolicyModel:
    feature_names: list[str] = field(default_factory=lambda: list(FEATURE_NAMES))
    weights: list[float] = field(default_factory=lambda: [0.0 for _ in FEATURE_NAMES])
    metadata: dict[str, object] = field(default_factory=dict)

    def score(self, state: GameState, action: LegalAction) -> float:
        vector = feature_vector(state, action)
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
    def load(cls, path: str | Path) -> "LinearPolicyModel":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        names = list(data.get("feature_names", []))
        if names != FEATURE_NAMES:
            raise ValueError("Model feature schema does not match this code version.")
        return cls(
            feature_names=names,
            weights=[float(value) for value in data.get("weights", [])],
            metadata=dict(data.get("metadata", {})),
        )


class LearnedPolicy:
    """Ranks legal actions with a saved linear model.

    Explanations intentionally reuse the heuristic policy so the user still gets
    readable reasons while the ordering comes from the trained model.
    """

    def __init__(self, model: LinearPolicyModel) -> None:
        self.model = model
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
            score = self.model.score(state, action)
            fallback = heuristic_by_text.get(action.text)
            reasons = list(fallback.reasons) if fallback else ["训练模型认为这个动作价值较高。"]
            warnings = list(fallback.warnings) if fallback else []
            reasons.insert(0, "排序来自已训练的本地线性策略模型。")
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
