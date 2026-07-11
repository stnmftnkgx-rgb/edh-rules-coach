from __future__ import annotations

import json
from pathlib import Path
from typing import Protocol

from .core import GameState, LegalAction, PolicyRecommendation
from .policy import HeuristicPolicy
from .rules import ManualRulesEngine, RulesEngine

UNCERTAINTY_RECOMMENDATION_TEXT = (
    "不确定：局面识别置信度过低，暂不推荐出牌。"
    "请先确认卡名、区域、生命值和可用法力。"
)


class PolicyEngine(Protocol):
    def recommend(
        self, state: GameState, actions: list, top_k: int = 3
    ) -> list[PolicyRecommendation]:
        ...


class Coach:
    def __init__(
        self,
        rules_engine: RulesEngine | None = None,
        policy: PolicyEngine | None = None,
        uncertainty_threshold: float = 0.5,
    ) -> None:
        self.rules_engine = rules_engine or ManualRulesEngine()
        self.policy = policy or HeuristicPolicy()
        self.uncertainty_threshold = uncertainty_threshold

    def recommend(self, state: GameState, top_k: int = 3) -> list[PolicyRecommendation]:
        actions = self.rules_engine.legal_actions(state)
        if self._should_hold_for_confirmation(state):
            return [_uncertain_recommendation(state)]
        return self.policy.recommend(state, actions, top_k=top_k)

    def _should_hold_for_confirmation(self, state: GameState) -> bool:
        return state.confidence < self.uncertainty_threshold


def load_state(path: str | Path) -> GameState:
    state_path = Path(path)
    return GameState.from_dict(json.loads(state_path.read_text(encoding="utf-8")))


def recommendations_as_text(recommendations: list[PolicyRecommendation]) -> str:
    if not recommendations:
        return "没有找到可推荐动作。请检查局面或合法动作输入。"

    lines: list[str] = []
    for index, rec in enumerate(recommendations, start=1):
        lines.append(f"{index}. {rec.action.text}")
        lines.append(f"   分数: {rec.score:.1f} | 置信度: {rec.confidence:.0%}")
        for reason in rec.reasons:
            lines.append(f"   理由: {reason}")
        for warning in rec.warnings:
            lines.append(f"   注意: {warning}")
    return "\n".join(lines)


def _uncertain_recommendation(state: GameState) -> PolicyRecommendation:
    notes = _uncertainty_notes(state)
    reasons = [
        f"当前局面置信度为 {state.confidence:.0%}，低于安全推荐阈值。",
        "为避免根据错误识别乱推荐，系统需要先人工确认公开信息。",
    ]
    if notes:
        reasons.append("局面备注：" + "；".join(notes))
    return PolicyRecommendation(
        action=LegalAction(
            kind="no_recommendation",
            text=UNCERTAINTY_RECOMMENDATION_TEXT,
            metadata={
                "source": "uncertainty_gate",
                "not_a_game_action": True,
                "required_confirmation": [
                    "card_names",
                    "zones",
                    "life_totals",
                    "available_mana",
                ],
            },
        ),
        score=0,
        confidence=max(0.0, min(state.confidence, 1.0)),
        reasons=reasons,
        warnings=["这不是一个游戏动作；确认局面后再重新运行推荐。"],
    )


def _uncertainty_notes(state: GameState) -> list[str]:
    notes: list[str] = []
    for note in state.notes[:2]:
        if note not in notes:
            notes.append(note)
    for note in state.notes:
        if (
            "Unknown card name" in note
            or "Card not found in your known decklist" in note
            or "confidence was lowered" in note
        ) and note not in notes:
            notes.append(note)
    return notes[:6]
