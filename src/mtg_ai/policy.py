from __future__ import annotations

from .core import GameState, LegalAction, Permanent, PlayerState, PolicyRecommendation


REMOVAL_HINTS = (
    "destroy",
    "exile",
    "counter",
    "damage",
    "fight",
    "sacrifice",
    "return target",
)
RAMP_HINTS = ("search your library", "add", "land", "treasure", "mana")
DRAW_HINTS = ("draw", "investigate", "scry")
PROTECT_HINTS = ("hexproof", "indestructible", "protection", "phase out")


class HeuristicPolicy:
    """Ranks legal actions for EDH coaching before learned models exist."""

    def recommend(
        self, state: GameState, actions: list[LegalAction], top_k: int = 3
    ) -> list[PolicyRecommendation]:
        if not actions:
            return []
        scored = [self._score_action(state, action) for action in actions]
        scored.sort(key=lambda item: item.score, reverse=True)
        return scored[:top_k]

    def _score_action(self, state: GameState, action: LegalAction) -> PolicyRecommendation:
        active = state.active
        score = 0.0
        reasons: list[str] = []
        warnings: list[str] = []

        if state.confidence < 0.8:
            warnings.append("当前局面识别置信度偏低，建议先人工确认。")

        if action.kind == "play_land":
            score += 30
            reasons.append("EDH 前期稳定下地非常重要。")

        if action.kind == "cast_spell":
            spent_ratio = action.mana_cost / max(active.available_mana, 1)
            score += 20 + 25 * spent_ratio
            reasons.append(f"这会使用约 {spent_ratio:.0%} 的可用法力。")
            card_text = (action.card.oracle_text if action.card else "").lower()
            card_name = action.card.name if action.card else "这张牌"

            if action.card and action.card.is_creature:
                score += 10 + min(action.card.mana_value, 7)
                reasons.append(f"{card_name} 可以增加战场压力。")
            if any(hint in card_text for hint in REMOVAL_HINTS):
                score += 22
                reasons.append("这类互动牌可以处理对手关键威胁。")
            if any(hint in card_text for hint in RAMP_HINTS):
                score += 18
                reasons.append("加速或找地在多人局会提高后续回合资源。")
            if any(hint in card_text for hint in DRAW_HINTS):
                score += 16
                reasons.append("补牌能降低 EDH 长局里的资源断档风险。")
            if any(hint in card_text for hint in PROTECT_HINTS):
                score += 12
                reasons.append("保护效果适合在关键永久物或 commander 受威胁时保留。")

        target_score, target_reasons, target_warnings = self._target_score_adjustment(state, action)
        score += target_score
        reasons.extend(target_reasons)
        warnings.extend(target_warnings)

        if action.kind == "attack":
            target = self._target_priority(state, action.target_player)
            score += 15 + target
            if action.target_player:
                reasons.append(f"攻击 {action.target_player} 可以压低当前最危险或最低血量玩家。")
            else:
                warnings.append("攻击目标不明确，需要人工选择。")

        if action.kind == "activate":
            score += 12
            reasons.append("可启动异能通常代表免费或低成本资源转换。")

        if action.kind == "pass":
            score += 1
            if active.available_mana >= 4:
                score -= 10
                warnings.append("还有较多法力未使用，除非要保留互动，否则过牌偏保守。")
            reasons.append("过牌是安全兜底动作。")

        if action.target_player and action.target_player not in {p.name for p in state.players}:
            score -= 15
            warnings.append("目标玩家不在当前局面里，可能是输入错误。")

        confidence = min(max(state.confidence, 0.05), 1.0)
        if str(action.metadata.get("source", "")).startswith("manual"):
            confidence = min(confidence, 0.85)

        if not reasons:
            reasons.append("该动作在当前合法动作列表中，但启发式信息不足。")

        return PolicyRecommendation(
            action=action,
            score=score,
            confidence=confidence,
            reasons=reasons,
            warnings=warnings,
        )

    def _target_priority(self, state: GameState, target_name: str | None) -> float:
        if not target_name:
            return 0
        target = self._find_player(state, target_name)
        if not target:
            return 0
        low_life_bonus = max(0, 40 - target.life) * 0.5
        board_bonus = sum(1 for permanent in target.battlefield if permanent.card.is_creature) * 2
        commander_bonus = 4 if target.commander else 0
        return low_life_bonus + board_bonus + commander_bonus

    def _find_player(self, state: GameState, name: str) -> PlayerState | None:
        for player in state.players:
            if player.name == name:
                return player
        return None

    def _target_score_adjustment(
        self,
        state: GameState,
        action: LegalAction,
    ) -> tuple[float, list[str], list[str]]:
        if action.kind == "attack" or (not action.target_card and not action.target_player):
            return 0, [], []

        active_name = state.active.name
        if action.target_card:
            owner, permanent = self._find_permanent(state, action.target_player, action.target_card)
            if owner and owner.name == active_name:
                return -35, [], [f"目标是自己的 {action.target_card}，除非有特殊配合，否则不建议这样做。"]
            if owner and permanent:
                priority = self._permanent_priority(owner, permanent)
                reason = f"{action.target_card} 是 {owner.name} 的公开永久物，威胁评分约 {priority:.1f}。"
                return min(priority * 1.8, 35), [reason], []
            stack_card = self._find_stack_card(state, action.target_card)
            if stack_card:
                priority = 10 + stack_card.mana_value * 1.5
                return priority, [f"{action.target_card} 正在堆叠上，及时反击可以阻止它结算。"], []
            return -8, [], [f"目标 {action.target_card} 不在当前公开战场里，建议人工确认。"]

        if action.target_player == active_name:
            return -20, [], ["目标是你自己，除非有明确收益，否则不建议这样做。"]
        target_priority = self._target_priority(state, action.target_player)
        if target_priority > 0 and action.target_player:
            return target_priority, [f"{action.target_player} 当前生命或场面压力较高，作为目标更有价值。"], []
        return 0, [], []

    def _find_permanent(
        self,
        state: GameState,
        owner_name: str | None,
        card_name: str,
    ) -> tuple[PlayerState | None, Permanent | None]:
        players = state.players
        if owner_name:
            owner = self._find_player(state, owner_name)
            players = [owner] if owner else []
        for player in players:
            for permanent in player.battlefield:
                if permanent.card.name == card_name:
                    return player, permanent
        return None, None

    def _find_stack_card(self, state: GameState, card_name: str) -> CardRef | None:
        for card in state.visible_stack:
            if card.name == card_name:
                return card
        return None

    def _permanent_priority(self, owner: PlayerState, permanent: Permanent) -> float:
        card = permanent.card
        text = card.oracle_text.lower()
        score = card.mana_value
        if card.is_creature:
            score += (permanent.power or 0) + (permanent.toughness or 0) * 0.5
        if owner.commander and card.name == owner.commander.name:
            score += 8
        for hint in ("create", "draw", "destroy", "exile", "sacrifice", "whenever", "double", "token"):
            if hint in text:
                score += 1.5
        if permanent.tapped:
            score -= 0.5
        return max(score, 0)
