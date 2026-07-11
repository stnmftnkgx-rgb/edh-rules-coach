from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from pathlib import Path

from .decklist import Decklist, load_deck_folder


@dataclass(slots=True)
class BanditPolicy:
    """Tiny action-weight learner used only as a self-play smoke test."""

    weights: dict[str, float] = field(
        default_factory=lambda: {
            "play_land": 1.0,
            "ramp": 1.0,
            "draw": 1.0,
            "remove": 1.0,
            "attack": 1.0,
            "pass": 0.2,
        }
    )

    def choose(self, actions: list[str]) -> str:
        weighted = [(a, max(self.weights.get(a, 0.1), 0.01)) for a in actions]
        total = sum(w for _, w in weighted)
        roll = random.random() * total
        upto = 0.0
        for action, weight in weighted:
            upto += weight
            if upto >= roll:
                return action
        return actions[-1]

    def update(self, action: str, reward: float, lr: float = 0.05) -> None:
        self.weights[action] = self.weights.get(action, 1.0) + lr * reward


class SelfPlaySmokeRunner:
    """Fast smoke runner; replace with Forge/XMage game logs for real training."""

    def __init__(self, decks: list[Decklist], seed: int = 7) -> None:
        if len(decks) < 4:
            raise ValueError("EDH self-play smoke test needs at least 4 decks.")
        self.decks = decks[:4]
        random.seed(seed)

    def run(self, games: int, out_path: str | Path) -> dict[str, float]:
        out = Path(out_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        policy = BanditPolicy()
        wins = {deck.name: 0 for deck in self.decks}

        with out.open("w", encoding="utf-8") as fh:
            for game_id in range(1, games + 1):
                result = self._run_one(game_id, policy)
                wins[result["winner"]] += 1
                fh.write(json.dumps(result, ensure_ascii=False) + "\n")

        model_path = out.with_suffix(".model.json")
        model_path.write_text(
            json.dumps({"weights": policy.weights, "wins": wins}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return {name: wins[name] / max(games, 1) for name in wins}

    def _run_one(self, game_id: int, policy: BanditPolicy) -> dict[str, object]:
        life = {deck.name: 40 for deck in self.decks}
        mana = {deck.name: 0 for deck in self.decks}
        log: list[dict[str, object]] = []

        for turn in range(1, 13):
            for deck in self.decks:
                mana[deck.name] = min(mana[deck.name] + 1, 10)
                actions = ["play_land", "ramp", "draw", "remove", "attack", "pass"]
                action = policy.choose(actions)
                reward = self._apply_action(deck.name, action, life, mana)
                policy.update(action, reward)
                log.append(
                    {
                        "turn": turn,
                        "player": deck.name,
                        "action": action,
                        "reward": round(reward, 3),
                        "life": dict(life),
                    }
                )
                alive = [name for name, total in life.items() if total > 0]
                if len(alive) == 1:
                    return {"game_id": game_id, "winner": alive[0], "turns": turn, "log": log}

        winner = max(life, key=lambda name: life[name])
        return {"game_id": game_id, "winner": winner, "turns": 12, "log": log}

    def _apply_action(
        self, player: str, action: str, life: dict[str, int], mana: dict[str, int]
    ) -> float:
        opponents = [name for name in life if name != player and life[name] > 0]
        if not opponents:
            return 0

        if action == "play_land":
            mana[player] = min(mana[player] + 1, 10)
            return 0.4
        if action == "ramp":
            mana[player] = min(mana[player] + 2, 10)
            return 0.6
        if action == "draw":
            return 0.5
        if action == "remove":
            target = random.choice(opponents)
            life[target] -= random.randint(0, 2)
            return 0.2
        if action == "attack":
            target = min(opponents, key=lambda name: life[name])
            damage = random.randint(2, max(3, mana[player] // 2 + 2))
            life[target] -= damage
            return damage / 5
        return -0.1


def run_builtin_smoke(deck_folder: str | Path, games: int, out_path: str | Path) -> dict[str, float]:
    decks = load_deck_folder(deck_folder)
    return SelfPlaySmokeRunner(decks).run(games=games, out_path=out_path)

