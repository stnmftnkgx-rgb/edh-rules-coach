from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import json
from pathlib import Path
import random
from typing import Any

from .coach import load_state
from .core import CardRef, GameState, LegalAction
from .features import FEATURE_NAMES, feature_vector
from .learned_policy import LinearPolicyModel
from .policy import DRAW_HINTS, RAMP_HINTS, REMOVAL_HINTS, HeuristicPolicy


@dataclass(slots=True)
class TrainingExample:
    state: GameState
    action: LegalAction
    label: float


CARD_TEMPLATES = [
    CardRef(
        name="Cultivate",
        mana_value=3,
        types=["Sorcery"],
        colors=["G"],
        oracle_text="Search your library for up to two basic land cards.",
    ),
    CardRef(
        name="Beast Within",
        mana_value=3,
        types=["Instant"],
        colors=["G"],
        oracle_text="Destroy target permanent.",
    ),
    CardRef(
        name="Rhystic Study",
        mana_value=3,
        types=["Enchantment"],
        colors=["U"],
        oracle_text="Whenever an opponent casts a spell, you may draw a card.",
    ),
    CardRef(
        name="Heroic Intervention",
        mana_value=2,
        types=["Instant"],
        colors=["G"],
        oracle_text="Permanents you control gain hexproof and indestructible.",
    ),
    CardRef(
        name="Avenger of Zendikar",
        mana_value=7,
        types=["Creature"],
        colors=["G"],
        oracle_text="Create a 0/1 green Plant creature token for each land you control.",
    ),
    CardRef(name="Forest", mana_value=0, types=["Land"], colors=[], oracle_text=""),
]


def generate_heuristic_examples(
    base_state_path: str | Path,
    count: int,
    seed: int = 11,
) -> list[TrainingExample]:
    rng = random.Random(seed)
    base = load_state(base_state_path)
    policy = HeuristicPolicy()
    examples: list[TrainingExample] = []

    while len(examples) < count:
        state = _mutate_state(base, rng)
        state.legal_actions = _make_actions(state, rng)
        scored = policy.recommend(state, state.legal_actions, top_k=len(state.legal_actions))
        if not scored:
            continue
        min_score = min(rec.score for rec in scored)
        max_score = max(rec.score for rec in scored)
        span = max(max_score - min_score, 1.0)
        for rec in scored:
            label = (rec.score - min_score) / span
            examples.append(TrainingExample(state=state, action=rec.action, label=label))
            if len(examples) >= count:
                break

    return examples


def train_linear_policy(
    examples: list[TrainingExample],
    epochs: int = 18,
    learning_rate: float = 0.08,
) -> tuple[LinearPolicyModel, dict[str, float]]:
    model = LinearPolicyModel()
    if not examples:
        raise ValueError("Cannot train without examples.")

    for epoch in range(epochs):
        random.Random(epoch).shuffle(examples)
        for example in examples:
            vector = feature_vector(example.state, example.action)
            prediction = sum(w * x for w, x in zip(model.weights, vector, strict=True))
            error = example.label - prediction
            for index, value in enumerate(vector):
                model.weights[index] += learning_rate * error * value

    errors = []
    correct_top = 0
    grouped: dict[int, list[TrainingExample]] = {}
    for example in examples:
        pred = model.score(example.state, example.action)
        errors.append(abs(example.label - pred))
        grouped.setdefault(id(example.state), []).append(example)

    for group in grouped.values():
        best_label = max(group, key=lambda item: item.label)
        best_pred = max(group, key=lambda item: model.score(item.state, item.action))
        if best_label.action.text == best_pred.action.text:
            correct_top += 1

    metrics = {
        "examples": float(len(examples)),
        "mean_absolute_error": sum(errors) / len(errors),
        "top_action_accuracy": correct_top / max(len(grouped), 1),
    }
    model.metadata = {
        "kind": "linear_policy",
        "trained_from": "heuristic_generated_examples",
        "feature_schema": "v2",
        "metrics": metrics,
    }
    return model, metrics


def train_policy_from_sample(
    sample_state_path: str | Path,
    out_model: str | Path,
    report_path: str | Path,
    examples: int = 800,
    seed: int = 11,
) -> dict[str, float]:
    training_examples = generate_heuristic_examples(sample_state_path, examples, seed=seed)
    model, metrics = train_linear_policy(training_examples)
    model.save(out_model)
    report = {
        "model": str(out_model),
        "sample_state": str(sample_state_path),
        "feature_names": FEATURE_NAMES,
        "metrics": metrics,
    }
    report_out = Path(report_path)
    report_out.parent.mkdir(parents=True, exist_ok=True)
    report_out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return metrics


def generate_forge_snapshot_examples(
    snapshots_path: str | Path | list[str | Path],
) -> list[TrainingExample]:
    """Build state/action examples from Forge-derived recommendation snapshots."""

    snapshot_paths = snapshots_path if isinstance(snapshots_path, list) else [snapshots_path]
    examples: list[TrainingExample] = []

    for path in snapshot_paths:
        for row in _load_snapshot_rows(path):
            state = GameState.from_dict(row["state"])
            expected = LegalAction.from_dict(row["expected_action"])
            actions = _dedupe_actions([expected, *state.legal_actions])
            for action in actions:
                label = 1.0 if _same_action(action, expected) else 0.0
                examples.append(TrainingExample(state=state, action=action, label=label))

    if not examples:
        raise ValueError("Cannot train from Forge snapshots without examples.")
    return examples


def train_policy_from_forge_snapshots(
    snapshots_path: str | Path | list[str | Path],
    out_model: str | Path,
    report_path: str | Path,
    epochs: int = 18,
    learning_rate: float = 0.08,
) -> dict[str, float]:
    """Train the normal state-aware policy model from Forge state snapshots."""

    snapshot_paths = snapshots_path if isinstance(snapshots_path, list) else [snapshots_path]
    training_examples = generate_forge_snapshot_examples(snapshot_paths)
    model, metrics = train_linear_policy(
        training_examples,
        epochs=epochs,
        learning_rate=learning_rate,
    )
    model.metadata = {
        "kind": "linear_policy",
        "trained_from": "forge_state_snapshots",
        "feature_schema": "v2",
        "metrics": metrics,
    }
    model.save(out_model)
    report = {
        "model": str(out_model),
        "snapshots": [str(path) for path in snapshot_paths],
        "feature_names": FEATURE_NAMES,
        "metrics": metrics,
    }
    report_out = Path(report_path)
    report_out.parent.mkdir(parents=True, exist_ok=True)
    report_out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return metrics


def evaluate_policy_on_forge_snapshots(
    snapshots_path: str | Path | list[str | Path],
    model_path: str | Path,
    report_path: str | Path | None = None,
) -> dict[str, float | str | bool]:
    """Compare a trained model against heuristic and random baselines."""

    snapshot_paths = snapshots_path if isinstance(snapshots_path, list) else [snapshots_path]
    examples = generate_forge_snapshot_examples(snapshot_paths)
    model = LinearPolicyModel.load(model_path)
    policy = HeuristicPolicy()
    groups = _group_examples_by_state(examples)

    model_correct = 0
    heuristic_correct = 0
    random_expected = 0.0
    for group in groups:
        expected = max(group, key=lambda item: item.label)
        actions = [example.action for example in group]
        model_best = max(group, key=lambda item: model.score(item.state, item.action))
        heuristic_best = policy.recommend(expected.state, actions, top_k=1)[0]
        if _same_action(model_best.action, expected.action):
            model_correct += 1
        if _same_action(heuristic_best.action, expected.action):
            heuristic_correct += 1
        random_expected += 1 / max(len(actions), 1)

    state_count = max(len(groups), 1)
    metrics: dict[str, float | str | bool] = {
        "model": str(model_path),
        "states": float(len(groups)),
        "examples": float(len(examples)),
        "model_top_action_accuracy": model_correct / state_count,
        "heuristic_top_action_accuracy": heuristic_correct / state_count,
        "random_expected_top_action_accuracy": random_expected / state_count,
    }
    metrics["model_beats_random"] = (
        metrics["model_top_action_accuracy"] > metrics["random_expected_top_action_accuracy"]
    )
    metrics["model_beats_heuristic"] = (
        metrics["model_top_action_accuracy"] > metrics["heuristic_top_action_accuracy"]
    )
    if report_path:
        report = {
            "snapshots": [str(path) for path in snapshot_paths],
            "metrics": metrics,
        }
        report_out = Path(report_path)
        report_out.parent.mkdir(parents=True, exist_ok=True)
        report_out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return metrics


def generate_target_selection_benchmark(
    base_state_path: str | Path,
    cases: int = 48,
    seed: int = 23,
) -> list[TrainingExample]:
    """Create EDH target-choice cases with several legal targets per state."""

    rng = random.Random(seed)
    base = load_state(base_state_path)
    active = base.active
    removal_card = next(
        (
            card
            for card in active.hand
            if "destroy target permanent" in card.oracle_text.lower()
            or "destroy target creature" in card.oracle_text.lower()
        ),
        None,
    )
    if removal_card is None:
        raise ValueError("Target benchmark needs a removal spell in the active player's hand.")

    examples: list[TrainingExample] = []
    for case_index in range(cases):
        state = deepcopy(base)
        state.turn = 3 + (case_index % 7)
        state.active.available_mana = max(state.active.available_mana, int(removal_card.mana_value))
        _mutate_target_benchmark_state(state, rng)
        actions = _target_benchmark_actions(state, removal_card, rng)
        if len(actions) < 2:
            continue
        state.legal_actions = actions
        expected = max(actions, key=lambda action: _benchmark_target_score(state, action))
        for action in actions:
            examples.append(
                TrainingExample(
                    state=state,
                    action=action,
                    label=1.0 if _same_action(action, expected) else 0.0,
                )
            )

    if not examples:
        raise ValueError("Target benchmark did not produce examples.")
    return examples


def evaluate_target_selection_benchmark(
    model_path: str | Path,
    base_state_path: str | Path,
    report_path: str | Path | None = None,
    cases: int = 48,
    seed: int = 23,
) -> dict[str, float | str | bool]:
    """Evaluate whether the model chooses high-threat targets over weak targets."""

    examples = generate_target_selection_benchmark(base_state_path, cases=cases, seed=seed)
    groups = _group_examples_by_state(examples)
    model = LinearPolicyModel.load(model_path)
    heuristic = HeuristicPolicy()

    model_correct = 0
    heuristic_correct = 0
    basic_correct = 0
    random_expected = 0.0
    for group in groups:
        expected = max(group, key=lambda item: item.label)
        actions = [example.action for example in group]
        model_best = max(group, key=lambda item: model.score(item.state, item.action))
        heuristic_best = heuristic.recommend(expected.state, actions, top_k=1)[0]
        basic_best = max(actions, key=lambda action: _basic_heuristic_score(expected.state, action))
        if _same_action(model_best.action, expected.action):
            model_correct += 1
        if _same_action(heuristic_best.action, expected.action):
            heuristic_correct += 1
        if _same_action(basic_best, expected.action):
            basic_correct += 1
        random_expected += 1 / max(len(actions), 1)

    state_count = max(len(groups), 1)
    metrics: dict[str, float | str | bool] = {
        "model": str(model_path),
        "benchmark": "target_selection",
        "states": float(len(groups)),
        "examples": float(len(examples)),
        "model_top_target_accuracy": model_correct / state_count,
        "heuristic_top_target_accuracy": heuristic_correct / state_count,
        "basic_heuristic_top_target_accuracy": basic_correct / state_count,
        "random_expected_top_target_accuracy": random_expected / state_count,
    }
    metrics["model_beats_random"] = (
        metrics["model_top_target_accuracy"] > metrics["random_expected_top_target_accuracy"]
    )
    metrics["model_beats_basic_heuristic"] = (
        metrics["model_top_target_accuracy"] > metrics["basic_heuristic_top_target_accuracy"]
    )
    if report_path:
        report = {
            "base_state": str(base_state_path),
            "metrics": metrics,
        }
        report_out = Path(report_path)
        report_out.parent.mkdir(parents=True, exist_ok=True)
        report_out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return metrics


def _mutate_state(base: GameState, rng: random.Random) -> GameState:
    state = deepcopy(base)
    state.turn = rng.randint(1, 12)
    state.confidence = rng.uniform(0.75, 1.0)
    active = state.active
    active.life = rng.randint(8, 40)
    active.available_mana = rng.randint(1, 10)
    active.lands_played_this_turn = rng.choice([0, 1])
    active.hand = rng.sample(CARD_TEMPLATES, k=rng.randint(3, min(6, len(CARD_TEMPLATES))))
    for player in state.opponents:
        player.life = rng.randint(6, 40)
    return state


def _mutate_target_benchmark_state(state: GameState, rng: random.Random) -> None:
    for player in state.players:
        player.life = rng.randint(16, 40)
        for permanent in player.battlefield:
            if permanent.card.is_creature:
                permanent.power = rng.randint(max(permanent.power or 1, 1), max(permanent.power or 1, 1) + 2)
                permanent.toughness = rng.randint(
                    max(permanent.toughness or 1, 1),
                    max(permanent.toughness or 1, 1) + 2,
                )
    for opponent in state.opponents:
        if opponent.commander and not any(
            permanent.card.name == opponent.commander.name for permanent in opponent.battlefield
        ):
            continue


def _target_benchmark_actions(
    state: GameState,
    removal_card: CardRef,
    rng: random.Random,
) -> list[LegalAction]:
    actions: list[LegalAction] = []
    for player in state.players:
        for permanent in player.battlefield:
            actions.append(
                LegalAction(
                    kind="cast_spell",
                    text=f"Cast {removal_card.name} targeting {permanent.card.name}",
                    card=removal_card,
                    target_player=player.name,
                    target_card=permanent.card.name,
                    mana_cost=removal_card.mana_value,
                    metadata={"source": "target_selection_benchmark"},
                )
            )
    rng.shuffle(actions)
    return actions


def _benchmark_target_score(state: GameState, action: LegalAction) -> float:
    owner, permanent = _find_public_permanent(state, action.target_player, action.target_card)
    if not owner or not permanent:
        return -100.0
    if owner.name == state.active.name:
        return -50.0 + _permanent_priority(owner, permanent)
    return _permanent_priority(owner, permanent)


def _basic_heuristic_score(state: GameState, action: LegalAction) -> float:
    score = 0.0
    if action.kind == "play_land":
        score += 30
    if action.kind == "cast_spell":
        score += 20 + 25 * action.mana_cost / max(state.active.available_mana, 1)
        card_text = (action.card.oracle_text if action.card else "").lower()
        if any(hint in card_text for hint in REMOVAL_HINTS):
            score += 22
        if any(hint in card_text for hint in RAMP_HINTS):
            score += 18
        if any(hint in card_text for hint in DRAW_HINTS):
            score += 16
    if action.kind == "attack":
        score += 15
    if action.kind == "pass":
        score += 1
    return score


def _find_public_permanent(
    state: GameState,
    owner_name: str | None,
    card_name: str | None,
) -> tuple[Any | None, Any | None]:
    if not card_name:
        return None, None
    players = state.players
    if owner_name:
        players = [player for player in state.players if player.name == owner_name]
    for player in players:
        for permanent in player.battlefield:
            if permanent.card.name == card_name:
                return player, permanent
    return None, None


def _permanent_priority(owner: Any, permanent: Any) -> float:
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
    return max(score, 0.0)


def _make_actions(state: GameState, rng: random.Random) -> list[LegalAction]:
    active = state.active
    actions: list[LegalAction] = []

    if active.lands_played_this_turn == 0:
        for card in active.hand:
            if card.is_land:
                actions.append(LegalAction(kind="play_land", text=f"Play {card.name}", card=card))

    for card in active.hand:
        if card.is_land or card.mana_value > active.available_mana:
            continue
        if "destroy" in card.oracle_text.lower() and state.opponents:
            target_actions = []
            for target in [*state.opponents, active]:
                for permanent in target.battlefield:
                    target_actions.append(
                        LegalAction(
                            kind="cast_spell",
                            text=f"Cast {card.name} targeting {permanent.card.name}",
                            card=card,
                            target_player=target.name,
                            target_card=permanent.card.name,
                            mana_cost=card.mana_value,
                        )
                    )
            rng.shuffle(target_actions)
            actions.extend(target_actions)
            if not target_actions:
                target = rng.choice(state.opponents)
                actions.append(
                    LegalAction(
                        kind="cast_spell",
                        text=f"Cast {card.name} targeting {target.name}",
                        card=card,
                        target_player=target.name,
                        mana_cost=card.mana_value,
                    )
                )
        else:
            actions.append(
                LegalAction(
                    kind="cast_spell",
                    text=f"Cast {card.name}",
                    card=card,
                    mana_cost=card.mana_value,
                )
            )

    for opponent in state.opponents:
        actions.append(
            LegalAction(
                kind="attack",
                text=f"Attack {opponent.name}",
                target_player=opponent.name,
            )
        )

    actions.append(LegalAction(kind="pass", text="Pass the turn"))
    return actions


def _load_snapshot_rows(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def _group_examples_by_state(examples: list[TrainingExample]) -> list[list[TrainingExample]]:
    grouped: dict[int, list[TrainingExample]] = {}
    for example in examples:
        grouped.setdefault(id(example.state), []).append(example)
    return list(grouped.values())


def _dedupe_actions(actions: list[LegalAction]) -> list[LegalAction]:
    deduped: dict[tuple[str, str, str, str], LegalAction] = {}
    for action in actions:
        deduped.setdefault(_action_key(action), action)
    return list(deduped.values())


def _same_action(left: LegalAction, right: LegalAction) -> bool:
    return _action_key(left) == _action_key(right)


def _action_key(action: LegalAction) -> tuple[str, str, str, str]:
    return (
        action.kind,
        action.text,
        action.card.name if action.card else "",
        action.target_card or action.target_player or "",
    )
