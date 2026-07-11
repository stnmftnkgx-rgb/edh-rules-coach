from pathlib import Path
import json
import tempfile
import unittest

from mtg_ai.coach import Coach, load_state
from mtg_ai.core import GameState, LegalAction
from mtg_ai.features import FEATURE_NAMES, feature_vector
from mtg_ai.learned_policy import LearnedPolicy, LinearPolicyModel
from mtg_ai.policy_training import (
    evaluate_policy_on_forge_snapshots,
    evaluate_target_selection_benchmark,
    generate_target_selection_benchmark,
    generate_forge_snapshot_examples,
    generate_heuristic_examples,
    train_linear_policy,
    train_policy_from_forge_snapshots,
)


class FeatureAndModelTests(unittest.TestCase):
    def test_feature_vector_matches_schema(self):
        root = Path(__file__).resolve().parents[1]
        state = load_state(root / "data" / "sample_state.json")
        vector = feature_vector(state, state.legal_actions[0])
        self.assertEqual(len(vector), len(FEATURE_NAMES))
        self.assertTrue(all(isinstance(value, float) for value in vector))

    def test_target_features_capture_commander_threat_and_own_target(self):
        root = Path(__file__).resolve().parents[1]
        state = load_state(root / "data" / "sample_state.json")
        beast_within = next(card for card in state.active.hand if card.name == "Beast Within")
        krenko_action = LegalAction(
            kind="cast_spell",
            text="Cast Beast Within targeting Krenko, Mob Boss",
            card=beast_within,
            target_player="Opponent C",
            target_card="Krenko, Mob Boss",
            mana_cost=3,
        )
        own_action = LegalAction(
            kind="cast_spell",
            text="Cast Beast Within targeting Llanowar Elves",
            card=beast_within,
            target_player="You",
            target_card="Llanowar Elves",
            mana_cost=3,
        )
        krenko_features = dict(zip(FEATURE_NAMES, feature_vector(state, krenko_action), strict=True))
        own_features = dict(zip(FEATURE_NAMES, feature_vector(state, own_action), strict=True))
        self.assertEqual(krenko_features["target_is_opponent_permanent"], 1.0)
        self.assertEqual(krenko_features["target_is_commander"], 1.0)
        self.assertGreater(krenko_features["target_permanent_priority_norm"], 0.5)
        self.assertEqual(own_features["target_is_own_permanent"], 1.0)
        self.assertLess(own_features["target_permanent_priority_norm"], krenko_features["target_permanent_priority_norm"])

    def test_train_save_load_and_recommend(self):
        root = Path(__file__).resolve().parents[1]
        state_path = root / "data" / "sample_state.json"
        examples = generate_heuristic_examples(state_path, count=80, seed=3)
        model, metrics = train_linear_policy(examples, epochs=6, learning_rate=0.05)
        self.assertGreater(metrics["examples"], 0)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.json"
            model.save(path)
            loaded = LinearPolicyModel.load(path)
        state = load_state(state_path)
        recs = Coach(policy=LearnedPolicy(loaded)).recommend(state, top_k=3)
        self.assertEqual(len(recs), 3)
        self.assertIn(recs[0].action.text, {action.text for action in state.legal_actions})

    def test_target_selection_benchmark_writes_baseline_metrics(self):
        root = Path(__file__).resolve().parents[1]
        state_path = root / "data" / "sample_state.json"
        examples = generate_heuristic_examples(state_path, count=120, seed=5)
        model, _ = train_linear_policy(examples, epochs=8, learning_rate=0.05)
        benchmark_examples = generate_target_selection_benchmark(state_path, cases=8, seed=7)
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            model_path = tmp_path / "model.json"
            report_path = tmp_path / "target_eval.json"
            model.save(model_path)
            metrics = evaluate_target_selection_benchmark(
                model_path,
                state_path,
                report_path,
                cases=8,
                seed=7,
            )
            report_exists = report_path.exists()
        self.assertGreater(len(benchmark_examples), 0)
        self.assertEqual(metrics["benchmark"], "target_selection")
        self.assertIn("basic_heuristic_top_target_accuracy", metrics)
        self.assertIn("random_expected_top_target_accuracy", metrics)
        self.assertTrue(report_exists)

    def test_train_from_forge_state_snapshots(self):
        state = {
            "turn": 1,
            "active_player": "Ai(1)-Deck A",
            "phase": "Main phase, precombat",
            "source": "test",
            "confidence": 0.7,
            "notes": [],
            "players": [
                {
                    "name": "Ai(1)-Deck A",
                    "life": 40,
                    "commander": None,
                    "hand": [],
                    "battlefield": [],
                    "graveyard": [],
                    "available_mana": 1,
                    "lands_played_this_turn": 0,
                    "known_deck": False,
                },
                {
                    "name": "Ai(2)-Deck B",
                    "life": 40,
                    "commander": None,
                    "hand": [],
                    "battlefield": [],
                    "graveyard": [],
                    "available_mana": 1,
                    "lands_played_this_turn": 0,
                    "known_deck": False,
                },
            ],
            "visible_stack": [],
            "legal_actions": [
                {
                    "kind": "cast_spell",
                    "text": "Cast Sol Ring",
                    "card": {
                        "name": "Sol Ring",
                        "mana_value": 1,
                        "types": ["Artifact"],
                        "colors": [],
                        "oracle_text": "{T}: Add {C}{C}.",
                    },
                    "target_player": None,
                    "target_card": None,
                    "mana_cost": 1,
                    "metadata": {"source": "forge_log"},
                },
                {
                    "kind": "pass",
                    "text": "Pass the turn",
                    "card": None,
                    "target_player": None,
                    "target_card": None,
                    "mana_cost": 0,
                    "metadata": {"source": "forge_log"},
                },
            ],
        }
        row = {"expected_action": state["legal_actions"][0], "state": state}
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            snapshots = tmp_path / "snapshots.jsonl"
            model_path = tmp_path / "forge_state_policy.json"
            report_path = tmp_path / "report.json"
            snapshots.write_text(json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8")
            examples = generate_forge_snapshot_examples(snapshots)
            metrics = train_policy_from_forge_snapshots(
                snapshots,
                model_path,
                report_path,
                epochs=10,
                learning_rate=0.05,
            )
            eval_report = tmp_path / "eval.json"
            eval_metrics = evaluate_policy_on_forge_snapshots(
                snapshots,
                model_path,
                eval_report,
            )
            eval_report_exists = eval_report.exists()
            loaded = LinearPolicyModel.load(model_path)
        self.assertEqual(len(examples), 2)
        self.assertEqual(metrics["examples"], 2.0)
        self.assertEqual(eval_metrics["states"], 1.0)
        self.assertIn("heuristic_top_action_accuracy", eval_metrics)
        self.assertIn("random_expected_top_action_accuracy", eval_metrics)
        self.assertTrue(eval_report_exists)
        game_state = GameState.from_dict(state)
        recs = Coach(policy=LearnedPolicy(loaded)).recommend(game_state, top_k=2)
        self.assertEqual(recs[0].action.text, "Cast Sol Ring")


if __name__ == "__main__":
    unittest.main()
