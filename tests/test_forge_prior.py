from pathlib import Path
import json
import tempfile
import unittest

from mtg_ai.card_db import CardDatabase
from mtg_ai.coach import Coach, load_state
from mtg_ai.forge_prior import (
    FORGE_PRIOR_FEATURE_NAMES,
    ForgePriorModel,
    ForgePriorPolicy,
    row_feature_vector,
    train_forge_prior_file,
    train_forge_prior_from_rows,
)


class ForgePriorTests(unittest.TestCase):
    def test_train_save_load_and_recommend(self):
        rows = [
            {
                "turn": 1,
                "phase": "Main phase, precombat",
                "action_kind": "cast_spell",
                "card": "Sol Ring",
                "reward": 1.0,
            },
            {
                "turn": 2,
                "phase": "Main phase, postcombat",
                "action_kind": "cast_spell",
                "card": "Expensive Spell",
                "reward": 0.0,
            },
        ]
        model, metrics = train_forge_prior_from_rows(rows, epochs=4, learning_rate=0.05)
        self.assertEqual(model.feature_names, FORGE_PRIOR_FEATURE_NAMES)
        self.assertEqual(metrics["rows"], 2.0)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "prior.json"
            model.save(path)
            loaded = ForgePriorModel.load(path)
        root = Path(__file__).resolve().parents[1]
        state = load_state(root / "data" / "sample_state.json")
        recs = Coach(policy=ForgePriorPolicy(loaded)).recommend(state, top_k=2)
        self.assertEqual(len(recs), 2)

    def test_row_features_use_card_db_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "db.json"
            db_path.write_text(
                json.dumps(
                    {
                        "sol ring": {
                            "name": "Sol Ring",
                            "mana_value": 1,
                            "types": ["Artifact"],
                            "oracle_text": "{T}: Add {C}{C}.",
                        }
                    }
                ),
                encoding="utf-8",
            )
            db = CardDatabase.load(db_path)
            vector = row_feature_vector(
                {
                    "turn": 1,
                    "phase": "Main phase, precombat",
                    "action_kind": "cast_spell",
                    "card": "Sol Ring",
                },
                db,
            )
        artifact_index = FORGE_PRIOR_FEATURE_NAMES.index("card_is_artifact")
        self.assertEqual(vector[artifact_index], 1.0)

    def test_train_file_writes_model_and_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            rows_path = tmp_path / "rows.jsonl"
            rows_path.write_text(
                json.dumps(
                    {
                        "turn": 1,
                        "phase": "Main phase, precombat",
                        "action_kind": "play_land",
                        "card": "Command Tower",
                        "reward": 1.0,
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            metrics = train_forge_prior_file(
                [rows_path],
                tmp_path / "model.json",
                tmp_path / "report.json",
                db_path=None,
                epochs=2,
            )
            self.assertEqual(metrics["rows"], 1.0)
            self.assertTrue((tmp_path / "model.json").exists())
            self.assertTrue((tmp_path / "report.json").exists())


if __name__ == "__main__":
    unittest.main()
