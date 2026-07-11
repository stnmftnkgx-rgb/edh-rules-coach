from pathlib import Path
import json
import tempfile
import unittest

from mtg_ai.personal_pipeline import (
    PersonalTrainingPipelineConfig,
    run_personal_training_pipeline,
)


def _write_manifest(root: Path, ready: bool = True) -> Path:
    deck_dir = root / "decks"
    deck_dir.mkdir()
    personal = deck_dir / "personal.dck"
    personal.write_text("[metadata]\nName=personal\n[Main]\n1 Forest\n", encoding="utf-8")
    opponents = []
    for index in range(3):
        opponent = deck_dir / f"opponent_{index + 1}.dck"
        opponent.write_text("[metadata]\nName=opponent\n[Main]\n1 Forest\n", encoding="utf-8")
        opponents.append(opponent)
    manifest = {
        "deck": {"name": "personal", "source": "personal.txt", "known_deck": True},
        "forge_deck": str(personal),
        "opponent_model": {
            "known_deck": False,
            "forge_decks": [str(path) for path in opponents],
        },
        "ready_for_training": ready,
        "blocking_issues": [] if ready else ["牌表不是 100 张 EDH/Commander 构筑。"],
    }
    manifest_path = root / "personal_manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    return manifest_path


class PersonalTrainingPipelineTests(unittest.TestCase):
    def test_dry_run_writes_plan_without_running_forge(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest_path = _write_manifest(root)
            report = run_personal_training_pipeline(
                PersonalTrainingPipelineConfig(
                    manifest_path=manifest_path,
                    out_dir=root / "out",
                    db_path=root / "missing_db.json",
                    games=3,
                    dry_run=True,
                )
            )
            manifest_exists = Path(report["manifest"]).exists()

        self.assertTrue(manifest_exists)
        self.assertTrue(report["dry_run"])
        self.assertEqual(report["planned_games"], 3)
        self.assertEqual(len(report["forge_decks"]), 4)

    def test_actual_run_blocks_not_ready_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest_path = _write_manifest(root, ready=False)
            with self.assertRaises(ValueError):
                run_personal_training_pipeline(
                    PersonalTrainingPipelineConfig(
                        manifest_path=manifest_path,
                        out_dir=root / "out",
                        db_path=root / "db.json",
                    )
                )

    def test_reuse_existing_log_trains_personal_models(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest_path = _write_manifest(root)
            (root / "db.json").write_text("{}", encoding="utf-8")
            out_dir = root / "out"
            out_dir.mkdir()
            (out_dir / "personal_personal_training.log").write_text(
                "\n".join(
                    [
                        "Turn: Turn 1 (Ai(1)-Personal)",
                        "Phase: Ai(1)-Personal's Main phase, precombat",
                        "Land: Ai(1)-Personal played Forest",
                        "Add To Stack: Ai(1)-Personal cast Sol Ring",
                        "Resolve Stack: Sol Ring",
                        "Game Outcome: Ai(1)-Personal has won because all opponents have lost",
                    ]
                )
                + "\n",
                encoding="utf-8",
            )

            report = run_personal_training_pipeline(
                PersonalTrainingPipelineConfig(
                    manifest_path=manifest_path,
                    out_dir=out_dir,
                    db_path=root / "db.json",
                    reuse_existing_log=True,
                )
            )

        self.assertFalse(report["dry_run"])
        self.assertTrue(report["simulation_result"]["reused_existing_log"])
        self.assertEqual(report["artifact_summary"]["training_rows"], 2)
        self.assertEqual(report["artifact_summary"]["state_snapshots"], 2)
        self.assertIn("state_metrics", report)
        self.assertIn("eval_metrics", report)


if __name__ == "__main__":
    unittest.main()
