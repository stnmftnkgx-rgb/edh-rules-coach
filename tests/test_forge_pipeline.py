from pathlib import Path
import tempfile
import unittest

from mtg_ai.forge_pipeline import (
    ForgeTrainingPipelineConfig,
    plan_forge_matchups,
    run_forge_training_pipeline,
)


class ForgeTrainingPipelineTests(unittest.TestCase):
    def test_plan_matchups_uses_pair_combinations(self):
        with tempfile.TemporaryDirectory() as tmp:
            deck_dir = Path(tmp)
            for name in ("a.dck", "b.dck", "c.dck"):
                (deck_dir / name).write_text("[metadata]\nName=test\n", encoding="utf-8")
            matchups = plan_forge_matchups(deck_dir)
        self.assertEqual(len(matchups), 3)

    def test_dry_run_writes_manifest_without_running_forge(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            deck_dir = root / "decks"
            out_dir = root / "out"
            deck_dir.mkdir()
            for name in ("a.dck", "b.dck", "c.dck"):
                (deck_dir / name).write_text("[metadata]\nName=test\n", encoding="utf-8")
            report = run_forge_training_pipeline(
                ForgeTrainingPipelineConfig(
                    deck_dir=deck_dir,
                    out_dir=out_dir,
                    db_path=root / "missing-db.json",
                    games_per_matchup=2,
                    max_matchups=2,
                    dry_run=True,
                )
            )
            manifest = Path(report["manifest"])
            manifest_exists = manifest.exists()
        self.assertTrue(manifest_exists)
        self.assertEqual(report["matchup_count"], 2)
        self.assertEqual(report["planned_games"], 4)
        self.assertTrue(report["dry_run"])

    def test_reuse_existing_log_records_artifact_counts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            deck_dir = root / "decks"
            out_dir = root / "out"
            deck_dir.mkdir()
            for name in ("a.dck", "b.dck"):
                (deck_dir / name).write_text("[metadata]\nName=test\n", encoding="utf-8")
            (root / "db.json").write_text("{}", encoding="utf-8")
            out_dir.mkdir()
            (out_dir / "game_001.log").write_text(
                "\n".join(
                    [
                        "Turn: Turn 1 (Ai(1)-Deck A)",
                        "Phase: Ai(1)-Deck A's Main phase, precombat",
                        "Land: Ai(1)-Deck A played Command Tower",
                        "Game Outcome: Ai(1)-Deck A has won",
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            report = run_forge_training_pipeline(
                ForgeTrainingPipelineConfig(
                    deck_dir=deck_dir,
                    out_dir=out_dir,
                    db_path=root / "db.json",
                    max_matchups=1,
                    reuse_existing_logs=True,
                    prior_model=out_dir / "prior.json",
                    prior_report=out_dir / "prior_report.json",
                    state_model=out_dir / "state.json",
                    state_report=out_dir / "state_report.json",
                    eval_report=out_dir / "eval_report.json",
                )
            )
            totals = report["artifact_totals"]
        self.assertEqual(totals["training_rows"], 1)
        self.assertEqual(totals["state_snapshots"], 1)
        self.assertTrue(report["simulation_results"][0]["reused_existing_log"])

    def test_empty_reused_log_fails_before_training(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            deck_dir = root / "decks"
            out_dir = root / "out"
            deck_dir.mkdir()
            for name in ("a.dck", "b.dck"):
                (deck_dir / name).write_text("[metadata]\nName=test\n", encoding="utf-8")
            (root / "db.json").write_text("{}", encoding="utf-8")
            out_dir.mkdir()
            (out_dir / "game_001.log").write_text("", encoding="utf-8")
            with self.assertRaises(ValueError):
                run_forge_training_pipeline(
                    ForgeTrainingPipelineConfig(
                        deck_dir=deck_dir,
                        out_dir=out_dir,
                        db_path=root / "db.json",
                        max_matchups=1,
                        reuse_existing_logs=True,
                    )
                )


if __name__ == "__main__":
    unittest.main()
