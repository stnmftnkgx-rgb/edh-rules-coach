from pathlib import Path
import tempfile
import unittest

from mtg_ai.decklist import parse_decklist_text
from mtg_ai.forge_adapter import (
    ForgeRuntime,
    export_deck_to_forge,
    parse_forge_log,
    safe_filename,
    summarize_forge_sim_output,
    write_forge_status,
)
from mtg_ai.forge_training_data import forge_log_to_training_rows


class ForgeAdapterTests(unittest.TestCase):
    def test_export_deck_to_forge_dck(self):
        deck = parse_decklist_text(
            """
            Commander
            1 Aesi, Tyrant of Gyre Strait

            Deck
            1 Sol Ring
            2 Forest
            """,
            name="simic seed",
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = export_deck_to_forge(deck, tmp)
            text = path.read_text(encoding="utf-8")
        self.assertIn("[Commander]", text)
        self.assertIn("1 Aesi, Tyrant of Gyre Strait", text)
        self.assertIn("[Main]", text)
        self.assertIn("2 Forest", text)

    def test_runtime_status_and_report_shape(self):
        with tempfile.TemporaryDirectory() as tmp:
            fake_home = Path(tmp) / "forge"
            fake_home.mkdir()
            (fake_home / "forge-gui-desktop-2.0.12-jar-with-dependencies.jar").write_text(
                "fake", encoding="utf-8"
            )
            runtime = ForgeRuntime.discover(fake_home)
            self.assertTrue(runtime.exists)
            report = write_forge_status(Path(tmp) / "status.json", forge_home=fake_home)
            self.assertTrue(report.exists())

    def test_summary_extracts_result_lines(self):
        summary = summarize_forge_sim_output(
            "Game 1 started\nPlayer A won!\nnoise\nMatch result: 1-0\n"
        )
        self.assertGreaterEqual(len(summary["result_lines"]), 2)

    def test_parse_forge_log_events(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "forge.log"
            log.write_text(
                "Turn: Turn 1 (Ai(1)-Deck A)\n"
                "Phase: Ai(1)-Deck A's Main phase, precombat\n"
                "Land: Ai(1)-Deck A played Command Tower (1)\n"
                "Add To Stack: Ai(1)-Deck A cast Sol Ring\n"
                "Resolve Stack: Sol Ring\n"
                "Game Outcome: Ai(1)-Deck A has won because all opponents have lost\n",
                encoding="utf-8",
            )
            events = parse_forge_log(log)
        kinds = [event["kind"] for event in events]
        self.assertIn("play_land", kinds)
        self.assertIn("cast_spell", kinds)
        self.assertIn("game_outcome", kinds)

    def test_forge_log_to_training_rows_rewards_winner(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "forge.log"
            log.write_text(
                "Turn: Turn 1 (Ai(1)-Deck A)\n"
                "Phase: Ai(1)-Deck A's Main phase, precombat\n"
                "Add To Stack: Ai(1)-Deck A cast Sol Ring\n"
                "Turn: Turn 2 (Ai(2)-Deck B)\n"
                "Phase: Ai(2)-Deck B's Main phase, precombat\n"
                "Add To Stack: Ai(2)-Deck B cast Cultivate\n"
                "Game Outcome: Ai(2)-Deck B has won because all opponents have lost\n",
                encoding="utf-8",
            )
            rows = forge_log_to_training_rows(log)
        self.assertEqual(len(rows), 2)
        rewards = {row["player"]: row["reward"] for row in rows}
        self.assertEqual(rewards["Ai(2)-Deck B"], 1.0)
        self.assertEqual(rewards["Ai(1)-Deck A"], 0.0)

    def test_safe_filename(self):
        self.assertEqual(safe_filename("A/B:C"), "A_B_C")


if __name__ == "__main__":
    unittest.main()
