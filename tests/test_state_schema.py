from __future__ import annotations

from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import tempfile
import unittest

from mtg_ai.__main__ import main
from mtg_ai.state_schema import validate_game_state_file, validate_game_state_payload


class StateSchemaTests(unittest.TestCase):
    def test_tracked_state_examples_validate(self):
        root = Path(__file__).resolve().parents[1]
        for name in ("sample_state.json", "forge_probe_state.json", "uncertain_tts_state.json"):
            with self.subTest(name=name):
                result = validate_game_state_file(root / "data" / name)
                self.assertTrue(result.valid, result.errors)

    def test_missing_players_reports_required_field(self):
        issues = validate_game_state_payload(
            {"turn": 1, "active_player": "You", "phase": "main"}
        )
        self.assertTrue(issues)
        self.assertEqual(issues[0].path, "$")
        self.assertEqual(issues[0].validator, "required")
        self.assertIn("players", issues[0].message)

    def test_nested_type_error_has_json_pointer(self):
        issues = validate_game_state_payload(
            {
                "turn": 1,
                "active_player": "You",
                "phase": "main",
                "players": [{"name": "You", "life": "forty"}],
            }
        )
        self.assertEqual(issues[0].path, "/players/0/life")
        self.assertEqual(issues[0].validator, "type")

    def test_active_player_must_exist_in_players(self):
        issues = validate_game_state_payload(
            {
                "turn": 1,
                "active_player": "Missing Player",
                "phase": "main",
                "players": [{"name": "You"}],
            }
        )
        self.assertEqual(issues[0].path, "/active_player")
        self.assertEqual(issues[0].validator, "active_player")

    def test_missing_file_reports_io_error(self):
        result = validate_game_state_file("definitely-missing-state.json")
        self.assertFalse(result.valid)
        self.assertEqual(result.errors[0].validator, "io")

    def test_invalid_json_reports_line_and_column(self):
        with tempfile.TemporaryDirectory() as tmp:
            state = Path(tmp) / "broken.json"
            state.write_text('{"turn": 1,', encoding="utf-8")
            result = validate_game_state_file(state)
        self.assertFalse(result.valid)
        self.assertEqual(result.errors[0].validator, "json")
        self.assertIn("line 1", result.errors[0].message)

    def test_cli_json_output_and_exit_status(self):
        with tempfile.TemporaryDirectory() as tmp:
            state = Path(tmp) / "invalid.json"
            state.write_text(
                json.dumps(
                    {
                        "turn": 1,
                        "active_player": "You",
                        "phase": "main",
                        "players": "not-an-array",
                    }
                ),
                encoding="utf-8",
            )
            output = StringIO()
            with redirect_stdout(output):
                status = main(["validate-state", "--state", str(state), "--json"])
        payload = json.loads(output.getvalue())
        self.assertEqual(status, 1)
        self.assertFalse(payload["valid"])
        self.assertEqual(payload["errors"][0]["path"], "/players")


if __name__ == "__main__":
    unittest.main()
