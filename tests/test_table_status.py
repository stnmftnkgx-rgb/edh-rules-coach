from pathlib import Path
import json
import tempfile
import unittest

from mtg_ai.table_status import (
    load_table_status,
    resolve_table_status_values,
    write_table_status_template,
)


class TableStatusTests(unittest.TestCase):
    def test_write_and_resolve_table_status_template(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "table_status.json"
            write_table_status_template(
                out,
                turn=7,
                phase="opponent_main",
                life=33,
                available_mana=2,
                commander_casts=1,
                opponent_c_life=18,
            )

            payload = load_table_status(out)
            values = resolve_table_status_values(out)

        self.assertEqual(payload["source"], "mtg_ai_table_status")
        self.assertEqual(values.turn, 7)
        self.assertEqual(values.phase, "opponent_main")
        self.assertEqual(values.life, 33)
        self.assertEqual(values.available_mana, 2)
        self.assertEqual(values.commander_casts, 1)
        self.assertEqual(values.opponent_c_life, 18)

    def test_resolve_accepts_flat_opponent_life_and_cli_overrides(self):
        with tempfile.TemporaryDirectory() as tmp:
            status = Path(tmp) / "table_status.json"
            status.write_text(
                json.dumps(
                    {
                        "turn": 4,
                        "available_mana": 5,
                        "commanderCastCount": 2,
                        "opponent_a_life": 31,
                        "opponent_b_life": 22,
                        "opponent_c_life": 11,
                    }
                ),
                encoding="utf-8",
            )

            values = resolve_table_status_values(
                status,
                available_mana=1,
                commander_casts=3,
                opponent_b_life=19,
            )

        self.assertEqual(values.turn, 4)
        self.assertEqual(values.available_mana, 1)
        self.assertEqual(values.commander_casts, 3)
        self.assertEqual(values.opponent_a_life, 31)
        self.assertEqual(values.opponent_b_life, 19)
        self.assertEqual(values.opponent_c_life, 11)


if __name__ == "__main__":
    unittest.main()
