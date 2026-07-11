from pathlib import Path
import json
import tempfile
import unittest

from mtg_ai.coach import load_state
from mtg_ai.forge_snapshots import (
    forge_log_to_state_snapshots,
    write_first_forge_state_json,
    write_forge_state_snapshots_jsonl,
)


class ForgeSnapshotTests(unittest.TestCase):
    def test_forge_log_to_state_snapshots(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "forge.log"
            log.write_text(
                "Turn: Turn 1 (Ai(1)-Deck A)\n"
                "Phase: Ai(1)-Deck A's Main phase, precombat\n"
                "Land: Ai(1)-Deck A played Command Tower (1)\n"
                "Add To Stack: Ai(1)-Deck A cast Sol Ring\n"
                "Resolve Stack: Sol Ring\n"
                "Turn: Turn 2 (Ai(2)-Deck B)\n"
                "Phase: Ai(2)-Deck B's Main phase, precombat\n"
                "Add To Stack: Ai(2)-Deck B cast Llanowar Elves\n"
                "Resolve Stack: Llanowar Elves - Creature 1 / 1\n",
                encoding="utf-8",
            )
            snapshots = forge_log_to_state_snapshots(log)
        self.assertGreaterEqual(len(snapshots), 3)
        first = snapshots[0]["state"]
        self.assertEqual(first["active_player"], "Ai(1)-Deck A")
        self.assertEqual(first["legal_actions"][0]["kind"], "play_land")

    def test_write_and_extract_state(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            log = tmp_path / "forge.log"
            snapshots_path = tmp_path / "snapshots.jsonl"
            state_path = tmp_path / "state.json"
            log.write_text(
                "Turn: Turn 1 (Ai(1)-Deck A)\n"
                "Phase: Ai(1)-Deck A's Main phase, precombat\n"
                "Add To Stack: Ai(1)-Deck A cast Sol Ring\n",
                encoding="utf-8",
            )
            write_forge_state_snapshots_jsonl(log, snapshots_path)
            write_first_forge_state_json(snapshots_path, state_path)
            state = load_state(state_path)
        self.assertEqual(state.active_player, "Ai(1)-Deck A")
        self.assertEqual(state.legal_actions[0].text, "Cast Sol Ring")

    def test_snapshot_jsonl_shape(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            log = tmp_path / "forge.log"
            out = tmp_path / "snapshots.jsonl"
            log.write_text(
                "Turn: Turn 1 (Ai(1)-Deck A)\n"
                "Phase: Ai(1)-Deck A's Main phase, precombat\n"
                "Land: Ai(1)-Deck A played Island (2)\n",
                encoding="utf-8",
            )
            write_forge_state_snapshots_jsonl(log, out)
            row = json.loads(out.read_text(encoding="utf-8").splitlines()[0])
        self.assertIn("expected_action", row)
        self.assertIn("state", row)


if __name__ == "__main__":
    unittest.main()
