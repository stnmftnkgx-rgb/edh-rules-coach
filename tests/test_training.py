from pathlib import Path
import json
import unittest

from mtg_ai.training import run_builtin_smoke


class TrainingTests(unittest.TestCase):
    def test_smoke_runner_writes_logs(self):
        root = Path(__file__).resolve().parents[1]
        out = root / "runs" / "test_smoke.jsonl"
        rates = run_builtin_smoke(root / "data" / "decks" / "builtin", 4, out)
        self.assertEqual(len(rates), 4)
        lines = out.read_text(encoding="utf-8").splitlines()
        self.assertEqual(len(lines), 4)
        first = json.loads(lines[0])
        self.assertIn("winner", first)


if __name__ == "__main__":
    unittest.main()

