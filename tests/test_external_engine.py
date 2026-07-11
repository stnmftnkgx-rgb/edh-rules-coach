import json
from pathlib import Path
import sys
import tempfile
import unittest

from mtg_ai.coach import load_state
from mtg_ai.external_engine import ExternalJsonRulesEngine


class ExternalEngineTests(unittest.TestCase):
    def test_external_json_engine_contract(self):
        root = Path(__file__).resolve().parents[1]
        state = load_state(root / "data" / "sample_state.json")
        with tempfile.TemporaryDirectory() as tmp:
            wrapper = Path(tmp) / "wrapper.py"
            wrapper.write_text(
                "import json, sys\n"
                "state=json.load(open(sys.argv[1], encoding='utf-8'))\n"
                "print(json.dumps(state['legal_actions'][:1], ensure_ascii=False))\n",
                encoding="utf-8",
            )
            engine = ExternalJsonRulesEngine([sys.executable, str(wrapper)])
            actions = engine.legal_actions(state)
        self.assertEqual(len(actions), 1)
        self.assertEqual(actions[0].text, "Play Forest")


if __name__ == "__main__":
    unittest.main()

