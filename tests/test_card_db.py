from pathlib import Path
import json
import tempfile
import unittest

from mtg_ai.card_db import CardDatabase, enrich_state_file, validate_deck_file
from mtg_ai.coach import load_state
from mtg_ai.data_sources import build_name_index


class CardDatabaseTests(unittest.TestCase):
    def test_build_index_validates_and_enriches(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            cards_json = tmp_path / "cards.json"
            index_json = tmp_path / "index.json"
            deck_txt = tmp_path / "deck.txt"
            out_state = tmp_path / "state.enriched.json"
            root = Path(__file__).resolve().parents[1]

            cards_json.write_text(
                json.dumps(
                    [
                        {
                            "name": "Cultivate",
                            "cmc": 3,
                            "type_line": "Sorcery",
                            "colors": ["G"],
                            "color_identity": ["G"],
                            "oracle_text": "Search your library for up to two basic land cards.",
                            "legalities": {"commander": "legal"},
                            "layout": "normal",
                        },
                        {
                            "name": "Fire // Ice",
                            "cmc": 2,
                            "type_line": "Instant",
                            "colors": ["U", "R"],
                            "color_identity": ["U", "R"],
                            "oracle_text": "",
                            "legalities": {"commander": "legal"},
                            "layout": "split",
                            "card_faces": [
                                {
                                    "name": "Fire",
                                    "type_line": "Instant",
                                    "colors": ["R"],
                                    "oracle_text": "Fire deals 2 damage divided as you choose.",
                                },
                                {
                                    "name": "Ice",
                                    "type_line": "Instant",
                                    "colors": ["U"],
                                    "oracle_text": "Tap target permanent. Draw a card.",
                                },
                            ],
                        },
                    ]
                ),
                encoding="utf-8",
            )
            deck_txt.write_text(
                "Commander\n1 Cultivate\n\nDeck\n1 Fire\n1 Missing Card\n",
                encoding="utf-8",
            )
            build_name_index(cards_json, index_json)
            db = CardDatabase.load(index_json)

            self.assertEqual(db.lookup("fire").parent_name, "Fire // Ice")
            self.assertEqual(db.lookup("Fire").color_identity, ["U", "R"])
            self.assertIn("Cultivate", db.suggest_names("Cultivte", limit=2))
            result = validate_deck_file(deck_txt, index_json)
            self.assertEqual(result.missing, ["Missing Card"])

            enrich_state_file(root / "data" / "sample_state.json", index_json, out_state)
            enriched = load_state(out_state)
            cultivate = next(card for card in enriched.active.hand if card.name == "Cultivate")
            self.assertIn("Search your library", cultivate.oracle_text)


if __name__ == "__main__":
    unittest.main()
