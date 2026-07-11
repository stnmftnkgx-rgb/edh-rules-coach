from pathlib import Path
import unittest

from mtg_ai.decklist import load_deck_folder, parse_decklist_text
from mtg_ai.data_sources import _extract_types


class DecklistTests(unittest.TestCase):
    def test_parse_commander_and_mainboard(self):
        deck = parse_decklist_text(
            """
            Commander
            1 Aesi, Tyrant of Gyre Strait

            Deck
            1 Sol Ring
            2 Forest
            """,
            name="sample",
        )
        self.assertEqual(deck.commanders, ["Aesi, Tyrant of Gyre Strait"])
        self.assertEqual(deck.mainboard, [(1, "Sol Ring"), (2, "Forest")])
        self.assertEqual(deck.card_count, 4)

    def test_builtin_folder_has_four_decks(self):
        root = Path(__file__).resolve().parents[1]
        decks = load_deck_folder(root / "data" / "decks" / "builtin")
        self.assertGreaterEqual(len(decks), 4)

    def test_extract_types_handles_scryfall_dash(self):
        self.assertEqual(_extract_types("Legendary Creature — Merfolk Wizard"), ["Legendary", "Creature"])


if __name__ == "__main__":
    unittest.main()
