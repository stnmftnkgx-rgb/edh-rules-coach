from pathlib import Path
import json
import tempfile
import unittest

from mtg_ai.card_db import CardDatabase
from mtg_ai.decklist import parse_decklist_text
from mtg_ai.personal_deck import prepare_personal_deck, validate_edh_sanity


def _fake_db(path: Path) -> Path:
    index = {
        "aesi, tyrant of gyre strait": {
            "name": "Aesi, Tyrant of Gyre Strait",
            "mana_value": 6,
            "types": ["Legendary", "Creature"],
            "colors": ["G", "U"],
            "color_identity": ["G", "U"],
            "type_line": "Legendary Creature — Serpent",
            "oracle_text": "You may play an additional land on each of your turns.",
            "legalities": {"commander": "legal"},
        },
        "sol ring": {
            "name": "Sol Ring",
            "mana_value": 1,
            "types": ["Artifact"],
            "colors": [],
            "color_identity": [],
            "type_line": "Artifact",
            "oracle_text": "{T}: Add {C}{C}.",
            "legalities": {"commander": "legal"},
        },
        "forest": {
            "name": "Forest",
            "mana_value": 0,
            "types": ["Basic", "Land"],
            "colors": [],
            "color_identity": ["G"],
            "type_line": "Basic Land — Forest",
            "oracle_text": "({T}: Add {G}.)",
            "legalities": {"commander": "legal"},
        },
        "mountain": {
            "name": "Mountain",
            "mana_value": 0,
            "types": ["Basic", "Land"],
            "colors": [],
            "color_identity": ["R"],
            "type_line": "Basic Land — Mountain",
            "oracle_text": "({T}: Add {R}.)",
            "legalities": {"commander": "legal"},
        },
        "lightning bolt": {
            "name": "Lightning Bolt",
            "mana_value": 1,
            "types": ["Instant"],
            "colors": ["R"],
            "color_identity": ["R"],
            "type_line": "Instant",
            "oracle_text": "Lightning Bolt deals 3 damage to any target.",
            "legalities": {"commander": "legal"},
        },
    }
    db_path = path / "card_name_index.json"
    db_path.write_text(json.dumps(index), encoding="utf-8")
    return db_path


class PersonalDeckTests(unittest.TestCase):
    def test_edh_sanity_accepts_100_cards_with_basic_land_duplicates(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = CardDatabase.load(_fake_db(Path(tmp)))
            deck = parse_decklist_text(
                """
                Commander
                1 Aesi, Tyrant of Gyre Strait

                Deck
                1 Sol Ring
                98 Forest
                """,
                name="aesi_personal",
            )

            sanity = validate_edh_sanity(deck, db)

        self.assertTrue(sanity.ok)
        self.assertEqual(sanity.card_count, 100)
        self.assertEqual(sanity.commander_color_identity, ["G", "U"])
        self.assertEqual(sanity.duplicate_non_singletons, [])

    def test_edh_sanity_flags_cards_outside_commander_color_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = CardDatabase.load(_fake_db(Path(tmp)))
            deck = parse_decklist_text(
                """
                Commander
                1 Aesi, Tyrant of Gyre Strait

                Deck
                1 Sol Ring
                1 Lightning Bolt
                97 Forest
                """,
                name="off_color_aesi",
            )

            sanity = validate_edh_sanity(deck, db)

        self.assertFalse(sanity.color_identity_ok)
        self.assertIn("Lightning Bolt (R)", sanity.off_color_cards)

    def test_edh_sanity_flags_duplicate_nonbasic(self):
        deck = parse_decklist_text(
            """
            Commander
            1 Aesi, Tyrant of Gyre Strait

            Deck
            2 Sol Ring
            97 Forest
            """,
            name="bad_aesi",
        )

        sanity = validate_edh_sanity(deck)

        self.assertFalse(sanity.singleton_ok)
        self.assertIn("Sol Ring x2", sanity.duplicate_non_singletons)

    def test_prepare_personal_deck_exports_manifest_and_training_plan(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            db_path = _fake_db(root)
            deck_path = root / "aesi_personal.txt"
            deck_path.write_text(
                """
                Commander
                1 Aesi, Tyrant of Gyre Strait

                Deck
                1 Sol Ring
                98 Forest
                """,
                encoding="utf-8",
            )
            opponents = root / "opponents"
            opponents.mkdir()
            for index in range(3):
                (opponents / f"opponent_{index + 1}.dck").write_text("[Main]\n1 Forest\n", encoding="utf-8")

            manifest = prepare_personal_deck(
                deck_path=deck_path,
                db_path=db_path,
                out_dir=root / "runs",
                forge_out_dir=root / "forge_personal",
                opponent_deck_dir=opponents,
            )

            self.assertTrue(manifest["ready_for_training"])
            self.assertEqual(manifest["opponent_model"]["known_deck"], False)
            self.assertEqual(manifest["edh_sanity"]["commander_color_identity"], ["G", "U"])
            self.assertEqual(manifest["edh_sanity"]["color_identity_source"], "color_identity")
            self.assertEqual(
                manifest["deck"]["known_card_names"],
                ["Aesi, Tyrant of Gyre Strait", "Forest", "Sol Ring"],
            )
            self.assertIn({"count": 98, "name": "Forest"}, manifest["deck"]["mainboard"])
            self.assertTrue(Path(manifest["forge_deck"]).exists())
            self.assertTrue(Path(manifest["manifest"]).exists())
            self.assertIn("forge-sim", manifest["commands"]["forge_smoke"])
            self.assertIn("--deck", manifest["commands"]["forge_smoke"])
            self.assertIn("personal-training-pipeline", manifest["commands"]["personal_training_dry_run"])
            self.assertIn("--dry-run", manifest["commands"]["personal_training_dry_run"])
            self.assertIn("personal-training-pipeline", manifest["commands"]["personal_training_run"])

    def test_prepare_personal_deck_reports_not_ready_when_opponents_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            db_path = _fake_db(root)
            deck_path = root / "aesi_personal.txt"
            deck_path.write_text(
                """
                Commander
                1 Aesi, Tyrant of Gyre Strait

                Deck
                1 Sol Ring
                98 Forest
                """,
                encoding="utf-8",
            )

            manifest = prepare_personal_deck(
                deck_path=deck_path,
                db_path=db_path,
                out_dir=root / "runs",
                forge_out_dir=root / "forge_personal",
                opponent_deck_dir=root / "missing_opponents",
            )

        self.assertFalse(manifest["ready_for_training"])
        self.assertTrue(any("对手" in issue for issue in manifest["blocking_issues"]))

    def test_prepare_personal_deck_reports_not_ready_for_off_color_card(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            db_path = _fake_db(root)
            deck_path = root / "off_color_aesi.txt"
            deck_path.write_text(
                """
                Commander
                1 Aesi, Tyrant of Gyre Strait

                Deck
                1 Sol Ring
                1 Lightning Bolt
                97 Forest
                """,
                encoding="utf-8",
            )
            opponents = root / "opponents"
            opponents.mkdir()
            for index in range(3):
                (opponents / f"opponent_{index + 1}.dck").write_text("[Main]\n1 Forest\n", encoding="utf-8")

            manifest = prepare_personal_deck(
                deck_path=deck_path,
                db_path=db_path,
                out_dir=root / "runs",
                forge_out_dir=root / "forge_personal",
                opponent_deck_dir=opponents,
            )

        self.assertFalse(manifest["ready_for_training"])
        self.assertIn("Lightning Bolt (R)", manifest["edh_sanity"]["off_color_cards"])
        self.assertTrue(any("颜色身份" in issue for issue in manifest["blocking_issues"]))


if __name__ == "__main__":
    unittest.main()
