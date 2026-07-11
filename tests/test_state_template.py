from pathlib import Path
import csv
import json
import tempfile
import unittest

from mtg_ai.coach import Coach, load_state
from mtg_ai.state_template import (
    create_personal_state_from_tts_annotations,
    create_personal_state_template,
    parse_card_args,
    parse_card_specs,
)


def _fake_db(path: Path) -> Path:
    index = {
        "aesi, tyrant of gyre strait": {
            "name": "Aesi, Tyrant of Gyre Strait",
            "mana_value": 6,
            "types": ["Creature"],
            "colors": ["G", "U"],
            "oracle_text": "You may play an additional land on each of your turns.",
            "legalities": {"commander": "legal"},
        },
        "forest": {
            "name": "Forest",
            "mana_value": 0,
            "types": ["Land"],
            "colors": [],
            "oracle_text": "",
            "legalities": {"commander": "legal"},
        },
        "beast within": {
            "name": "Beast Within",
            "mana_value": 3,
            "types": ["Instant"],
            "colors": ["G"],
            "oracle_text": "Destroy target permanent.",
            "legalities": {"commander": "legal"},
        },
        "llanowar elves": {
            "name": "Llanowar Elves",
            "mana_value": 1,
            "types": ["Creature"],
            "colors": ["G"],
            "oracle_text": "Tap: Add G.",
            "legalities": {"commander": "legal"},
        },
        "krenko, mob boss": {
            "name": "Krenko, Mob Boss",
            "mana_value": 4,
            "types": ["Creature"],
            "colors": ["R"],
            "oracle_text": "Tap: Create X 1/1 red Goblin creature tokens.",
            "legalities": {"commander": "legal"},
        },
        "counterspell": {
            "name": "Counterspell",
            "mana_value": 2,
            "types": ["Instant"],
            "colors": ["U"],
            "oracle_text": "Counter target spell.",
            "legalities": {"commander": "legal"},
        },
        "craterhoof behemoth": {
            "name": "Craterhoof Behemoth",
            "mana_value": 8,
            "types": ["Creature"],
            "colors": ["G"],
            "oracle_text": "Creatures you control gain trample and get +X/+X until end of turn.",
            "legalities": {"commander": "legal"},
        },
    }
    db_path = path / "card_name_index.json"
    db_path.write_text(json.dumps(index), encoding="utf-8")
    return db_path


def _manifest(path: Path, known_card_names: list[str] | None = None) -> Path:
    known_names = known_card_names or [
        "Aesi, Tyrant of Gyre Strait",
        "Forest",
        "Beast Within",
        "Llanowar Elves",
        "Counterspell",
    ]
    manifest = {
        "deck": {
            "name": "aesi_personal",
            "commanders": ["Aesi, Tyrant of Gyre Strait"],
            "known_card_names": known_names,
            "known_deck": True,
        },
        "ready_for_training": True,
    }
    manifest_path = path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    return manifest_path


class StateTemplateTests(unittest.TestCase):
    def test_parse_card_args_accepts_repeated_and_semicolon_separated_values(self):
        cards = parse_card_args(["Forest; Beast Within", "Krenko, Mob Boss"])
        self.assertEqual(cards, ["Forest", "Beast Within", "Krenko, Mob Boss"])

    def test_parse_card_specs_accepts_tapped_and_power_toughness(self):
        specs = parse_card_specs(["Krenko, Mob Boss|tapped|summoning_sick|3/3"])
        self.assertEqual(specs[0].name, "Krenko, Mob Boss")
        self.assertTrue(specs[0].tapped)
        self.assertTrue(specs[0].summoning_sick)
        self.assertEqual(specs[0].power, 3)
        self.assertEqual(specs[0].toughness, 3)

    def test_create_personal_state_template_enriches_public_state(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root / "state.json"
            create_personal_state_template(
                manifest_path=_manifest(root),
                db_path=_fake_db(root),
                out_path=out,
                turn=5,
                phase="precombat_main",
                life=34,
                available_mana=5,
                commander_casts=1,
                hand=["Forest", "Beast Within"],
                battlefield=["Llanowar Elves|untapped|summoning_sick|1/1"],
                opponent_c_battlefield=["Krenko, Mob Boss|tapped|3/3"],
                opponent_c_life=21,
            )
            state = load_state(out)

        self.assertEqual(state.active.commander.name, "Aesi, Tyrant of Gyre Strait")
        self.assertTrue(state.active.known_deck)
        self.assertFalse(state.players[3].known_deck)
        self.assertEqual(state.players[3].life, 21)
        self.assertEqual(state.active.hand[1].oracle_text, "Destroy target permanent.")
        self.assertTrue(state.active.battlefield[0].summoning_sick)
        self.assertEqual(state.players[3].battlefield[0].card.name, "Krenko, Mob Boss")
        self.assertTrue(state.players[3].battlefield[0].tapped)
        self.assertEqual(state.players[3].battlefield[0].power, 3)
        self.assertEqual(state.players[3].battlefield[0].toughness, 3)
        self.assertEqual(state.legal_actions, [])
        self.assertEqual(state.confidence, 0.85)
        self.assertEqual(state.active.commander_casts, 1)

    def test_generated_template_can_feed_manual_recommendation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root / "state.json"
            create_personal_state_template(
                manifest_path=_manifest(root),
                db_path=_fake_db(root),
                out_path=out,
                turn=5,
                available_mana=5,
                hand=["Beast Within"],
                battlefield=["Llanowar Elves"],
                opponent_c_battlefield=["Krenko, Mob Boss"],
                opponent_c_life=21,
            )
            state = load_state(out)

        recommendations = Coach().recommend(state, top_k=1)
        self.assertEqual(recommendations[0].action.text, "Cast Beast Within targeting Krenko, Mob Boss")

    def test_unknown_card_name_lowers_confidence_and_stops_recommendation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root / "state.json"
            create_personal_state_template(
                manifest_path=_manifest(root),
                db_path=_fake_db(root),
                out_path=out,
                turn=5,
                available_mana=5,
                hand=["Best Within"],
                opponent_c_battlefield=["Krenko, Mob Boss"],
                opponent_c_life=21,
            )
            state = load_state(out)

        self.assertLess(state.confidence, 0.5)
        self.assertTrue(any("Best Within" in note for note in state.notes))
        self.assertTrue(any("Beast Within" in note for note in state.notes))
        recommendations = Coach().recommend(state, top_k=1)
        self.assertEqual(recommendations[0].action.kind, "no_recommendation")
        self.assertTrue(any("Beast Within" in reason for reason in recommendations[0].reasons))

    def test_known_db_card_outside_personal_deck_lowers_confidence(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root / "state.json"
            create_personal_state_template(
                manifest_path=_manifest(
                    root,
                    known_card_names=[
                        "Aesi, Tyrant of Gyre Strait",
                        "Forest",
                        "Beast Within",
                        "Llanowar Elves",
                    ],
                ),
                db_path=_fake_db(root),
                out_path=out,
                turn=5,
                available_mana=2,
                hand=["Counterspell"],
            )
            state = load_state(out)

        self.assertLess(state.confidence, 0.5)
        self.assertTrue(any("Counterspell" in note for note in state.notes))
        self.assertTrue(any("known decklist" in note for note in state.notes))
        recommendations = Coach().recommend(state, top_k=1)
        self.assertEqual(recommendations[0].action.kind, "no_recommendation")
        self.assertTrue(any("Counterspell" in reason for reason in recommendations[0].reasons))

    def test_opponent_cards_are_not_checked_against_personal_deck(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root / "state.json"
            create_personal_state_template(
                manifest_path=_manifest(root),
                db_path=_fake_db(root),
                out_path=out,
                turn=5,
                available_mana=5,
                hand=["Beast Within"],
                opponent_c_battlefield=["Krenko, Mob Boss"],
            )
            state = load_state(out)

        self.assertEqual(state.confidence, 0.85)
        self.assertFalse(any("Krenko, Mob Boss" in note and "known decklist" in note for note in state.notes))
        recommendations = Coach().recommend(state, top_k=1)
        self.assertEqual(recommendations[0].action.text, "Cast Beast Within targeting Krenko, Mob Boss")

    def test_generated_template_can_recommend_counterspell_for_visible_stack(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root / "state.json"
            create_personal_state_template(
                manifest_path=_manifest(root),
                db_path=_fake_db(root),
                out_path=out,
                turn=7,
                phase="opponent_main",
                available_mana=2,
                hand=["Counterspell"],
                stack=["Craterhoof Behemoth"],
            )
            state = load_state(out)

        recommendations = Coach().recommend(state, top_k=1)
        self.assertEqual(recommendations[0].action.text, "Cast Counterspell targeting Craterhoof Behemoth")

    def test_create_state_from_tts_annotation_json_feeds_recommendation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            annotations = root / "annotations.json"
            out = root / "state.json"
            annotations.write_text(
                json.dumps(
                    {
                        "source": "tts_screenshot_annotation_manifest",
                        "detections": [
                            {
                                "id": "card_001",
                                "card_name": "Beast Within",
                                "zone": "you_hand",
                                "confidence": 0.8,
                                "zone_confidence": 0.8,
                                "review_status": "confirmed",
                            },
                            {
                                "id": "card_002",
                                "card_name": "Llanowar Elves",
                                "zone": "you_battlefield",
                                "tapped": "false",
                                "summoning_sick": "true",
                                "power": "1",
                                "toughness": "1",
                                "confidence": 0.8,
                                "zone_confidence": 0.8,
                            },
                            {
                                "id": "card_003",
                                "card_name": "Krenko, Mob Boss",
                                "zone": "opponent_c_battlefield",
                                "tapped": "true",
                                "power": "3",
                                "toughness": "3",
                                "confidence": 0.8,
                                "zone_confidence": 0.8,
                            },
                            {
                                "id": "card_004",
                                "card_name": "",
                                "zone": "opponent_a_battlefield",
                            },
                        ],
                    }
                ),
                encoding="utf-8-sig",
            )

            create_personal_state_from_tts_annotations(
                annotations_path=annotations,
                manifest_path=_manifest(root),
                db_path=_fake_db(root),
                out_path=out,
                turn=6,
                available_mana=5,
                opponent_c_life=21,
            )
            state = load_state(out)

        self.assertEqual(state.source, "personal_tts_annotations")
        self.assertEqual(state.turn, 6)
        self.assertEqual(state.active.hand[0].name, "Beast Within")
        self.assertFalse(state.active.battlefield[0].tapped)
        self.assertTrue(state.active.battlefield[0].summoning_sick)
        self.assertEqual(state.active.battlefield[0].power, 1)
        self.assertTrue(state.players[3].battlefield[0].tapped)
        self.assertEqual(state.players[3].battlefield[0].card.name, "Krenko, Mob Boss")
        self.assertTrue(any("Used 3 labeled TTS rows" in note for note in state.notes))
        recommendations = Coach().recommend(state, top_k=1)
        self.assertEqual(recommendations[0].action.text, "Cast Beast Within targeting Krenko, Mob Boss")

    def test_create_state_from_tts_annotation_csv(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            annotations = root / "annotations.csv"
            out = root / "state.json"
            with annotations.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(
                    handle,
                    fieldnames=["id", "card_name", "zone", "confidence", "zone_confidence", "review_status"],
                )
                writer.writeheader()
                writer.writerow(
                    {
                        "id": "card_001",
                        "card_name": "Counterspell",
                        "zone": "you_hand",
                        "confidence": "0.9",
                        "zone_confidence": "0.9",
                        "review_status": "confirmed",
                    }
                )
                writer.writerow(
                    {
                        "id": "card_002",
                        "card_name": "Craterhoof Behemoth",
                        "zone": "stack",
                        "confidence": "0.9",
                        "zone_confidence": "0.9",
                        "review_status": "confirmed",
                    }
                )

            create_personal_state_from_tts_annotations(
                annotations_path=annotations,
                manifest_path=_manifest(root),
                db_path=_fake_db(root),
                out_path=out,
                phase="opponent_main",
                available_mana=2,
            )
            state = load_state(out)

        recommendations = Coach().recommend(state, top_k=1)
        self.assertEqual(recommendations[0].action.text, "Cast Counterspell targeting Craterhoof Behemoth")

    def test_tts_annotation_unknown_zone_lowers_confidence(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            annotations = root / "annotations.json"
            out = root / "state.json"
            annotations.write_text(
                json.dumps(
                    {
                        "detections": [
                            {
                                "id": "card_001",
                                "card_name": "Beast Within",
                                "zone": "unknown_public_battlefield",
                                "confidence": 0.8,
                                "zone_confidence": 0.4,
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )

            create_personal_state_from_tts_annotations(
                annotations_path=annotations,
                manifest_path=_manifest(root),
                db_path=_fake_db(root),
                out_path=out,
            )
            state = load_state(out)

        self.assertLess(state.confidence, 0.5)
        self.assertTrue(any("unknown zone" in note for note in state.notes))
        recommendations = Coach().recommend(state, top_k=1)
        self.assertEqual(recommendations[0].action.kind, "no_recommendation")


if __name__ == "__main__":
    unittest.main()
