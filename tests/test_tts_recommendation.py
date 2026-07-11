from pathlib import Path
import json
import tempfile
import unittest

from mtg_ai.card_image_matcher import build_personal_card_image_cache
from mtg_ai.coach import load_state
from mtg_ai.tts_recommendation import (
    TTSScreenshotRecommendationConfig,
    TTSRecommendationConfig,
    run_tts_recommendation_pipeline,
    run_tts_screenshot_recommendation_pipeline,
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
        "beast within": {
            "name": "Beast Within",
            "mana_value": 3,
            "types": ["Instant"],
            "colors": ["G"],
            "oracle_text": "Destroy target permanent.",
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
    }
    db_path = path / "card_name_index.json"
    db_path.write_text(json.dumps(index), encoding="utf-8")
    return db_path


def _manifest(path: Path) -> Path:
    manifest = {
        "deck": {
            "name": "aesi_personal",
            "commanders": ["Aesi, Tyrant of Gyre Strait"],
            "known_card_names": [
                "Aesi, Tyrant of Gyre Strait",
                "Beast Within",
            ],
            "known_deck": True,
        },
        "ready_for_training": True,
    }
    manifest_path = path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    return manifest_path


def _make_card_image(path: Path, color: tuple[int, int, int], stripe: tuple[int, int, int]) -> None:
    from PIL import Image, ImageDraw

    image = Image.new("RGB", (90, 126), color)
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, 89, 125), outline=(0, 0, 0), width=4)
    draw.rectangle((6, 6, 84, 24), fill=(245, 245, 230), outline=(0, 0, 0), width=2)
    draw.rectangle((6, 30, 84, 94), fill=stripe, outline=(0, 0, 0), width=2)
    draw.rectangle((6, 100, 84, 120), fill=(30, 30, 30), outline=(0, 0, 0), width=2)
    image.save(path)


def _image_cache_manifest(path: Path) -> Path:
    manifest = {
        "deck": {
            "name": "image_cache_personal",
            "commanders": ["Aesi, Tyrant of Gyre Strait"],
            "known_card_names": [
                "Llanowar Elves",
            ],
            "known_deck": True,
        },
        "ready_for_training": True,
    }
    manifest_path = path / "image_cache_manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    return manifest_path


def _image_cache_db(path: Path, elves_image: Path) -> Path:
    index = {
        "aesi, tyrant of gyre strait": {
            "name": "Aesi, Tyrant of Gyre Strait",
            "mana_value": 6,
            "types": ["Creature"],
            "colors": ["G", "U"],
            "oracle_text": "You may play an additional land on each of your turns.",
            "legalities": {"commander": "legal"},
            "image_uri": str(elves_image),
        },
        "llanowar elves": {
            "name": "Llanowar Elves",
            "mana_value": 1,
            "types": ["Creature"],
            "colors": ["G"],
            "oracle_text": "Tap: Add G.",
            "legalities": {"commander": "legal"},
            "image_uri": str(elves_image),
        },
    }
    db_path = path / "image_cache_db.json"
    db_path.write_text(json.dumps(index), encoding="utf-8")
    return db_path


class TTSRecommendationPipelineTests(unittest.TestCase):
    def test_pipeline_writes_state_and_recommendation_reports(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            annotations = root / "annotations.json"
            annotations.write_text(
                json.dumps(
                    {
                        "detections": [
                            {
                                "id": "card_001",
                                "card_name": "Beast Within",
                                "zone": "you_hand",
                                "confidence": 0.9,
                                "zone_confidence": 0.9,
                            },
                            {
                                "id": "card_002",
                                "card_name": "Krenko, Mob Boss",
                                "zone": "opponent_c_battlefield",
                                "confidence": 0.9,
                                "zone_confidence": 0.9,
                            },
                        ]
                    }
                ),
                encoding="utf-8",
            )

            report = run_tts_recommendation_pipeline(
                TTSRecommendationConfig(
                    annotations_path=annotations,
                    manifest_path=_manifest(root),
                    out_dir=root / "out",
                    db_path=_fake_db(root),
                    available_mana=5,
                    opponent_c_life=21,
                    top_k=1,
                )
            )
            json_report = json.loads(Path(report["json_report"]).read_text(encoding="utf-8"))
            text_report = Path(report["text_report"]).read_text(encoding="utf-8")

            self.assertTrue(Path(report["state"]).exists())
            self.assertEqual(report["top_action"], "Cast Beast Within targeting Krenko, Mob Boss")
            self.assertEqual(json_report["recommendations"][0]["action"]["text"], report["top_action"])
            self.assertIn("Cast Beast Within targeting Krenko, Mob Boss", text_report)

    def test_pipeline_report_preserves_uncertainty_gate(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            annotations = root / "annotations.json"
            annotations.write_text(
                json.dumps(
                    {
                        "detections": [
                            {
                                "id": "card_001",
                                "card_name": "Beast Within",
                                "zone": "unknown_public_battlefield",
                                "confidence": 0.9,
                                "zone_confidence": 0.2,
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )

            report = run_tts_recommendation_pipeline(
                TTSRecommendationConfig(
                    annotations_path=annotations,
                    manifest_path=_manifest(root),
                    out_dir=root / "out",
                    db_path=_fake_db(root),
                    top_k=1,
                )
            )
            json_report = json.loads(Path(report["json_report"]).read_text(encoding="utf-8"))

        self.assertEqual(report["top_kind"], "no_recommendation")
        self.assertLess(report["state_confidence"], 0.5)
        self.assertEqual(json_report["recommendations"][0]["action"]["kind"], "no_recommendation")

    def test_pipeline_uses_table_status_defaults(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            annotations = root / "annotations.json"
            table_status = root / "table_status.json"
            annotations.write_text(
                json.dumps(
                    {
                        "detections": [
                            {
                                "id": "card_001",
                                "card_name": "Beast Within",
                                "zone": "you_hand",
                                "confidence": 0.9,
                                "zone_confidence": 0.9,
                            },
                            {
                                "id": "card_002",
                                "card_name": "Krenko, Mob Boss",
                                "zone": "opponent_c_battlefield",
                                "confidence": 0.9,
                                "zone_confidence": 0.9,
                            },
                        ]
                    }
                ),
                encoding="utf-8",
            )
            table_status.write_text(
                json.dumps(
                    {
                        "turn": 8,
                        "phase": "precombat_main",
                        "life": 32,
                        "available_mana": 3,
                        "commander_casts": 1,
                        "opponents": {"Opponent C": {"life": 18}},
                    }
                ),
                encoding="utf-8",
            )

            report = run_tts_recommendation_pipeline(
                TTSRecommendationConfig(
                    annotations_path=annotations,
                    manifest_path=_manifest(root),
                    out_dir=root / "out",
                    db_path=_fake_db(root),
                    table_status_path=table_status,
                    top_k=1,
                )
            )
            state = load_state(report["state"])
            json_report = json.loads(Path(report["json_report"]).read_text(encoding="utf-8"))

        self.assertEqual(state.turn, 8)
        self.assertEqual(state.phase, "precombat_main")
        self.assertEqual(state.active.life, 32)
        self.assertEqual(state.active.available_mana, 3)
        self.assertEqual(state.active.commander_casts, 1)
        self.assertEqual(state.players[3].life, 18)
        self.assertEqual(report["top_action"], "Cast Beast Within targeting Krenko, Mob Boss")
        self.assertEqual(json_report["table_status"], str(table_status))

    def test_screenshot_pipeline_detects_suggests_and_recommends(self):
        with tempfile.TemporaryDirectory() as tmp:
            from PIL import Image

            root = Path(tmp)
            elves_image = root / "llanowar_elves.png"
            screenshot = root / "screenshot.png"
            _make_card_image(elves_image, (30, 130, 55), (70, 190, 95))
            canvas = Image.new("RGB", (500, 400), "darkgreen")
            with Image.open(elves_image) as card:
                canvas.paste(card, (205, 265))
            canvas.save(screenshot)
            db_path = _image_cache_db(root, elves_image)
            manifest = _image_cache_manifest(root)
            cache = root / "cache.json"
            build_personal_card_image_cache(
                manifest_path=manifest,
                db_path=db_path,
                out_path=cache,
                image_dir=root / "cached_images",
            )

            report = run_tts_screenshot_recommendation_pipeline(
                TTSScreenshotRecommendationConfig(
                    image_path=screenshot,
                    manifest_path=manifest,
                    out_dir=root / "out",
                    db_path=db_path,
                    image_cache_path=cache,
                    fill_threshold=0.9,
                    available_mana=1,
                    top_k=1,
                )
            )
            suggested = json.loads(Path(report["suggested_annotations"]).read_text(encoding="utf-8"))

            self.assertTrue(Path(report["raw_annotations"]).exists())
            self.assertTrue(Path(report["text_report"]).exists())
            self.assertEqual(suggested["detections"][0]["card_name"], "Llanowar Elves")
            self.assertEqual(report["top_action"], "Cast Llanowar Elves")


if __name__ == "__main__":
    unittest.main()
