from pathlib import Path
import json
import tempfile
import unittest

from mtg_ai.card_image_matcher import (
    build_personal_card_image_cache,
    match_crop_to_cache,
    suggest_tts_card_names,
)


def _make_card_image(path: Path, color: tuple[int, int, int], stripe: tuple[int, int, int]) -> None:
    from PIL import Image, ImageDraw

    image = Image.new("RGB", (180, 250), color)
    draw = ImageDraw.Draw(image)
    draw.rectangle((12, 12, 168, 45), fill=(245, 245, 230), outline=(0, 0, 0), width=2)
    draw.rectangle((12, 55, 168, 185), fill=stripe, outline=(0, 0, 0), width=3)
    for offset in range(-180, 250, 24):
        draw.line((0, offset, 180, offset + 180), fill=(255, 255, 255), width=2)
    draw.rectangle((12, 195, 168, 238), fill=(30, 30, 30), outline=(0, 0, 0), width=2)
    image.save(path)


def _fake_db(path: Path, beast_image: Path, counter_image: Path) -> Path:
    index = {
        "beast within": {
            "name": "Beast Within",
            "mana_value": 3,
            "types": ["Instant"],
            "colors": ["G"],
            "oracle_text": "Destroy target permanent.",
            "legalities": {"commander": "legal"},
            "image_uri": str(beast_image),
        },
        "counterspell": {
            "name": "Counterspell",
            "mana_value": 2,
            "types": ["Instant"],
            "colors": ["U"],
            "oracle_text": "Counter target spell.",
            "legalities": {"commander": "legal"},
            "image_uri": str(counter_image),
        },
    }
    db_path = path / "card_name_index.json"
    db_path.write_text(json.dumps(index), encoding="utf-8")
    return db_path


def _manifest(path: Path) -> Path:
    manifest = {
        "deck": {
            "name": "test_personal",
            "known_card_names": ["Beast Within", "Counterspell"],
            "known_deck": True,
        }
    }
    manifest_path = path / "personal_manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    return manifest_path


class CardImageMatcherTests(unittest.TestCase):
    def test_build_cache_and_match_crop_to_personal_card_image(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            beast_image = root / "beast.jpg"
            counter_image = root / "counter.jpg"
            _make_card_image(beast_image, (30, 120, 45), (80, 180, 100))
            _make_card_image(counter_image, (35, 70, 160), (90, 140, 230))
            db_path = _fake_db(root, beast_image, counter_image)
            cache_path = root / "cache.json"

            build_personal_card_image_cache(
                manifest_path=_manifest(root),
                db_path=db_path,
                out_path=cache_path,
                image_dir=root / "cached_images",
            )
            cache = json.loads(cache_path.read_text(encoding="utf-8"))
            matches = match_crop_to_cache(beast_image, cache["entries"], top_k=2)

        self.assertEqual(cache["card_count"], 2)
        self.assertEqual(matches[0].name, "Beast Within")
        self.assertGreater(matches[0].confidence, 0.95)

    def test_suggest_tts_card_names_updates_annotation_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            beast_image = root / "beast.jpg"
            counter_image = root / "counter.jpg"
            _make_card_image(beast_image, (30, 120, 45), (80, 180, 100))
            _make_card_image(counter_image, (35, 70, 160), (90, 140, 230))
            db_path = _fake_db(root, beast_image, counter_image)
            cache_path = root / "cache.json"
            annotations = root / "annotations.json"
            out = root / "suggested.json"
            out_csv = root / "suggested.csv"
            build_personal_card_image_cache(
                manifest_path=_manifest(root),
                db_path=db_path,
                out_path=cache_path,
                image_dir=root / "cached_images",
            )
            annotations.write_text(
                json.dumps(
                    {
                        "source": "tts_screenshot_annotation_manifest",
                        "detections": [
                            {
                                "id": "card_001",
                                "card_name": "",
                                "crop_path": str(beast_image),
                                "zone": "you_hand",
                            },
                            {
                                "id": "card_002",
                                "card_name": "",
                                "crop_path": str(root / "missing.png"),
                                "zone": "you_hand",
                            },
                            {
                                "id": "card_003",
                                "card_name": "",
                                "crop_path": str(beast_image),
                                "zone": "opponent_c_battlefield",
                            },
                        ],
                    }
                ),
                encoding="utf-8",
            )

            suggest_tts_card_names(
                annotations_path=annotations,
                cache_path=cache_path,
                out_path=out,
                csv_path=out_csv,
                fill_threshold=0.95,
            )
            payload = json.loads(out.read_text(encoding="utf-8"))

            self.assertTrue(out_csv.exists())
            self.assertEqual(payload["detections"][0]["suggested_card_name"], "Beast Within")
            self.assertEqual(payload["detections"][0]["card_name"], "Beast Within")
            self.assertEqual(payload["detections"][0]["review_status"], "auto_filled_from_image_cache")
            self.assertEqual(payload["detections"][1]["suggestion_status"], "missing_crop")
            self.assertEqual(payload["detections"][2]["suggested_card_name"], "Beast Within")
            self.assertEqual(payload["detections"][2]["card_name"], "")


if __name__ == "__main__":
    unittest.main()
