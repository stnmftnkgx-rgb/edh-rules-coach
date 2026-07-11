from pathlib import Path
import json
import tempfile
import unittest

from mtg_ai.vision import (
    analyze_tts_screenshot,
    guess_tts_zone,
    load_zone_calibration,
    write_tts_annotation_manifest,
    write_tts_zone_calibration_template,
)


class VisionTests(unittest.TestCase):
    def test_missing_image_errors(self):
        with self.assertRaises(FileNotFoundError):
            analyze_tts_screenshot("missing.png")

    def test_placeholder_is_low_confidence(self):
        with tempfile.TemporaryDirectory() as tmp:
            from PIL import Image

            image = Path(tmp) / "blank.png"
            Image.new("RGB", (320, 240), "black").save(image)
            detections = analyze_tts_screenshot(image)
        self.assertLess(detections[0].confidence, 0.5)

    def test_detects_synthetic_card_region(self):
        with tempfile.TemporaryDirectory() as tmp:
            from PIL import Image, ImageDraw

            image = Path(tmp) / "synthetic_cards.png"
            canvas = Image.new("RGB", (500, 400), "darkgreen")
            draw = ImageDraw.Draw(canvas)
            draw.rectangle((80, 60, 170, 186), fill="white", outline="black", width=4)
            draw.rectangle((250, 80, 340, 206), fill="white", outline="black", width=4)
            canvas.save(image)
            detections = analyze_tts_screenshot(image)
        self.assertTrue(any(d.label == "possible_card_region" for d in detections))
        self.assertTrue(any(d.zone != "unknown" for d in detections))

    def test_guess_tts_zone_uses_screen_position(self):
        self.assertEqual(guess_tts_zone(1000, 800, (430, 650, 520, 780))[0], "you_hand")
        self.assertEqual(guess_tts_zone(1000, 800, (430, 480, 520, 620))[0], "you_battlefield")
        self.assertEqual(guess_tts_zone(1000, 800, (40, 300, 140, 430))[0], "opponent_a_battlefield")
        self.assertEqual(guess_tts_zone(1000, 800, (850, 300, 950, 430))[0], "opponent_c_battlefield")
        self.assertEqual(guess_tts_zone(1000, 800, (430, 50, 520, 180))[0], "opponent_b_battlefield")

    def test_guess_tts_zone_uses_calibration_before_default(self):
        calibration = {
            "units": "relative",
            "zones": [
                {
                    "zone": "stack",
                    "bbox": [0.40, 0.80, 0.60, 1.00],
                    "confidence": 0.93,
                }
            ],
        }
        zone, confidence = guess_tts_zone(1000, 800, (430, 650, 520, 780), calibration=calibration)
        self.assertEqual(zone, "stack")
        self.assertEqual(confidence, 0.93)
        self.assertEqual(
            guess_tts_zone(1000, 800, (10, 10, 50, 50), calibration=calibration)[0],
            "unknown_outside_calibration",
        )

    def test_write_tts_zone_calibration_template(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "zone_calibration.json"
            write_tts_zone_calibration_template(out, image_width=500, image_height=400)
            calibration = load_zone_calibration(out)

        self.assertEqual(calibration["source"], "tts_zone_calibration")
        self.assertTrue(any(zone["zone"] == "you_hand" for zone in calibration["zones"]))

    def test_write_tts_annotation_manifest_creates_crops_and_csv(self):
        with tempfile.TemporaryDirectory() as tmp:
            from PIL import Image, ImageDraw

            root = Path(tmp)
            image = root / "synthetic_cards.png"
            manifest_path = root / "annotations.json"
            crop_dir = root / "crops"
            canvas = Image.new("RGB", (500, 400), "darkgreen")
            draw = ImageDraw.Draw(canvas)
            draw.rectangle((80, 260, 170, 386), fill="white", outline="black", width=4)
            canvas.save(image)

            write_tts_annotation_manifest(image, manifest_path, crop_dir=crop_dir)
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

            self.assertEqual(manifest["source"], "tts_screenshot_annotation_manifest")
            self.assertTrue(Path(manifest["csv"]).exists())
            possible = [item for item in manifest["detections"] if item["label"] == "possible_card_region"]
            self.assertTrue(possible)
            self.assertEqual(possible[0]["review_status"], "needs_card_name")
            self.assertIn("card_name", possible[0])
            self.assertTrue(Path(possible[0]["crop_path"]).exists())

    def test_write_tts_annotation_manifest_uses_zone_calibration(self):
        with tempfile.TemporaryDirectory() as tmp:
            from PIL import Image, ImageDraw

            root = Path(tmp)
            image = root / "synthetic_cards.png"
            manifest_path = root / "annotations.json"
            calibration_path = root / "calibration.json"
            canvas = Image.new("RGB", (500, 400), "darkgreen")
            draw = ImageDraw.Draw(canvas)
            draw.rectangle((80, 260, 170, 386), fill="white", outline="black", width=4)
            canvas.save(image)
            calibration_path.write_text(
                json.dumps(
                    {
                        "source": "tts_zone_calibration",
                        "units": "relative",
                        "zones": [
                            {
                                "zone": "stack",
                                "bbox": [0.0, 0.60, 0.5, 1.0],
                                "confidence": 0.91,
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )

            write_tts_annotation_manifest(
                image,
                manifest_path,
                zone_calibration_path=calibration_path,
            )
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            possible = [item for item in manifest["detections"] if item["label"] == "possible_card_region"]

        self.assertTrue(possible)
        self.assertEqual(possible[0]["zone"], "stack")
        self.assertEqual(possible[0]["zone_confidence"], 0.91)


if __name__ == "__main__":
    unittest.main()
