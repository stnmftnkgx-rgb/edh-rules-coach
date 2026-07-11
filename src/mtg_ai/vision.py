from __future__ import annotations

from dataclasses import dataclass
import csv
import json
from pathlib import Path
import re
from typing import Any


@dataclass(slots=True)
class VisionDetection:
    label: str
    confidence: float
    bbox: tuple[int, int, int, int] | None = None
    zone: str = "unknown"
    zone_confidence: float = 0.0
    crop_path: str = ""
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "confidence": self.confidence,
            "bbox": self.bbox,
            "zone": self.zone,
            "zone_confidence": self.zone_confidence,
            "crop_path": self.crop_path,
            "notes": self.notes,
        }


def capture_screen(out_path: str | Path) -> Path:
    """Capture the current desktop screen.

    This is meant for Tabletop Simulator first. Real camera capture should be
    added later as a separate input adapter.
    """

    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        from PIL import ImageGrab
    except Exception as exc:  # pragma: no cover - depends on local install
        raise RuntimeError("Pillow ImageGrab is required for screen capture.") from exc

    image = ImageGrab.grab()
    image.save(path)
    return path


def analyze_tts_screenshot(image_path: str | Path) -> list[VisionDetection]:
    """Detect likely card rectangles in a TTS screenshot.

    This does not identify card names yet. It only finds possible card-shaped
    regions so later OCR/template matching has candidate boxes to inspect.
    """

    return _analyze_tts_screenshot(image_path)


def analyze_tts_screenshot_with_calibration(
    image_path: str | Path,
    zone_calibration_path: str | Path | None = None,
) -> list[VisionDetection]:
    calibration = load_zone_calibration(zone_calibration_path) if zone_calibration_path else None
    return _analyze_tts_screenshot(image_path, calibration=calibration)


def write_tts_annotation_manifest(
    image_path: str | Path,
    out_path: str | Path,
    crop_dir: str | Path | None = None,
    csv_path: str | Path | None = None,
    zone_calibration_path: str | Path | None = None,
) -> Path:
    """Detect/crop likely TTS cards and write a human/OCR labeling manifest."""

    image_file = Path(image_path)
    if not image_file.exists():
        raise FileNotFoundError(image_file)

    try:
        from PIL import Image
    except Exception as exc:  # pragma: no cover - depends on local install
        raise RuntimeError("Pillow is required for screenshot annotation preparation.") from exc

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    crops = Path(crop_dir) if crop_dir else out.with_suffix("").parent / f"{out.stem}_crops"
    crops.mkdir(parents=True, exist_ok=True)

    calibration = load_zone_calibration(zone_calibration_path) if zone_calibration_path else None
    detections = _analyze_tts_screenshot(image_file, calibration=calibration)
    with Image.open(image_file) as image:
        width, height = image.size
        enriched = _write_crops(image, detections, crops)

    csv_out = Path(csv_path) if csv_path else out.with_suffix(".csv")
    csv_out.parent.mkdir(parents=True, exist_ok=True)
    _write_annotation_csv(csv_out, enriched)

    manifest = {
        "source": "tts_screenshot_annotation_manifest",
        "image": {
            "path": str(image_file),
            "width": width,
            "height": height,
        },
        "crop_dir": str(crops),
        "csv": str(csv_out),
        "detections": [_annotation_detection(det, index) for index, det in enumerate(enriched, start=1)],
        "zone_calibration": str(zone_calibration_path) if zone_calibration_path else "",
        "notes": [
            "Fill card_name for detections you trust, then convert reviewed labels into create-personal-state inputs.",
            "Zone guesses are based only on screen position and must be checked for your TTS camera layout.",
            "Low-confidence or unknown detections should stay blank instead of being guessed.",
        ],
    }
    out.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return out


def write_tts_zone_calibration_template(
    out_path: str | Path,
    image_width: int = 1920,
    image_height: int = 1080,
) -> Path:
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "source": "tts_zone_calibration",
        "units": "relative",
        "image_width": image_width,
        "image_height": image_height,
        "zones": [
            {"zone": "opponent_b_battlefield", "bbox": [0.25, 0.05, 0.75, 0.34], "confidence": 0.9},
            {"zone": "opponent_a_battlefield", "bbox": [0.02, 0.25, 0.25, 0.78], "confidence": 0.9},
            {"zone": "opponent_c_battlefield", "bbox": [0.75, 0.25, 0.98, 0.78], "confidence": 0.9},
            {"zone": "you_battlefield", "bbox": [0.25, 0.52, 0.75, 0.78], "confidence": 0.92},
            {"zone": "you_hand", "bbox": [0.20, 0.78, 0.80, 0.99], "confidence": 0.95},
            {"zone": "stack", "bbox": [0.42, 0.35, 0.58, 0.52], "confidence": 0.75},
        ],
        "notes": [
            "Edit bbox values to match your Tabletop Simulator camera layout.",
            "Relative bbox format is [x1, y1, x2, y2], where 0.0 is top/left and 1.0 is bottom/right.",
            "Cards outside these boxes become unknown_outside_calibration instead of being guessed.",
        ],
    }
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return out


def load_zone_calibration(path: str | Path) -> dict[str, Any]:
    calibration_path = Path(path)
    data = json.loads(calibration_path.read_text(encoding="utf-8-sig"))
    if not isinstance(data.get("zones"), list):
        raise ValueError("TTS zone calibration must contain a zones list.")
    return data


def guess_tts_zone(
    image_width: int,
    image_height: int,
    bbox: tuple[int, int, int, int] | None,
    calibration: dict[str, Any] | None = None,
) -> tuple[str, float]:
    if not bbox or image_width <= 0 or image_height <= 0:
        return "unknown", 0.0

    if calibration:
        calibrated = _guess_zone_from_calibration(image_width, image_height, bbox, calibration)
        if calibrated:
            return calibrated
        return "unknown_outside_calibration", 0.35

    x1, y1, x2, y2 = bbox
    cx = ((x1 + x2) / 2) / image_width
    cy = ((y1 + y2) / 2) / image_height

    if cy >= 0.78:
        return "you_hand", 0.78
    if cy >= 0.56:
        return "you_battlefield", 0.70
    if cx <= 0.24 and 0.22 <= cy <= 0.78:
        return "opponent_a_battlefield", 0.60
    if cx >= 0.76 and 0.22 <= cy <= 0.78:
        return "opponent_c_battlefield", 0.60
    if cy <= 0.32:
        return "opponent_b_battlefield", 0.62
    return "unknown_public_battlefield", 0.42


def _guess_zone_from_calibration(
    image_width: int,
    image_height: int,
    bbox: tuple[int, int, int, int],
    calibration: dict[str, Any],
) -> tuple[str, float] | None:
    x1, y1, x2, y2 = bbox
    cx = (x1 + x2) / 2
    cy = (y1 + y2) / 2
    matches: list[tuple[float, str, float]] = []
    for raw_zone in calibration.get("zones", []):
        if not isinstance(raw_zone, dict):
            continue
        raw_bbox = raw_zone.get("bbox")
        if not isinstance(raw_bbox, list) or len(raw_bbox) != 4:
            continue
        zx1, zy1, zx2, zy2 = _zone_bbox_pixels(
            raw_bbox,
            image_width,
            image_height,
            str(raw_zone.get("units") or calibration.get("units") or ""),
        )
        if zx1 <= cx <= zx2 and zy1 <= cy <= zy2:
            area = max((zx2 - zx1) * (zy2 - zy1), 1.0)
            matches.append((area, str(raw_zone.get("zone", "unknown")), float(raw_zone.get("confidence", 0.9))))
    if not matches:
        return None
    _, zone, confidence = sorted(matches, key=lambda item: item[0])[0]
    return zone, confidence


def _zone_bbox_pixels(
    bbox: list[Any],
    image_width: int,
    image_height: int,
    units: str,
) -> tuple[float, float, float, float]:
    values = [float(value) for value in bbox]
    use_relative = units.lower() == "relative" or all(0.0 <= value <= 1.0 for value in values)
    if use_relative:
        return (
            values[0] * image_width,
            values[1] * image_height,
            values[2] * image_width,
            values[3] * image_height,
        )
    return tuple(values)  # type: ignore[return-value]


def _analyze_tts_screenshot(
    image_path: str | Path,
    calibration: dict[str, Any] | None = None,
) -> list[VisionDetection]:
    path = Path(image_path)
    if not path.exists():
        raise FileNotFoundError(path)

    try:
        from PIL import Image
    except Exception as exc:  # pragma: no cover - depends on local install
        raise RuntimeError("Pillow is required for screenshot analysis.") from exc

    with Image.open(path) as image:
        width, height = image.size
    detections = _detect_card_regions_with_cv2(path, width, height, calibration=calibration)
    if detections:
        return detections

    return [
        VisionDetection(
            label="unknown_board_state",
            confidence=0.15,
            bbox=(0, 0, width, height),
            notes="截图已读取，但没有检测到稳定的卡牌矩形。请调整 TTS 视角或先使用 JSON 局面输入。",
        )
    ]


def _write_crops(image: Any, detections: list[VisionDetection], crop_dir: Path) -> list[VisionDetection]:
    enriched: list[VisionDetection] = []
    for index, detection in enumerate(detections, start=1):
        if detection.label != "possible_card_region" or not detection.bbox:
            enriched.append(detection)
            continue
        zone = detection.zone or "unknown"
        crop_name = f"card_{index:03d}_{_safe_slug(zone)}.png"
        crop_path = crop_dir / crop_name
        image.crop(detection.bbox).save(crop_path)
        enriched.append(
            VisionDetection(
                label=detection.label,
                confidence=detection.confidence,
                bbox=detection.bbox,
                zone=zone,
                zone_confidence=detection.zone_confidence,
                crop_path=str(crop_path),
                notes=detection.notes,
            )
        )
    return enriched


def _annotation_detection(detection: VisionDetection, index: int) -> dict[str, Any]:
    status = "needs_card_name" if detection.label == "possible_card_region" else "low_confidence_review"
    payload = detection.to_dict()
    payload.update(
        {
            "id": f"card_{index:03d}",
            "card_name": "",
            "review_status": status,
        }
    )
    return payload


def _write_annotation_csv(path: Path, detections: list[VisionDetection]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "id",
                "card_name",
                "zone",
                "zone_confidence",
                "confidence",
                "bbox",
                "crop_path",
                "review_status",
                "notes",
            ],
        )
        writer.writeheader()
        for index, detection in enumerate(detections, start=1):
            row = _annotation_detection(detection, index)
            writer.writerow(
                {
                    "id": row["id"],
                    "card_name": row["card_name"],
                    "zone": row["zone"],
                    "zone_confidence": row["zone_confidence"],
                    "confidence": row["confidence"],
                    "bbox": json.dumps(row["bbox"]),
                    "crop_path": row["crop_path"],
                    "review_status": row["review_status"],
                    "notes": row["notes"],
                }
            )


def _safe_slug(value: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", value.strip().lower()).strip("_")
    return slug or "unknown"


def _detect_card_regions_with_cv2(
    path: Path,
    width: int,
    height: int,
    calibration: dict[str, Any] | None = None,
) -> list[VisionDetection]:
    try:
        import cv2
        import numpy as np
    except Exception:
        return []

    image = cv2.imread(str(path))
    if image is None:
        return []

    max_side = max(width, height)
    scale = 1.0
    if max_side > 1400:
        scale = 1400 / max_side
        image = cv2.resize(image, (int(width * scale), int(height * scale)))

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(gray, 50, 150)
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    scaled_width = image.shape[1]
    scaled_height = image.shape[0]
    image_area = scaled_width * scaled_height
    boxes: list[tuple[int, int, int, int, float]] = []

    for contour in contours:
        area = cv2.contourArea(contour)
        if area < image_area * 0.001 or area > image_area * 0.18:
            continue
        x, y, w, h = cv2.boundingRect(contour)
        if w < 18 or h < 18:
            continue
        ratio = w / max(h, 1)
        upright_card = 0.52 <= ratio <= 0.82
        sideways_card = 1.18 <= ratio <= 1.9
        if not (upright_card or sideways_card):
            continue
        rectangularity = area / max(w * h, 1)
        if rectangularity < 0.45:
            continue
        boxes.append((x, y, w, h, float(rectangularity)))

    boxes = _dedupe_boxes(boxes)
    detections: list[VisionDetection] = []
    for x, y, w, h, rectangularity in boxes[:40]:
        original_box = (
            int(x / scale),
            int(y / scale),
            int((x + w) / scale),
            int((y + h) / scale),
        )
        confidence = min(0.55, 0.25 + rectangularity * 0.35)
        zone, zone_confidence = guess_tts_zone(width, height, original_box, calibration=calibration)
        detections.append(
            VisionDetection(
                label="possible_card_region",
                confidence=confidence,
                bbox=original_box,
                zone=zone,
                zone_confidence=zone_confidence,
                notes="疑似卡牌区域；尚未识别卡名。",
            )
        )
    return detections


def _dedupe_boxes(boxes: list[tuple[int, int, int, int, float]]) -> list[tuple[int, int, int, int, float]]:
    boxes = sorted(boxes, key=lambda box: box[2] * box[3], reverse=True)
    kept: list[tuple[int, int, int, int, float]] = []
    for box in boxes:
        if all(_iou(box, kept_box) < 0.35 for kept_box in kept):
            kept.append(box)
    return kept


def _iou(a: tuple[int, int, int, int, float], b: tuple[int, int, int, int, float]) -> float:
    ax1, ay1, aw, ah, _ = a
    bx1, by1, bw, bh, _ = b
    ax2, ay2 = ax1 + aw, ay1 + ah
    bx2, by2 = bx1 + bw, by1 + bh
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    union = aw * ah + bw * bh - inter
    return inter / max(union, 1)
