from __future__ import annotations

import csv
from dataclasses import dataclass
import json
from pathlib import Path
import re
from shutil import copyfile
from typing import Any
from urllib.request import Request, urlopen

from .card_db import CardDatabase, normalize_name
from .decklist import load_decklist
from .state_template import load_tts_annotation_rows


HASH_SIZE = 8
SIGNATURE_SIZE = 8


@dataclass(slots=True)
class ImageMatch:
    name: str
    confidence: float
    distance: float
    hash_distance: int
    image_path: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "confidence": round(self.confidence, 3),
            "distance": round(self.distance, 4),
            "hash_distance": self.hash_distance,
            "image_path": self.image_path,
        }


def build_personal_card_image_cache(
    manifest_path: str | Path,
    db_path: str | Path,
    out_path: str | Path,
    image_dir: str | Path | None = None,
    max_cards: int | None = None,
    force: bool = False,
) -> Path:
    manifest_file = Path(manifest_path)
    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    names = _known_deck_names_from_manifest(manifest)
    if max_cards is not None:
        names = names[:max_cards]

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    images = Path(image_dir) if image_dir else out.with_suffix("").parent / f"{out.stem}_images"
    images.mkdir(parents=True, exist_ok=True)

    db = CardDatabase.load(db_path)
    entries: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []
    for name in names:
        record = db.lookup(name)
        if not record:
            errors.append({"name": name, "error": "card_not_found_in_local_db"})
            continue
        if not record.image_uri:
            errors.append({"name": name, "error": "missing_image_uri"})
            continue
        image_path = images / f"{_safe_slug(name)}.jpg"
        try:
            if force or not image_path.exists():
                _fetch_image(record.image_uri, image_path)
            fingerprint = image_fingerprint(image_path)
            entries.append(
                {
                    "name": record.name,
                    "source_name": name,
                    "image_uri": record.image_uri,
                    "image_path": str(image_path),
                    "dhash": fingerprint["dhash"],
                    "signature": fingerprint["signature"],
                }
            )
        except Exception as exc:  # pragma: no cover - network/filesystem dependent
            errors.append({"name": name, "error": str(exc)})

    payload = {
        "source": "personal_card_image_cache",
        "personal_manifest": str(manifest_file),
        "card_count": len(entries),
        "image_dir": str(images),
        "entries": entries,
        "errors": errors,
        "notes": [
            "This cache is limited to the known personal decklist, so crop matching should not be used for unknown opponent hands.",
            "TTS crop matching is a helper, not a rules source. Keep low-confidence suggestions unfilled.",
        ],
    }
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return out


def suggest_tts_card_names(
    annotations_path: str | Path,
    cache_path: str | Path,
    out_path: str | Path,
    csv_path: str | Path | None = None,
    top_k: int = 3,
    fill_threshold: float | None = None,
) -> Path:
    annotation_file = Path(annotations_path)
    cache = json.loads(Path(cache_path).read_text(encoding="utf-8"))
    rows = load_tts_annotation_rows(annotation_file)
    entries = list(cache.get("entries", []))
    updated_rows: list[dict[str, Any]] = []

    for row in rows:
        updated = dict(row)
        crop_path = str(updated.get("crop_path") or "").strip()
        matches: list[ImageMatch] = []
        if crop_path and Path(crop_path).exists():
            matches = match_crop_to_cache(crop_path, entries, top_k=top_k)
            updated["suggestion_status"] = "matched" if matches else "no_match"
        else:
            updated["suggestion_status"] = "missing_crop"

        candidates = [match.to_dict() for match in matches]
        updated["candidate_names"] = candidates
        if candidates:
            best = candidates[0]
            updated["suggested_card_name"] = best["name"]
            updated["suggestion_confidence"] = best["confidence"]
            updated["suggestion_distance"] = best["distance"]
            if (
                fill_threshold is not None
                and not str(updated.get("card_name") or "").strip()
                and _can_auto_fill_zone(str(updated.get("zone") or ""))
                and float(best["confidence"]) >= fill_threshold
            ):
                updated["card_name"] = best["name"]
                updated["review_status"] = "auto_filled_from_image_cache"
        else:
            updated.setdefault("suggested_card_name", "")
            updated.setdefault("suggestion_confidence", 0.0)
            updated.setdefault("suggestion_distance", 1.0)
        updated_rows.append(updated)

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = _updated_annotation_payload(annotation_file, updated_rows)
    payload.update(
        {
            "source": "tts_card_name_suggestions",
            "input_annotations": str(annotation_file),
            "image_cache": str(cache_path),
            "top_k": top_k,
            "fill_threshold": fill_threshold,
        }
    )
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    if csv_path:
        _write_suggestions_csv(Path(csv_path), updated_rows)
    return out


def match_crop_to_cache(
    crop_path: str | Path,
    entries: list[dict[str, Any]],
    top_k: int = 3,
) -> list[ImageMatch]:
    try:
        from PIL import Image
    except Exception as exc:  # pragma: no cover - depends on local install
        raise RuntimeError("Pillow is required for card image matching.") from exc

    crop_file = Path(crop_path)
    with Image.open(crop_file) as image:
        crop_fingerprints = [fingerprint_pil_image(image.rotate(angle, expand=True)) for angle in (0, 90, 180, 270)]

    matches: list[ImageMatch] = []
    for entry in entries:
        if not entry.get("dhash"):
            continue
        best_distance = 1.0
        best_hash_distance = HASH_SIZE * HASH_SIZE
        for fingerprint in crop_fingerprints:
            distance, hash_distance = _fingerprint_distance(fingerprint, entry)
            if distance < best_distance:
                best_distance = distance
                best_hash_distance = hash_distance
        confidence = max(0.0, min(1.0, 1.0 - best_distance))
        matches.append(
            ImageMatch(
                name=str(entry.get("name", "")),
                confidence=confidence,
                distance=best_distance,
                hash_distance=best_hash_distance,
                image_path=str(entry.get("image_path", "")),
            )
        )

    matches.sort(key=lambda match: (match.distance, match.hash_distance, match.name))
    return matches[:top_k]


def image_fingerprint(path: str | Path) -> dict[str, Any]:
    try:
        from PIL import Image
    except Exception as exc:  # pragma: no cover - depends on local install
        raise RuntimeError("Pillow is required for card image hashing.") from exc

    with Image.open(path) as image:
        return fingerprint_pil_image(image)


def fingerprint_pil_image(image: Any) -> dict[str, Any]:
    rgb = image.convert("RGB")
    gray = rgb.convert("L").resize((HASH_SIZE + 1, HASH_SIZE))
    pixels = _image_pixels(gray)
    bits = []
    for row in range(HASH_SIZE):
        offset = row * (HASH_SIZE + 1)
        for col in range(HASH_SIZE):
            bits.append(1 if pixels[offset + col] > pixels[offset + col + 1] else 0)
    dhash_int = 0
    for bit in bits:
        dhash_int = (dhash_int << 1) | bit

    signature_image = rgb.resize((SIGNATURE_SIZE, SIGNATURE_SIZE))
    signature: list[int] = []
    for red, green, blue in _image_pixels(signature_image):
        signature.extend([int(red), int(green), int(blue)])

    return {
        "dhash": f"{dhash_int:016x}",
        "signature": signature,
    }


def _image_pixels(image: Any) -> list[Any]:
    if hasattr(image, "get_flattened_data"):
        return list(image.get_flattened_data())
    return list(image.getdata())


def _fingerprint_distance(fingerprint: dict[str, Any], entry: dict[str, Any]) -> tuple[float, int]:
    hash_distance = _hamming_hex(str(fingerprint["dhash"]), str(entry["dhash"]))
    hash_norm = hash_distance / max(HASH_SIZE * HASH_SIZE, 1)
    signature = list(fingerprint.get("signature") or [])
    entry_signature = list(entry.get("signature") or [])
    if signature and entry_signature and len(signature) == len(entry_signature):
        color_norm = sum(abs(int(a) - int(b)) for a, b in zip(signature, entry_signature)) / (len(signature) * 255)
        return 0.6 * hash_norm + 0.4 * color_norm, hash_distance
    return hash_norm, hash_distance


def _hamming_hex(left: str, right: str) -> int:
    return (int(left, 16) ^ int(right, 16)).bit_count()


def _fetch_image(uri: str, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if uri.startswith(("http://", "https://")):
        request = Request(uri, headers={"User-Agent": "edh-rules-coach/0.1 (+https://github.com/stnmftnkgx-rgb/edh-rules-coach)"})
        with urlopen(request, timeout=60) as response:
            out_path.write_bytes(response.read())
        return
    copyfile(Path(uri), out_path)


def _updated_annotation_payload(annotation_file: Path, rows: list[dict[str, Any]]) -> dict[str, Any]:
    if annotation_file.suffix.lower() == ".csv":
        return {"detections": rows}
    data = json.loads(annotation_file.read_text(encoding="utf-8-sig"))
    if isinstance(data, list):
        return {"detections": rows}
    payload = dict(data)
    payload["detections"] = rows
    return payload


def _write_suggestions_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    base_fields = [
        "id",
        "card_name",
        "suggested_card_name",
        "suggestion_confidence",
        "suggestion_distance",
        "zone",
        "zone_confidence",
        "confidence",
        "crop_path",
        "review_status",
        "suggestion_status",
        "candidate_names",
        "notes",
    ]
    extra_fields = sorted({key for row in rows for key in row if key not in base_fields})
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=[*base_fields, *extra_fields])
        writer.writeheader()
        for row in rows:
            csv_row = dict(row)
            csv_row["candidate_names"] = json.dumps(row.get("candidate_names", []), ensure_ascii=False)
            writer.writerow({field: csv_row.get(field, "") for field in writer.fieldnames or []})


def _can_auto_fill_zone(zone: str) -> bool:
    key = zone.strip().lower().replace("-", "_").replace(" ", "_")
    return key in {
        "you_hand",
        "your_hand",
        "hand",
        "you_battlefield",
        "your_battlefield",
        "you_board",
        "you_graveyard",
        "your_graveyard",
        "graveyard",
    }


def _known_deck_names_from_manifest(manifest: dict[str, Any]) -> list[str]:
    deck = manifest.get("deck", {})
    manifest_names = deck.get("known_card_names") or []
    names = [str(name) for name in manifest_names if str(name).strip()]
    if not names and deck.get("source") and Path(str(deck["source"])).exists():
        names = load_decklist(str(deck["source"])).all_card_names()
    unique: dict[str, str] = {}
    for name in names:
        unique.setdefault(normalize_name(name), name)
    return [unique[key] for key in sorted(unique)]


def _safe_slug(value: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", value.strip().lower()).strip("_")
    return slug or "card"
