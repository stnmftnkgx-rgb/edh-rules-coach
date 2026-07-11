from __future__ import annotations

import json
from pathlib import Path
import re
from urllib.request import Request, urlopen


SCRYFALL_BULK_DATA_URL = "https://api.scryfall.com/bulk-data"
MTGJSON_ALL_PRINTINGS_URL = "https://mtgjson.com/api/v5/AllPrintings.json"


def download_url(url: str, out_path: str | Path, timeout: int = 60) -> Path:
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    request = Request(
        url,
        headers={
            "User-Agent": "edh-rules-coach/0.1 (+https://github.com/stnmftnkgx-rgb/edh-rules-coach)",
            "Accept": "application/json,*/*",
        },
    )
    with urlopen(request, timeout=timeout) as response:
        path.write_bytes(response.read())
    return path


def fetch_scryfall_bulk_index(out_path: str | Path) -> Path:
    return download_url(SCRYFALL_BULK_DATA_URL, out_path)


def find_scryfall_default_cards_url(index_path: str | Path) -> str:
    data = json.loads(Path(index_path).read_text(encoding="utf-8"))
    for item in data.get("data", []):
        if item.get("type") == "default_cards":
            return str(item["download_uri"])
    raise ValueError("Scryfall bulk index did not contain default_cards.")


def build_name_index(cards_json_path: str | Path, out_path: str | Path) -> Path:
    cards = json.loads(Path(cards_json_path).read_text(encoding="utf-8"))
    index: dict[str, dict] = {}
    for card in cards:
        name = card.get("name")
        if not name:
            continue
        entry = {
            "name": name,
            "mana_value": card.get("cmc", 0),
            "types": _extract_types(card.get("type_line", "")),
            "colors": card.get("colors", []),
            "color_identity": card.get("color_identity", card.get("colors", [])),
            "oracle_text": card.get("oracle_text", ""),
            "type_line": card.get("type_line", ""),
            "layout": card.get("layout", ""),
            "legalities": card.get("legalities", {}),
            "image_uri": _best_image_uri(card),
        }
        index[_normalize_name(name)] = entry

        for face in card.get("card_faces", []) or []:
            face_name = face.get("name")
            if not face_name:
                continue
            face_entry = {
                **entry,
                "name": face_name,
                "mana_value": face.get("cmc", card.get("cmc", 0)),
                "types": _extract_types(face.get("type_line", card.get("type_line", ""))),
                "colors": face.get("colors", card.get("colors", [])),
                "color_identity": card.get("color_identity", face.get("colors", card.get("colors", []))),
                "oracle_text": face.get("oracle_text", card.get("oracle_text", "")),
                "type_line": face.get("type_line", card.get("type_line", "")),
                "image_uri": _best_image_uri(face) or entry["image_uri"],
                "parent_name": name,
            }
            index[_normalize_name(face_name)] = face_entry
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(index, ensure_ascii=False, indent=2), encoding="utf-8")
    return out


def _extract_types(type_line: str) -> list[str]:
    before_dash = re.split(r"\s*(?:\u2014|//)\s*", type_line, maxsplit=1)[0]
    return [part.strip() for part in before_dash.split() if part.strip()]


def _normalize_name(name: str) -> str:
    return " ".join(
        name.lower()
        .replace("\u2019", "'")
        .replace("\u2018", "'")
        .replace("\u201c", '"')
        .replace("\u201d", '"')
        .split()
    )


def _best_image_uri(card: dict) -> str:
    image_uris = card.get("image_uris") or {}
    for key in ("normal", "large", "small", "png"):
        if image_uris.get(key):
            return str(image_uris[key])
    return ""
