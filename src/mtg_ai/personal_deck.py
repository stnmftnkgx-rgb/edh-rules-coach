from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

from .card_db import CardDatabase, DeckValidationResult, normalize_name
from .decklist import Decklist, load_decklist
from .forge_adapter import export_deck_to_forge, safe_filename


BASIC_LAND_NAMES = {
    "forest",
    "island",
    "mountain",
    "plains",
    "swamp",
    "wastes",
    "snow-covered forest",
    "snow-covered island",
    "snow-covered mountain",
    "snow-covered plains",
    "snow-covered swamp",
}


@dataclass(slots=True)
class EDHDeckSanity:
    deck_name: str
    card_count: int
    commander_count: int
    mainboard_count: int
    duplicate_non_singletons: list[str]
    commander_color_identity: list[str]
    off_color_cards: list[str]
    color_identity_source: str
    notes: list[str]

    @property
    def card_count_ok(self) -> bool:
        return self.card_count == 100

    @property
    def commander_count_ok(self) -> bool:
        return self.commander_count in {1, 2}

    @property
    def singleton_ok(self) -> bool:
        return not self.duplicate_non_singletons

    @property
    def color_identity_ok(self) -> bool:
        return not self.off_color_cards

    @property
    def ok(self) -> bool:
        return (
            self.card_count_ok
            and self.commander_count_ok
            and self.singleton_ok
            and self.color_identity_ok
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "deck_name": self.deck_name,
            "card_count": self.card_count,
            "mainboard_count": self.mainboard_count,
            "commander_count": self.commander_count,
            "card_count_ok": self.card_count_ok,
            "commander_count_ok": self.commander_count_ok,
            "singleton_ok": self.singleton_ok,
            "color_identity_ok": self.color_identity_ok,
            "commander_color_identity": self.commander_color_identity,
            "off_color_cards": self.off_color_cards,
            "color_identity_source": self.color_identity_source,
            "duplicate_non_singletons": self.duplicate_non_singletons,
            "notes": self.notes,
            "ok": self.ok,
        }


def validate_edh_sanity(deck: Decklist, db: CardDatabase | None = None) -> EDHDeckSanity:
    counts: dict[str, int] = {}
    display_names: dict[str, str] = {}
    for commander in deck.commanders:
        key = normalize_name(commander)
        counts[key] = counts.get(key, 0) + 1
        display_names.setdefault(key, commander)
    for count, card_name in deck.mainboard:
        key = normalize_name(card_name)
        counts[key] = counts.get(key, 0) + count
        display_names.setdefault(key, card_name)

    duplicate_non_singletons: list[str] = []
    for key, count in sorted(counts.items(), key=lambda item: display_names[item[0]]):
        if count <= 1 or _is_singleton_exempt(key, display_names[key], db):
            continue
        duplicate_non_singletons.append(f"{display_names[key]} x{count}")

    commander_identity, identity_source = _commander_color_identity(deck, db)
    off_color_cards = _off_color_cards(deck, commander_identity, db)

    notes: list[str] = []
    if deck.card_count != 100:
        notes.append("EDH/Commander 通常需要主牌加指挥官合计 100 张。")
    if len(deck.commanders) not in {1, 2}:
        notes.append("Commander 区通常需要 1 张指挥官；搭档或背景等特殊构筑可能是 2 张。")
    if duplicate_non_singletons:
        notes.append("除基本地或牌面允许外，Commander 通常只能放 1 张同名牌。")
    if off_color_cards:
        notes.append("有牌的颜色身份不在 commander 颜色身份内。")
    if db and identity_source == "colors_fallback":
        notes.append("本地卡牌索引缺少完整 color_identity 字段，本次颜色身份校验使用 colors 兜底，建议重建卡牌索引。")

    return EDHDeckSanity(
        deck_name=deck.name,
        card_count=deck.card_count,
        commander_count=len(deck.commanders),
        mainboard_count=sum(count for count, _ in deck.mainboard),
        duplicate_non_singletons=duplicate_non_singletons,
        commander_color_identity=commander_identity,
        off_color_cards=off_color_cards,
        color_identity_source=identity_source,
        notes=notes,
    )


def prepare_personal_deck(
    deck_path: str | Path,
    db_path: str | Path,
    out_dir: str | Path,
    forge_out_dir: str | Path,
    opponent_deck_dir: str | Path,
    strict: bool = False,
) -> dict[str, Any]:
    deck_file = Path(deck_path)
    db = CardDatabase.load(db_path)
    deck = load_decklist(deck_file)
    validation = db.validate_deck(deck)
    sanity = validate_edh_sanity(deck, db)

    forge_deck = export_deck_to_forge(deck, forge_out_dir)
    opponent_decks = _first_opponent_decks(opponent_deck_dir, count=3)
    ready = validation.ok and sanity.ok and len(opponent_decks) == 3
    blocking_issues = _blocking_issues(validation, sanity, opponent_decks)
    if strict and blocking_issues:
        raise ValueError("Personal deck is not ready for training: " + "; ".join(blocking_issues))

    output_dir = Path(out_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / f"{safe_filename(deck.name)}_personal_deck_manifest.json"
    smoke_log = output_dir / f"{safe_filename(deck.name)}_forge_smoke.log"
    training_rows = output_dir / f"{safe_filename(deck.name)}_training.jsonl"
    snapshots = output_dir / f"{safe_filename(deck.name)}_states.jsonl"
    personal_training_out = output_dir / f"{safe_filename(deck.name)}_personal_training"

    manifest = {
        "deck": {
            "name": deck.name,
            "source": str(deck_file),
            "commanders": deck.commanders,
            "mainboard": _mainboard_manifest(deck),
            "known_card_names": _known_card_names(deck),
            "card_count": deck.card_count,
            "known_deck": True,
        },
        "validation": validation.to_dict(),
        "edh_sanity": sanity.to_dict(),
        "forge_deck": str(forge_deck),
        "opponent_model": {
            "known_deck": False,
            "note": "训练/推荐时把另外三家当作未知牌表；这里只用内置 deck 作为自博弈占位对手。",
            "forge_decks": [str(path) for path in opponent_decks],
        },
        "ready_for_training": ready,
        "blocking_issues": blocking_issues,
        "commands": {
            "export_builtin_opponents": (
                "python -m mtg_ai export-forge-decks "
                "--folder data\\decks\\builtin "
                "--out-dir data\\decks\\forge\\builtin"
            ),
            "forge_smoke": _forge_smoke_command(forge_deck, opponent_decks, smoke_log),
            "log_to_training": (
                f'python -m mtg_ai forge-log-to-training --log "{smoke_log}" --out "{training_rows}"'
            ),
            "log_to_states": (
                f'python -m mtg_ai forge-log-to-states --log "{smoke_log}" --out "{snapshots}"'
            ),
            "train_state_policy": (
                'python -m mtg_ai train-forge-state-policy '
                f'--snapshots "{snapshots}" '
                "--out models\\forge_state_policy_personal.json "
                "--report runs\\forge_state_policy_personal_train_report.json"
            ),
            "personal_training_dry_run": (
                f'python -m mtg_ai personal-training-pipeline --manifest "{manifest_path}" '
                f'--out-dir "{personal_training_out}" --games 1 --dry-run'
            ),
            "personal_training_run": (
                f'python -m mtg_ai personal-training-pipeline --manifest "{manifest_path}" '
                f'--out-dir "{personal_training_out}" --games 1'
            ),
        },
        "manifest": str(manifest_path),
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def _mainboard_manifest(deck: Decklist) -> list[dict[str, Any]]:
    return [{"count": count, "name": name} for count, name in deck.mainboard]


def _known_card_names(deck: Decklist) -> list[str]:
    names: dict[str, str] = {}
    for name in deck.all_card_names():
        names.setdefault(normalize_name(name), name)
    return [names[key] for key in sorted(names)]


def _is_singleton_exempt(key: str, display_name: str, db: CardDatabase | None) -> bool:
    if key in BASIC_LAND_NAMES:
        return True
    record = db.lookup(display_name) if db else None
    if not record:
        return False
    type_line = record.type_line.lower()
    oracle_text = record.oracle_text.lower()
    return (
        "basic" in type_line
        or "a deck can have any number of cards named" in oracle_text
        or "a deck can have up to" in oracle_text
    )


def _first_opponent_decks(opponent_deck_dir: str | Path, count: int) -> list[Path]:
    folder = Path(opponent_deck_dir)
    if not folder.exists():
        return []
    return sorted(folder.glob("*.dck"))[:count]


def _blocking_issues(
    validation: DeckValidationResult,
    sanity: EDHDeckSanity,
    opponent_decks: list[Path],
) -> list[str]:
    issues: list[str] = []
    if validation.missing:
        issues.append("牌表里有本地卡牌数据库找不到的牌名。")
    if validation.not_commander_legal:
        issues.append("牌表里有 Commander 不合法的牌。")
    if not sanity.card_count_ok:
        issues.append("牌表不是 100 张 EDH/Commander 构筑。")
    if not sanity.commander_count_ok:
        issues.append("Commander 区数量不是 1 或 2。")
    if not sanity.singleton_ok:
        issues.append("牌表存在非基本地/非特许同名牌重复。")
    if not sanity.color_identity_ok:
        issues.append("牌表里有超出 commander 颜色身份的牌。")
    if len(opponent_decks) < 3:
        issues.append("Forge 内置对手 deck 少于 3 套，请先导出 builtin Forge deck。")
    return issues


def _commander_color_identity(deck: Decklist, db: CardDatabase | None) -> tuple[list[str], str]:
    if not db:
        return [], "unavailable"
    colors: set[str] = set()
    used_full_identity = True
    for commander in deck.commanders:
        record = db.lookup(commander)
        if not record:
            continue
        identity = _record_color_identity(record)
        if record.color_identity is None:
            used_full_identity = False
        colors.update(identity)
    source = "color_identity" if used_full_identity else "colors_fallback"
    return sorted(colors), source


def _off_color_cards(deck: Decklist, commander_identity: list[str], db: CardDatabase | None) -> list[str]:
    if not db:
        return []
    allowed = set(commander_identity)
    off_color: list[str] = []
    for count, card_name in deck.mainboard:
        record = db.lookup(card_name)
        if not record:
            continue
        identity = set(_record_color_identity(record))
        extra = sorted(identity - allowed)
        if extra:
            suffix = f" x{count}" if count > 1 else ""
            off_color.append(f"{card_name}{suffix} ({''.join(extra)})")
    return off_color


def _record_color_identity(record: Any) -> list[str]:
    identity = record.color_identity
    if identity is None:
        identity = record.colors or []
    return sorted(str(color) for color in identity)


def _forge_smoke_command(personal_deck: Path, opponent_decks: list[Path], smoke_log: Path) -> str:
    decks = [personal_deck, *opponent_decks[:3]]
    deck_args = " ".join(f'--deck "{deck}"' for deck in decks)
    return (
        f"python -m mtg_ai forge-sim {deck_args} "
        f'--games 1 --format commander --out "{smoke_log}" --verbose'
    )
