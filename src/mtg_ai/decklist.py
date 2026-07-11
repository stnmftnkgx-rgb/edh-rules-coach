from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import re


COUNTED_CARD = re.compile(r"^\s*(?P<count>\d+)x?\s+(?P<name>.+?)\s*$", re.IGNORECASE)


@dataclass(slots=True)
class Decklist:
    name: str
    commanders: list[str] = field(default_factory=list)
    mainboard: list[tuple[int, str]] = field(default_factory=list)

    @property
    def card_count(self) -> int:
        return sum(count for count, _ in self.mainboard) + sum(1 for _ in self.commanders)

    def all_card_names(self) -> list[str]:
        cards = list(self.commanders)
        for count, name in self.mainboard:
            cards.extend([name] * count)
        return cards


def parse_decklist_text(text: str, name: str = "deck") -> Decklist:
    deck = Decklist(name=name)
    section = "mainboard"

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or line.startswith("//"):
            continue

        lower = line.lower().rstrip(":")
        if lower in {"commander", "commanders"}:
            section = "commander"
            continue
        if lower in {"deck", "main", "mainboard"}:
            section = "mainboard"
            continue

        match = COUNTED_CARD.match(line)
        if match:
            count = int(match.group("count"))
            card_name = match.group("name").strip()
        else:
            count = 1
            card_name = line

        if section == "commander":
            deck.commanders.extend([card_name] * count)
        else:
            deck.mainboard.append((count, card_name))

    return deck


def load_decklist(path: str | Path) -> Decklist:
    deck_path = Path(path)
    return parse_decklist_text(deck_path.read_text(encoding="utf-8"), name=deck_path.stem)


def load_deck_folder(path: str | Path) -> list[Decklist]:
    folder = Path(path)
    decks: list[Decklist] = []
    for deck_path in sorted(folder.glob("*.txt")):
        decks.append(load_decklist(deck_path))
    return decks

