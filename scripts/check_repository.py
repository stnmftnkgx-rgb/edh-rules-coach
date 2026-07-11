from __future__ import annotations

from pathlib import Path
import re
import sys


ROOT = Path(__file__).resolve().parents[1]
MAX_FILE_SIZE = 10 * 1024 * 1024
SKIP_DIRS = {".git", ".venv", "venv", "__pycache__", ".pytest_cache"}
FORBIDDEN_DIRS = {
    Path("tools/forge-src"),
    Path("tools/forge-release"),
    Path("tools/forge-bridge/classes"),
    Path("data/decks/personal"),
    Path("data/screenshots"),
    Path("data/card_images"),
}
FORBIDDEN_SUFFIXES = {".jar", ".exe", ".pfx", ".pem", ".key"}
TEXT_SUFFIXES = {
    ".cff",
    ".cfg",
    ".ini",
    ".java",
    ".json",
    ".md",
    ".ps1",
    ".py",
    ".toml",
    ".txt",
    ".yaml",
    ".yml",
}


def iter_files():
    for path in ROOT.rglob("*"):
        if not path.is_file():
            continue
        relative = path.relative_to(ROOT)
        if any(part in SKIP_DIRS for part in relative.parts):
            continue
        yield path, relative


def main() -> int:
    problems: list[str] = []
    private_root = "E:" + "\\" + "mtg_ai_coach"
    secret_patterns = [
        re.compile("sk-" + r"[A-Za-z0-9_-]{20,}"),
        re.compile(r"(?i)(api[_-]?key|password|client[_-]?secret)\s*[:=]\s*['\"][^'\"]{8,}"),
        re.compile("BEGIN " + r"(?:RSA |EC |OPENSSH )?PRIVATE KEY"),
    ]

    for forbidden in FORBIDDEN_DIRS:
        if (ROOT / forbidden).exists():
            problems.append(f"forbidden directory exists: {forbidden}")

    for path, relative in iter_files():
        if path.stat().st_size > MAX_FILE_SIZE:
            problems.append(f"file exceeds 10 MiB: {relative}")
        if path.suffix.lower() in FORBIDDEN_SUFFIXES:
            problems.append(f"forbidden binary or key file: {relative}")
        if path.suffix.lower() not in TEXT_SUFFIXES and path.name not in {
            ".gitattributes",
            ".gitignore",
            "LICENSE",
        }:
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            problems.append(f"text file is not UTF-8: {relative}")
            continue
        if private_root.lower() in text.lower():
            problems.append(f"private hard-coded project path: {relative}")
        for pattern in secret_patterns:
            if pattern.search(text):
                problems.append(f"possible secret material: {relative}")
                break

    if problems:
        print("Repository hygiene check failed:")
        for problem in sorted(set(problems)):
            print(f"- {problem}")
        return 1

    print("Repository hygiene check passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
