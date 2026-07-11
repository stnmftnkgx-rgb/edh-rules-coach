from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
from typing import Any

from .decklist import Decklist, load_deck_folder, load_decklist


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_FORGE_HOME = PROJECT_ROOT / "tools" / "forge-release" / "forge-2.0.12"
DEFAULT_FORGE_JAR = DEFAULT_FORGE_HOME / "forge-gui-desktop-2.0.12-jar-with-dependencies.jar"


@dataclass(slots=True)
class ForgeRuntime:
    home: Path = DEFAULT_FORGE_HOME
    jar: Path = DEFAULT_FORGE_JAR

    @classmethod
    def discover(cls, home: str | Path | None = None) -> "ForgeRuntime":
        forge_home = Path(home) if home else DEFAULT_FORGE_HOME
        jars = sorted(forge_home.glob("forge-gui-desktop-*-jar-with-dependencies.jar"))
        jar = jars[0] if jars else forge_home / DEFAULT_FORGE_JAR.name
        return cls(home=forge_home, jar=jar)

    @property
    def exists(self) -> bool:
        return self.home.exists() and self.jar.exists()

    def status(self) -> dict[str, Any]:
        return {
            "home": str(self.home),
            "jar": str(self.jar),
            "home_exists": self.home.exists(),
            "jar_exists": self.jar.exists(),
            "forge_cmd_exists": (self.home / "forge.cmd").exists(),
            "sim_mode_known": self.jar.exists(),
        }


def export_deck_to_forge(deck: Decklist, out_dir: str | Path) -> Path:
    out_folder = Path(out_dir)
    out_folder.mkdir(parents=True, exist_ok=True)
    out_path = out_folder / f"{safe_filename(deck.name)}.dck"
    lines = [
        "[metadata]",
        f"Name={deck.name}",
    ]
    if deck.commanders:
        lines.append("[Commander]")
        for commander in deck.commanders:
            lines.append(f"1 {commander}")
    lines.append("[Main]")
    for count, card_name in deck.mainboard:
        lines.append(f"{count} {card_name}")
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


def export_deck_folder_to_forge(src_dir: str | Path, out_dir: str | Path) -> list[Path]:
    decks = load_deck_folder(src_dir)
    return [export_deck_to_forge(deck, out_dir) for deck in decks]


def run_forge_sim(
    deck_paths: list[str | Path],
    out_log: str | Path,
    games: int = 1,
    forge_home: str | Path | None = None,
    game_format: str = "commander",
    quiet: bool = True,
    timeout_seconds: int = 240,
) -> dict[str, Any]:
    runtime = ForgeRuntime.discover(forge_home)
    if not runtime.exists:
        raise FileNotFoundError(
            f"Forge runtime not found. Expected jar at {runtime.jar}. Run scripts/download/install Forge first."
        )
    if len(deck_paths) < 2:
        raise ValueError("Forge simulation needs at least two deck files.")

    deck_files = [Path(path).resolve() for path in deck_paths]
    missing = [str(path) for path in deck_files if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing Forge deck files: " + ", ".join(missing))

    if game_format.lower() == "commander":
        deck_dir = forge_user_deck_dir("commander")
        deck_dir.mkdir(parents=True, exist_ok=True)
        staged_files = []
        for path in deck_files:
            staged = deck_dir / path.name
            if path.resolve() != staged.resolve():
                shutil.copy2(path, staged)
            staged_files.append(staged)
        deck_names = [path.name for path in staged_files]
    else:
        deck_dir = common_parent(deck_files)
        deck_names = [path.name for path in deck_files]

    command = [
        "java",
        "-Xmx2048m",
        "-Dfile.encoding=UTF-8",
        "-jar",
        str(runtime.jar),
        "sim",
        "-D",
        str(deck_dir),
        "-n",
        str(games),
        "-f",
        game_format,
        "-d",
        *deck_names,
    ]
    if quiet:
        command.append("-q")

    proc = subprocess.run(
        command,
        cwd=str(runtime.home),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout_seconds,
        check=False,
    )

    out_path = Path(out_log)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(proc.stdout + proc.stderr, encoding="utf-8")
    output = proc.stdout + proc.stderr
    effective_returncode = proc.returncode
    if "Could not load deck" in output or "match cannot start" in output:
        effective_returncode = effective_returncode or 2
    result = {
        "returncode": effective_returncode,
        "process_returncode": proc.returncode,
        "command": command,
        "deck_dir": str(deck_dir),
        "deck_names": deck_names,
        "out_log": str(out_path),
        "summary": summarize_forge_sim_output(proc.stdout + proc.stderr),
    }
    return result


def summarize_forge_sim_output(output: str) -> dict[str, Any]:
    lines = [line.strip() for line in output.splitlines() if line.strip()]
    winner = ""
    turns = None
    for line in lines:
        outcome_turn = re.search(r"Game Outcome:\s*Turn\s+(\d+)", line, re.IGNORECASE)
        if outcome_turn:
            turns = int(outcome_turn.group(1))
        outcome_win = re.search(r"Game Outcome:\s*(.+?)\s+has won", line, re.IGNORECASE)
        if outcome_win:
            winner = outcome_win.group(1)
        result_win = re.search(r"Game Result:.*?(.+?)\s+has won", line, re.IGNORECASE)
        if result_win and not winner:
            winner = result_win.group(1)
    result_lines = [
        line
        for line in lines
        if re.search(r"\b(won|wins|winner|lost|draw|Game \d+|Match)\b", line, re.IGNORECASE)
    ]
    return {
        "line_count": len(lines),
        "winner": winner,
        "turns": turns,
        "load_failed": any("Could not load deck" in line or "match cannot start" in line for line in lines),
        "result_lines": result_lines[-20:],
        "tail": lines[-20:],
    }


def parse_forge_log(log_path: str | Path) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    current_turn: int | None = None
    current_player = ""
    current_phase = ""

    for line_no, raw_line in enumerate(Path(log_path).read_text(encoding="utf-8").splitlines(), 1):
        line = raw_line.strip()
        if not line:
            continue

        turn_match = re.match(r"Turn:\s*Turn\s+(\d+)\s+\((.+)\)", line)
        if turn_match:
            current_turn = int(turn_match.group(1))
            current_player = turn_match.group(2)
            events.append(
                _event(line_no, "turn", line, current_turn, current_player, current_phase)
            )
            continue

        phase_match = re.match(r"Phase:\s*(.+?)'s\s+(.+)", line)
        if phase_match:
            current_player = phase_match.group(1)
            current_phase = phase_match.group(2)
            events.append(
                _event(line_no, "phase", line, current_turn, current_player, current_phase)
            )
            continue

        land_match = re.match(r"Land:\s*(.+?)\s+played\s+(.+?)(?:\s+\(\d+\))?$", line)
        if land_match:
            events.append(
                _event(
                    line_no,
                    "play_land",
                    line,
                    current_turn,
                    land_match.group(1),
                    current_phase,
                    card=land_match.group(2),
                )
            )
            continue

        cast_match = re.match(r"Add To Stack:\s*(.+?)\s+cast\s+(.+)", line)
        if cast_match:
            events.append(
                _event(
                    line_no,
                    "cast_spell",
                    line,
                    current_turn,
                    cast_match.group(1),
                    current_phase,
                    card=_strip_target_suffix(cast_match.group(2)),
                )
            )
            continue

        trigger_match = re.match(r"Add To Stack:\s*(.+?)\s+triggered\s+(.+)", line)
        if trigger_match:
            events.append(
                _event(
                    line_no,
                    "trigger",
                    line,
                    current_turn,
                    trigger_match.group(1),
                    current_phase,
                    card=_strip_target_suffix(trigger_match.group(2)),
                )
            )
            continue

        if line.startswith("Resolve Stack:"):
            events.append(
                _event(
                    line_no,
                    "resolve_stack",
                    line,
                    current_turn,
                    current_player,
                    current_phase,
                    card=_strip_resolution_prefix(line.removeprefix("Resolve Stack:").strip()),
                )
            )
            continue

        if line.startswith("Game Outcome:"):
            events.append(_event(line_no, "game_outcome", line, current_turn, current_player, current_phase))
            continue

        if line.startswith("Match Result:"):
            events.append(_event(line_no, "match_result", line, current_turn, current_player, current_phase))
            continue

        if line.startswith("Game Result:"):
            events.append(_event(line_no, "game_result", line, current_turn, current_player, current_phase))
            continue

    return events


def write_forge_events_jsonl(log_path: str | Path, out_path: str | Path) -> Path:
    events = parse_forge_log(log_path)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        for event in events:
            fh.write(json.dumps(event, ensure_ascii=False) + "\n")
    return out


def _event(
    line_no: int,
    kind: str,
    raw: str,
    turn: int | None,
    player: str,
    phase: str,
    card: str = "",
) -> dict[str, Any]:
    return {
        "line": line_no,
        "kind": kind,
        "turn": turn,
        "player": player,
        "phase": phase,
        "card": card,
        "raw": raw,
    }


def _strip_target_suffix(text: str) -> str:
    return re.sub(r"\s+targeting\s+.+$", "", text).strip()


def _strip_resolution_prefix(text: str) -> str:
    return re.split(r"\s+-\s+|\s+\[", text, maxsplit=1)[0].strip()


def safe_filename(name: str) -> str:
    cleaned = re.sub(r"[^\w .,'()-]+", "_", name, flags=re.UNICODE).strip()
    return cleaned or "deck"


def common_parent(paths: list[Path]) -> Path:
    parents = {str(path.parent) for path in paths}
    if len(parents) == 1:
        return paths[0].parent
    raise ValueError("Forge sim currently expects deck files in the same directory.")


def forge_user_deck_dir(format_name: str) -> Path:
    appdata = os.environ.get("APPDATA")
    if not appdata:
        raise RuntimeError("APPDATA is not set; cannot locate Forge user deck directory.")
    return Path(appdata) / "Forge" / "decks" / format_name.lower()


def export_single_deck(deck_path: str | Path, out_dir: str | Path) -> Path:
    return export_deck_to_forge(load_decklist(deck_path), out_dir)


def write_forge_status(path: str | Path, forge_home: str | Path | None = None) -> Path:
    runtime = ForgeRuntime.discover(forge_home)
    source_root = PROJECT_ROOT / "tools" / "forge-src"
    ai_controller = source_root / "forge-ai" / "src" / "main" / "java" / "forge" / "ai" / "AiController.java"
    game_rules = source_root / "forge-game" / "src" / "main" / "java" / "forge" / "game" / "GameRules.java"
    report = {
        "runtime": runtime.status(),
        "source": {
            "root": str(source_root),
            "root_exists": source_root.exists(),
            "root_pom_exists": (source_root / "pom.xml").exists(),
            "ai_controller_exists": ai_controller.exists(),
            "game_rules_exists": game_rules.exists(),
            "key_entrypoints": [
                "forge.ai.AiController.canPlaySa",
                "forge.ai.AiController.canPlayAndPayFor",
                "forge.ai.simulation.GameSimulator",
                "forge.game.GameRules",
                "forge.game.GameAction",
            ],
        },
        "sim_contract": {
            "mode": "sim",
            "syntax": "java -jar forge-gui-desktop-...jar sim -D <deck-dir> -n <games> -f commander -d <deck1.dck> <deck2.dck> ... -q",
            "purpose": "Run Forge AI games to produce real rules-engine logs for future policy training.",
        },
    }
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return out
