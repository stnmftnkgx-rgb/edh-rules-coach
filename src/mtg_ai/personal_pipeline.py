from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

from .card_db import CardDatabase
from .forge_adapter import run_forge_sim, safe_filename
from .forge_prior import train_forge_prior_file
from .forge_snapshots import write_forge_state_snapshots_jsonl
from .forge_training_data import write_forge_training_jsonl
from .policy_training import evaluate_policy_on_forge_snapshots, train_policy_from_forge_snapshots


@dataclass(slots=True)
class PersonalTrainingPipelineConfig:
    manifest_path: Path
    out_dir: Path
    db_path: Path
    games: int = 1
    dry_run: bool = False
    reuse_existing_log: bool = False
    allow_not_ready: bool = False
    verbose_forge: bool = True
    prior_model: Path | None = None
    prior_report: Path | None = None
    state_model: Path | None = None
    state_report: Path | None = None
    eval_report: Path | None = None


def run_personal_training_pipeline(config: PersonalTrainingPipelineConfig) -> dict[str, Any]:
    source_manifest = _load_manifest(config.manifest_path)
    config.out_dir.mkdir(parents=True, exist_ok=True)
    personal_deck = Path(source_manifest["forge_deck"])
    opponent_decks = [Path(path) for path in source_manifest["opponent_model"].get("forge_decks", [])[:3]]
    deck_paths = [personal_deck, *opponent_decks]

    deck_name = str(source_manifest.get("deck", {}).get("name") or personal_deck.stem)
    stem = safe_filename(deck_name)
    log_path = config.out_dir / f"{stem}_personal_training.log"
    training_path = config.out_dir / f"{stem}_personal_training.jsonl"
    snapshot_path = config.out_dir / f"{stem}_personal_training.states.jsonl"

    report = _personal_report_shell(
        config=config,
        source_manifest=source_manifest,
        deck_paths=deck_paths,
        log_path=log_path,
        training_path=training_path,
        snapshot_path=snapshot_path,
    )
    if config.dry_run:
        return _write_report(config.out_dir / "personal_training_manifest.json", report)

    _raise_if_not_ready(source_manifest, config.allow_not_ready)
    _validate_deck_paths(deck_paths)
    _validate_card_db(config.db_path)

    if not (config.reuse_existing_log and log_path.exists()):
        sim_result = run_forge_sim(
            deck_paths=deck_paths,
            out_log=log_path,
            games=config.games,
            game_format="commander",
            quiet=not config.verbose_forge,
            timeout_seconds=max(240, 240 * config.games),
        )
    else:
        sim_result = {
            "returncode": 0,
            "out_log": str(log_path),
            "reused_existing_log": True,
            "deck_names": [path.name for path in deck_paths],
        }
    _raise_if_forge_failed(sim_result)

    write_forge_training_jsonl(log_path, training_path)
    write_forge_state_snapshots_jsonl(log_path, snapshot_path, db_path=config.db_path)
    artifact_summary = {
        "log": str(log_path),
        "log_bytes": log_path.stat().st_size if log_path.exists() else 0,
        "training_file": str(training_path),
        "training_rows": _count_jsonl_rows(training_path),
        "snapshot_file": str(snapshot_path),
        "state_snapshots": _count_jsonl_rows(snapshot_path),
    }
    _raise_if_artifacts_empty(artifact_summary)

    prior_model = config.prior_model or config.out_dir / f"{stem}_forge_action_prior_personal.json"
    prior_report = config.prior_report or config.out_dir / f"{stem}_forge_prior_personal_report.json"
    state_model = config.state_model or config.out_dir / f"{stem}_forge_state_policy_personal.json"
    state_report = config.state_report or config.out_dir / f"{stem}_forge_state_policy_personal_report.json"
    eval_report = config.eval_report or config.out_dir / f"{stem}_forge_state_policy_personal_eval.json"

    prior_metrics = train_forge_prior_file(
        rows_path=[training_path],
        out_model=prior_model,
        report_path=prior_report,
        db_path=config.db_path,
        epochs=30,
        learning_rate=0.08,
    )
    state_metrics = train_policy_from_forge_snapshots(
        snapshots_path=[snapshot_path],
        out_model=state_model,
        report_path=state_report,
        epochs=24,
        learning_rate=0.06,
    )
    eval_metrics = evaluate_policy_on_forge_snapshots(
        snapshots_path=[snapshot_path],
        model_path=state_model,
        report_path=eval_report,
    )

    report.update(
        {
            "dry_run": False,
            "simulation_result": sim_result,
            "artifact_summary": artifact_summary,
            "prior_model": str(prior_model),
            "prior_report": str(prior_report),
            "state_model": str(state_model),
            "state_report": str(state_report),
            "eval_report": str(eval_report),
            "prior_metrics": prior_metrics,
            "state_metrics": state_metrics,
            "eval_metrics": eval_metrics,
        }
    )
    return _write_report(config.out_dir / "personal_training_manifest.json", report)


def _personal_report_shell(
    config: PersonalTrainingPipelineConfig,
    source_manifest: dict[str, Any],
    deck_paths: list[Path],
    log_path: Path,
    training_path: Path,
    snapshot_path: Path,
) -> dict[str, Any]:
    return {
        "kind": "personal_training_pipeline",
        "source_manifest": str(config.manifest_path),
        "out_dir": str(config.out_dir),
        "db_path": str(config.db_path),
        "games": config.games,
        "planned_games": config.games,
        "dry_run": config.dry_run,
        "reuse_existing_log": config.reuse_existing_log,
        "allow_not_ready": config.allow_not_ready,
        "ready_for_training": bool(source_manifest.get("ready_for_training")),
        "blocking_issues": list(source_manifest.get("blocking_issues", [])),
        "personal_deck": source_manifest.get("deck", {}),
        "forge_decks": [str(path) for path in deck_paths],
        "opponent_model": source_manifest.get("opponent_model", {}),
        "planned_artifacts": {
            "log": str(log_path),
            "training_file": str(training_path),
            "snapshot_file": str(snapshot_path),
        },
    }


def _load_manifest(path: Path) -> dict[str, Any]:
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if "forge_deck" not in manifest or "opponent_model" not in manifest:
        raise ValueError(f"Not a personal deck manifest: {path}")
    return manifest


def _raise_if_not_ready(manifest: dict[str, Any], allow_not_ready: bool) -> None:
    if allow_not_ready or manifest.get("ready_for_training"):
        return
    issues = "; ".join(manifest.get("blocking_issues", [])) or "manifest is not ready"
    raise ValueError(f"Personal deck manifest is not ready for training: {issues}")


def _validate_deck_paths(deck_paths: list[Path]) -> None:
    if len(deck_paths) != 4:
        raise ValueError("Personal training needs exactly 4 Forge decks: your deck plus 3 opponents.")
    missing = [str(path) for path in deck_paths if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing Forge deck files: " + ", ".join(missing))


def _validate_card_db(db_path: Path) -> None:
    CardDatabase.load(db_path)


def _raise_if_forge_failed(result: dict[str, Any]) -> None:
    if int(result.get("returncode", 0) or 0) == 0:
        return
    raise RuntimeError(
        "Forge personal training simulation failed with returncode "
        f"{result.get('returncode')}: {result.get('out_log', '')}"
    )


def _raise_if_artifacts_empty(summary: dict[str, Any]) -> None:
    if int(summary.get("training_rows", 0)) <= 0:
        raise ValueError("Personal training produced no training rows; check Forge log.")
    if int(summary.get("state_snapshots", 0)) <= 0:
        raise ValueError("Personal training produced no state snapshots; check Forge log.")


def _count_jsonl_rows(path: Path) -> int:
    if not path.exists():
        return 0
    return sum(1 for line in path.read_text(encoding="utf-8").splitlines() if line.strip())


def _write_report(path: Path, report: dict[str, Any]) -> dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    report["manifest"] = str(path)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report
