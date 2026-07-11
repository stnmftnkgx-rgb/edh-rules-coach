from __future__ import annotations

from dataclasses import dataclass
import json
from itertools import combinations
from pathlib import Path
from typing import Any

from .card_db import CardDatabase
from .forge_adapter import run_forge_sim
from .forge_prior import train_forge_prior_file
from .forge_snapshots import write_forge_state_snapshots_jsonl
from .forge_training_data import write_forge_training_jsonl
from .policy_training import evaluate_policy_on_forge_snapshots, train_policy_from_forge_snapshots


@dataclass(slots=True)
class ForgeTrainingPipelineConfig:
    deck_dir: Path
    out_dir: Path
    db_path: Path
    games_per_matchup: int = 1
    max_matchups: int | None = None
    reuse_existing_logs: bool = False
    dry_run: bool = False
    verbose_forge: bool = True
    prior_model: Path | None = None
    prior_report: Path | None = None
    state_model: Path | None = None
    state_report: Path | None = None
    eval_report: Path | None = None


def plan_forge_matchups(deck_dir: str | Path, max_matchups: int | None = None) -> list[tuple[Path, Path]]:
    decks = sorted(Path(deck_dir).glob("*.dck"))
    if len(decks) < 2:
        raise ValueError(f"Need at least two Forge .dck files in {deck_dir}.")
    matchups = list(combinations(decks, 2))
    return matchups[:max_matchups] if max_matchups else matchups


def run_forge_training_pipeline(config: ForgeTrainingPipelineConfig) -> dict[str, Any]:
    matchups = plan_forge_matchups(config.deck_dir, config.max_matchups)
    config.out_dir.mkdir(parents=True, exist_ok=True)
    report = _pipeline_report_shell(config, matchups)
    if config.dry_run:
        return _write_pipeline_report(config.out_dir / "pipeline_manifest.json", report)

    _validate_card_db(config.db_path)
    training_files: list[Path] = []
    snapshot_files: list[Path] = []
    simulation_results: list[dict[str, Any]] = []
    artifact_summaries: list[dict[str, Any]] = []

    for index, matchup in enumerate(matchups, start=1):
        stem = f"game_{index:03d}"
        log_path = config.out_dir / f"{stem}.log"
        training_path = config.out_dir / f"{stem}.training.jsonl"
        snapshot_path = config.out_dir / f"{stem}.states.jsonl"
        if not (config.reuse_existing_logs and log_path.exists()):
            sim_result = run_forge_sim(
                deck_paths=list(matchup),
                out_log=log_path,
                games=config.games_per_matchup,
                game_format="commander",
                quiet=not config.verbose_forge,
                timeout_seconds=max(240, 240 * config.games_per_matchup),
            )
        else:
            sim_result = {
                "returncode": 0,
                "out_log": str(log_path),
                "reused_existing_log": True,
                "deck_names": [path.name for path in matchup],
            }
        simulation_results.append(sim_result)
        _raise_if_forge_failed(sim_result)
        write_forge_training_jsonl(log_path, training_path)
        write_forge_state_snapshots_jsonl(log_path, snapshot_path, db_path=config.db_path)
        artifact_summary = {
            "index": index,
            "log": str(log_path),
            "log_bytes": log_path.stat().st_size if log_path.exists() else 0,
            "training_file": str(training_path),
            "training_rows": _count_jsonl_rows(training_path),
            "snapshot_file": str(snapshot_path),
            "state_snapshots": _count_jsonl_rows(snapshot_path),
        }
        artifact_summaries.append(artifact_summary)
        training_files.append(training_path)
        snapshot_files.append(snapshot_path)

    _raise_if_pipeline_data_empty(artifact_summaries)
    merged_training = _merge_jsonl(training_files, config.out_dir / "all_training.jsonl")
    prior_model = config.prior_model or config.out_dir / "forge_action_prior.json"
    prior_report = config.prior_report or config.out_dir / "forge_prior_train_report.json"
    state_model = config.state_model or config.out_dir / "forge_state_policy.json"
    state_report = config.state_report or config.out_dir / "forge_state_policy_train_report.json"
    eval_report = config.eval_report or config.out_dir / "forge_state_policy_eval_report.json"

    prior_metrics = train_forge_prior_file(
        rows_path=[merged_training],
        out_model=prior_model,
        report_path=prior_report,
        db_path=config.db_path,
        epochs=30,
        learning_rate=0.08,
    )
    state_metrics = train_policy_from_forge_snapshots(
        snapshots_path=snapshot_files,
        out_model=state_model,
        report_path=state_report,
        epochs=24,
        learning_rate=0.06,
    )
    eval_metrics = evaluate_policy_on_forge_snapshots(
        snapshots_path=snapshot_files,
        model_path=state_model,
        report_path=eval_report,
    )

    report.update(
        {
            "dry_run": False,
            "simulation_results": simulation_results,
            "artifact_summaries": artifact_summaries,
            "artifact_totals": _artifact_totals(artifact_summaries),
            "training_files": [str(path) for path in training_files],
            "snapshot_files": [str(path) for path in snapshot_files],
            "merged_training": str(merged_training),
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
    return _write_pipeline_report(config.out_dir / "pipeline_manifest.json", report)


def _raise_if_forge_failed(result: dict[str, Any]) -> None:
    if int(result.get("returncode", 0) or 0) == 0:
        return
    raise RuntimeError(
        "Forge simulation failed for "
        f"{', '.join(result.get('deck_names', [])) or result.get('out_log', 'unknown log')} "
        f"with returncode {result.get('returncode')}."
    )


def _raise_if_pipeline_data_empty(artifact_summaries: list[dict[str, Any]]) -> None:
    totals = _artifact_totals(artifact_summaries)
    if totals["training_rows"] <= 0:
        raise ValueError("Forge pipeline produced no training rows; check Forge logs before training.")
    if totals["state_snapshots"] <= 0:
        raise ValueError("Forge pipeline produced no state snapshots; check Forge logs before training.")


def _artifact_totals(artifact_summaries: list[dict[str, Any]]) -> dict[str, int]:
    return {
        "logs": len(artifact_summaries),
        "log_bytes": sum(int(item.get("log_bytes", 0)) for item in artifact_summaries),
        "training_rows": sum(int(item.get("training_rows", 0)) for item in artifact_summaries),
        "state_snapshots": sum(int(item.get("state_snapshots", 0)) for item in artifact_summaries),
    }


def _pipeline_report_shell(
    config: ForgeTrainingPipelineConfig,
    matchups: list[tuple[Path, Path]],
) -> dict[str, Any]:
    return {
        "deck_dir": str(config.deck_dir),
        "out_dir": str(config.out_dir),
        "db_path": str(config.db_path),
        "games_per_matchup": config.games_per_matchup,
        "matchup_count": len(matchups),
        "planned_games": len(matchups) * config.games_per_matchup,
        "dry_run": config.dry_run,
        "reuse_existing_logs": config.reuse_existing_logs,
        "matchups": [
            {"index": index, "decks": [left.name, right.name]}
            for index, (left, right) in enumerate(matchups, start=1)
        ],
    }


def _merge_jsonl(paths: list[Path], out_path: Path) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as out:
        for path in paths:
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    out.write(line + "\n")
    return out_path


def _count_jsonl_rows(path: Path) -> int:
    if not path.exists():
        return 0
    return sum(1 for line in path.read_text(encoding="utf-8").splitlines() if line.strip())


def _validate_card_db(db_path: Path) -> None:
    # Load once here to fail early with a clear pipeline error before Forge runs.
    CardDatabase.load(db_path)


def _write_pipeline_report(path: Path, report: dict[str, Any]) -> dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    report["manifest"] = str(path)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report
