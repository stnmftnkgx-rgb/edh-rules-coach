from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

from .card_db import CardDatabase
from .coach import Coach, load_state, recommendations_as_text
from .forge_prior import ForgePriorModel, ForgePriorPolicy
from .learned_policy import LearnedPolicy, LinearPolicyModel
from .rules import ManualRulesEngine
from .state_template import create_personal_state_from_tts_annotations
from .table_status import resolve_table_status_values
from .card_image_matcher import suggest_tts_card_names
from .vision import write_tts_annotation_manifest


@dataclass(slots=True)
class TTSRecommendationConfig:
    annotations_path: Path
    manifest_path: Path
    out_dir: Path
    db_path: Path
    table_status_path: Path | None = None
    turn: int | None = None
    phase: str | None = None
    life: int | None = None
    available_mana: int | None = None
    lands_played_this_turn: int | None = None
    commander_casts: int | None = None
    confidence: float | None = None
    opponent_a_life: int | None = None
    opponent_b_life: int | None = None
    opponent_c_life: int | None = None
    top_k: int = 3
    model_path: Path | None = None
    forge_prior_path: Path | None = None
    state_path: Path | None = None
    text_report_path: Path | None = None
    json_report_path: Path | None = None


@dataclass(slots=True)
class TTSScreenshotRecommendationConfig:
    image_path: Path
    manifest_path: Path
    out_dir: Path
    db_path: Path
    image_cache_path: Path | None = None
    zone_calibration_path: Path | None = None
    fill_threshold: float | None = None
    table_status_path: Path | None = None
    turn: int | None = None
    phase: str | None = None
    life: int | None = None
    available_mana: int | None = None
    lands_played_this_turn: int | None = None
    commander_casts: int | None = None
    confidence: float | None = None
    opponent_a_life: int | None = None
    opponent_b_life: int | None = None
    opponent_c_life: int | None = None
    top_k: int = 3
    model_path: Path | None = None
    forge_prior_path: Path | None = None


def run_tts_recommendation_pipeline(config: TTSRecommendationConfig) -> dict[str, Any]:
    config.out_dir.mkdir(parents=True, exist_ok=True)
    state_path = config.state_path or config.out_dir / "state.json"
    text_report = config.text_report_path or config.out_dir / "recommendations.txt"
    json_report = config.json_report_path or config.out_dir / "recommendations.json"
    table_status = resolve_table_status_values(
        config.table_status_path,
        turn=config.turn,
        phase=config.phase,
        life=config.life,
        available_mana=config.available_mana,
        lands_played_this_turn=config.lands_played_this_turn,
        commander_casts=config.commander_casts,
        confidence=config.confidence,
        opponent_a_life=config.opponent_a_life,
        opponent_b_life=config.opponent_b_life,
        opponent_c_life=config.opponent_c_life,
    )

    create_personal_state_from_tts_annotations(
        annotations_path=config.annotations_path,
        manifest_path=config.manifest_path,
        db_path=config.db_path,
        out_path=state_path,
        **table_status.to_state_kwargs(),
    )

    state = load_state(state_path)
    policy = _load_policy(config)
    recommendations = Coach(
        rules_engine=ManualRulesEngine(trust_provided_actions=False),
        policy=policy,
    ).recommend(state, top_k=config.top_k)

    text_report.parent.mkdir(parents=True, exist_ok=True)
    text_report.write_text(recommendations_as_text(recommendations), encoding="utf-8")

    payload = {
        "source": "tts_recommendation_pipeline",
        "annotations": str(config.annotations_path),
        "personal_manifest": str(config.manifest_path),
        "table_status": str(config.table_status_path) if config.table_status_path else "",
        "state": str(state_path),
        "state_confidence": state.confidence,
        "top_k": config.top_k,
        "recommendations": [recommendation.to_dict() for recommendation in recommendations],
        "text_report": str(text_report),
        "json_report": str(json_report),
        "notes": [
            "Actions were generated with the conservative local fallback rules engine.",
            "If the top action is no_recommendation, confirm card names, zones, life totals, and available mana before retrying.",
        ],
    }
    json_report.parent.mkdir(parents=True, exist_ok=True)
    json_report.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    return {
        "state": str(state_path),
        "text_report": str(text_report),
        "json_report": str(json_report),
        "recommendation_count": len(recommendations),
        "top_action": recommendations[0].action.text if recommendations else "",
        "top_kind": recommendations[0].action.kind if recommendations else "",
        "state_confidence": state.confidence,
        "table_status": str(config.table_status_path) if config.table_status_path else "",
    }


def run_tts_screenshot_recommendation_pipeline(
    config: TTSScreenshotRecommendationConfig,
) -> dict[str, Any]:
    config.out_dir.mkdir(parents=True, exist_ok=True)
    annotations = config.out_dir / "annotations.json"
    crops = config.out_dir / "crops"
    annotations_csv = config.out_dir / "annotations.csv"
    write_tts_annotation_manifest(
        image_path=config.image_path,
        out_path=annotations,
        crop_dir=crops,
        csv_path=annotations_csv,
        zone_calibration_path=config.zone_calibration_path,
    )

    recommendation_annotations = annotations
    suggested_annotations = ""
    suggested_csv = ""
    if config.image_cache_path:
        suggested_path = config.out_dir / "annotations_suggested.json"
        suggested_csv_path = config.out_dir / "annotations_suggested.csv"
        suggest_tts_card_names(
            annotations_path=annotations,
            cache_path=config.image_cache_path,
            out_path=suggested_path,
            csv_path=suggested_csv_path,
            top_k=3,
            fill_threshold=config.fill_threshold,
        )
        recommendation_annotations = suggested_path
        suggested_annotations = str(suggested_path)
        suggested_csv = str(suggested_csv_path)

    report = run_tts_recommendation_pipeline(
        TTSRecommendationConfig(
            annotations_path=recommendation_annotations,
            manifest_path=config.manifest_path,
            out_dir=config.out_dir,
            db_path=config.db_path,
            table_status_path=config.table_status_path,
            turn=config.turn,
            phase=config.phase,
            life=config.life,
            available_mana=config.available_mana,
            lands_played_this_turn=config.lands_played_this_turn,
            commander_casts=config.commander_casts,
            confidence=config.confidence,
            opponent_a_life=config.opponent_a_life,
            opponent_b_life=config.opponent_b_life,
            opponent_c_life=config.opponent_c_life,
            top_k=config.top_k,
            model_path=config.model_path,
            forge_prior_path=config.forge_prior_path,
        )
    )
    report.update(
        {
            "image": str(config.image_path),
            "raw_annotations": str(annotations),
            "raw_annotations_csv": str(annotations_csv),
            "crop_dir": str(crops),
            "suggested_annotations": suggested_annotations,
            "suggested_annotations_csv": suggested_csv,
            "image_cache": str(config.image_cache_path) if config.image_cache_path else "",
            "zone_calibration": str(config.zone_calibration_path) if config.zone_calibration_path else "",
            "table_status": str(config.table_status_path) if config.table_status_path else "",
        }
    )
    _augment_json_report(Path(report["json_report"]), report)
    return report


def _augment_json_report(path: Path, extra: dict[str, Any]) -> None:
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload.update(
        {
            "image": extra.get("image", ""),
            "raw_annotations": extra.get("raw_annotations", ""),
            "raw_annotations_csv": extra.get("raw_annotations_csv", ""),
            "crop_dir": extra.get("crop_dir", ""),
            "suggested_annotations": extra.get("suggested_annotations", ""),
            "suggested_annotations_csv": extra.get("suggested_annotations_csv", ""),
            "image_cache": extra.get("image_cache", ""),
            "zone_calibration": extra.get("zone_calibration", ""),
            "table_status": extra.get("table_status", ""),
        }
    )
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _load_policy(config: TTSRecommendationConfig) -> Any:
    if config.forge_prior_path:
        return ForgePriorPolicy(
            ForgePriorModel.load(config.forge_prior_path),
            db=CardDatabase.load(config.db_path),
        )
    if config.model_path:
        return LearnedPolicy(LinearPolicyModel.load(config.model_path))
    return None
