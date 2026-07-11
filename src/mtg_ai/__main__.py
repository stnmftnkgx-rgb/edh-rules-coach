from __future__ import annotations

import argparse
import json
from pathlib import Path

from .card_db import CardDatabase, enrich_state_file, validate_deck_file, validate_deck_folder
from .card_image_matcher import build_personal_card_image_cache, suggest_tts_card_names
from .coach import Coach, load_state, recommendations_as_text
from .data_sources import (
    build_name_index,
    fetch_scryfall_bulk_index,
    find_scryfall_default_cards_url,
    download_url,
)
from .forge_adapter import (
    export_deck_folder_to_forge,
    export_single_deck,
    run_forge_sim,
    write_forge_events_jsonl,
    write_forge_status,
)
from .forge_legal_bridge import ForgeProbeRulesEngine
from .forge_pipeline import ForgeTrainingPipelineConfig, run_forge_training_pipeline
from .forge_prior import ForgePriorModel, ForgePriorPolicy, train_forge_prior_file
from .forge_snapshots import write_first_forge_state_json, write_forge_state_snapshots_jsonl
from .forge_training_data import write_forge_training_jsonl
from .learned_policy import LearnedPolicy, LinearPolicyModel
from .overlay import run_overlay
from .personal_deck import prepare_personal_deck
from .personal_pipeline import PersonalTrainingPipelineConfig, run_personal_training_pipeline
from .policy_training import train_policy_from_forge_snapshots, train_policy_from_sample
from .policy_training import evaluate_policy_on_forge_snapshots, evaluate_target_selection_benchmark
from .rules import ManualRulesEngine
from .state_template import (
    create_personal_state_from_tts_annotations,
    create_personal_state_template,
    parse_card_args,
)
from .state_schema import SCHEMA_RESOURCE, validate_game_state_file
from .table_status import resolve_table_status_values, write_table_status_template
from .training import run_builtin_smoke
from .tts_recommendation import (
    TTSScreenshotRecommendationConfig,
    TTSRecommendationConfig,
    run_tts_recommendation_pipeline,
    run_tts_screenshot_recommendation_pipeline,
)
from .vision import (
    analyze_tts_screenshot,
    capture_screen,
    write_tts_annotation_manifest,
    write_tts_zone_calibration_template,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CARD_DB = PROJECT_ROOT / "data" / "card_db" / "card_name_index.json"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="mtg-ai", description="Local MTG EDH coach.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    recommend = sub.add_parser("recommend", help="Recommend actions for a JSON game state.")
    recommend.add_argument("--state", required=True)
    recommend.add_argument("--json", action="store_true")
    recommend.add_argument("--top-k", type=int, default=3)
    recommend.add_argument("--model", help="Optional trained linear policy model JSON.")
    recommend.add_argument("--forge-prior", help="Optional Forge-log-trained action prior model JSON.")
    recommend.add_argument("--db", default=str(DEFAULT_CARD_DB), help="Card DB for Forge prior metadata.")
    recommend.add_argument(
        "--generate-actions",
        action="store_true",
        help="Ignore legal_actions in the state and regenerate conservative fallback candidates.",
    )
    recommend.add_argument(
        "--forge-legal",
        action="store_true",
        help="Use the experimental headless Forge probe to produce playable actions.",
    )

    validate_state = sub.add_parser(
        "validate-state",
        help="Validate a game-state JSON file against the public schema.",
    )
    validate_state.add_argument("--state", required=True)
    validate_state.add_argument(
        "--schema",
        help="Optional custom Draft 2020-12 schema path.",
    )
    validate_state.add_argument("--json", action="store_true")

    overlay = sub.add_parser("overlay", help="Open a topmost local overlay window.")
    overlay.add_argument("--state", required=True)
    overlay.add_argument("--model", help="Optional trained linear policy model JSON.")
    overlay.add_argument("--forge-prior", help="Optional Forge-log-trained action prior model JSON.")
    overlay.add_argument("--db", default=str(DEFAULT_CARD_DB), help="Card DB for Forge prior metadata.")

    capture = sub.add_parser("capture", help="Capture the current screen for TTS testing.")
    capture.add_argument("--out", required=True)

    vision = sub.add_parser("vision", help="Analyze a TTS screenshot.")
    vision.add_argument("--image", required=True)
    vision.add_argument("--json", action="store_true")

    tts_annotations = sub.add_parser(
        "prepare-tts-annotations",
        help="Detect/crop likely cards from a TTS screenshot for card-name labeling.",
    )
    tts_annotations.add_argument("--image", required=True)
    tts_annotations.add_argument("--out", required=True)
    tts_annotations.add_argument("--crop-dir")
    tts_annotations.add_argument("--csv")
    tts_annotations.add_argument("--zone-calibration")

    zone_calibration = sub.add_parser(
        "write-tts-zone-calibration",
        help="Write an editable TTS zone calibration template JSON.",
    )
    zone_calibration.add_argument("--out", required=True)
    zone_calibration.add_argument("--image-width", type=int, default=1920)
    zone_calibration.add_argument("--image-height", type=int, default=1080)

    table_status = sub.add_parser(
        "write-table-status",
        help="Write an editable table-status JSON for life totals, mana, turn, and phase.",
    )
    table_status.add_argument("--out", required=True)
    table_status.add_argument("--turn", type=int, default=1)
    table_status.add_argument("--phase", default="precombat_main")
    table_status.add_argument("--life", type=int, default=40)
    table_status.add_argument("--available-mana", type=int, default=0)
    table_status.add_argument("--lands-played-this-turn", type=int, default=0)
    table_status.add_argument("--commander-casts", type=int, default=0)
    table_status.add_argument("--confidence", type=float, default=0.85)
    table_status.add_argument("--opponent-a-life", type=int, default=40)
    table_status.add_argument("--opponent-b-life", type=int, default=40)
    table_status.add_argument("--opponent-c-life", type=int, default=40)

    simulate = sub.add_parser("simulate", help="Run self-play smoke test.")
    simulate.add_argument("--games", type=int, default=100)
    simulate.add_argument("--decks", default=str(PROJECT_ROOT / "data" / "decks" / "builtin"))
    simulate.add_argument("--out", default=str(PROJECT_ROOT / "runs" / "smoke.jsonl"))

    train_policy = sub.add_parser("train-policy", help="Train a local linear policy model.")
    train_policy.add_argument(
        "--sample-state",
        default=str(PROJECT_ROOT / "data" / "sample_state.json"),
        help="Seed state used to generate supervised examples.",
    )
    train_policy.add_argument("--examples", type=int, default=800)
    train_policy.add_argument(
        "--out",
        default=str(PROJECT_ROOT / "models" / "policy_linear.json"),
        help="Output model path.",
    )
    train_policy.add_argument(
        "--report",
        default=str(PROJECT_ROOT / "runs" / "policy_train_report.json"),
        help="Output training report path.",
    )
    train_policy.add_argument("--seed", type=int, default=11)

    data = sub.add_parser("download-data", help="Download Scryfall bulk index or cards.")
    data.add_argument("--out-dir", default=str(PROJECT_ROOT / "data" / "card_db"))
    data.add_argument("--cards", action="store_true", help="Also download default_cards JSON.")
    data.add_argument("--build-index", action="store_true", help="Build a compact name index.")

    build_index = sub.add_parser(
        "build-card-index",
        help="Build the compact local card-name index from an existing Scryfall default_cards JSON.",
    )
    build_index.add_argument(
        "--cards",
        default=str(PROJECT_ROOT / "data" / "card_db" / "scryfall_default_cards.json"),
        help="Downloaded Scryfall default_cards JSON.",
    )
    build_index.add_argument(
        "--out",
        default=str(DEFAULT_CARD_DB),
        help="Output compact card-name index JSON.",
    )

    validate_deck = sub.add_parser("validate-deck", help="Validate decklists against local card DB.")
    validate_deck.add_argument("--deck", help="Single decklist file to validate.")
    validate_deck.add_argument("--folder", help="Folder of .txt decklists to validate.")
    validate_deck.add_argument("--db", default=str(DEFAULT_CARD_DB))
    validate_deck.add_argument("--json", action="store_true")

    personal_deck = sub.add_parser(
        "prepare-personal-deck",
        help="Validate, export, and plan Forge training around one personal EDH deck.",
    )
    personal_deck.add_argument("--deck", required=True, help="Personal EDH decklist .txt file.")
    personal_deck.add_argument("--db", default=str(DEFAULT_CARD_DB))
    personal_deck.add_argument(
        "--out-dir",
        default=str(PROJECT_ROOT / "runs" / "personal"),
        help="Where to write the personal deck manifest and suggested run artifacts.",
    )
    personal_deck.add_argument(
        "--forge-out-dir",
        default=str(PROJECT_ROOT / "data" / "decks" / "forge" / "personal"),
        help="Where to export the personal Forge .dck file.",
    )
    personal_deck.add_argument(
        "--opponent-deck-dir",
        default=str(PROJECT_ROOT / "data" / "decks" / "forge" / "builtin"),
        help="Forge .dck folder used as unknown-deck placeholder opponents.",
    )
    personal_deck.add_argument("--strict", action="store_true", help="Fail if the deck is not training-ready.")
    personal_deck.add_argument("--json", action="store_true")

    personal_pipeline = sub.add_parser(
        "personal-training-pipeline",
        help="Run or plan Forge training for one prepared personal EDH deck manifest.",
    )
    personal_pipeline.add_argument("--manifest", required=True, help="Manifest from prepare-personal-deck.")
    personal_pipeline.add_argument(
        "--out-dir",
        default=str(PROJECT_ROOT / "runs" / "personal_training"),
    )
    personal_pipeline.add_argument("--db", default=str(DEFAULT_CARD_DB))
    personal_pipeline.add_argument("--games", type=int, default=1)
    personal_pipeline.add_argument("--dry-run", action="store_true")
    personal_pipeline.add_argument("--reuse-existing-log", action="store_true")
    personal_pipeline.add_argument(
        "--allow-not-ready",
        action="store_true",
        help="Allow running even if the personal deck manifest has blocking issues.",
    )
    personal_pipeline.set_defaults(verbose_forge=True)
    personal_pipeline.add_argument("--verbose-forge", dest="verbose_forge", action="store_true")
    personal_pipeline.add_argument("--quiet-forge", dest="verbose_forge", action="store_false")
    personal_pipeline.add_argument("--prior-model")
    personal_pipeline.add_argument("--prior-report")
    personal_pipeline.add_argument("--state-model")
    personal_pipeline.add_argument("--state-report")
    personal_pipeline.add_argument("--eval-report")

    personal_state = sub.add_parser(
        "create-personal-state",
        help="Create a recommendation state JSON from a personal deck manifest and public board notes.",
    )
    personal_state.add_argument("--manifest", required=True)
    personal_state.add_argument("--out", required=True)
    personal_state.add_argument("--db", default=str(DEFAULT_CARD_DB))
    personal_state.add_argument("--table-status")
    personal_state.add_argument("--turn", type=int)
    personal_state.add_argument("--phase")
    personal_state.add_argument("--life", type=int)
    personal_state.add_argument("--available-mana", type=int)
    personal_state.add_argument("--lands-played-this-turn", type=int)
    personal_state.add_argument("--commander-casts", type=int)
    personal_state.add_argument("--confidence", type=float)
    personal_state.add_argument("--hand", action="append", help="Card name or semicolon-separated card names.")
    personal_state.add_argument("--battlefield", action="append", help="Your battlefield card name(s).")
    personal_state.add_argument("--graveyard", action="append", help="Your graveyard card name(s).")
    personal_state.add_argument("--stack", action="append", help="Visible stack spell name(s).")
    personal_state.add_argument("--opponent-a-life", type=int)
    personal_state.add_argument("--opponent-b-life", type=int)
    personal_state.add_argument("--opponent-c-life", type=int)
    personal_state.add_argument("--opponent-a-battlefield", action="append")
    personal_state.add_argument("--opponent-b-battlefield", action="append")
    personal_state.add_argument("--opponent-c-battlefield", action="append")

    tts_state = sub.add_parser(
        "state-from-tts-annotations",
        help="Create a recommendation state from reviewed TTS annotation JSON/CSV.",
    )
    tts_state.add_argument("--annotations", required=True)
    tts_state.add_argument("--manifest", required=True)
    tts_state.add_argument("--out", required=True)
    tts_state.add_argument("--db", default=str(DEFAULT_CARD_DB))
    tts_state.add_argument("--table-status")
    tts_state.add_argument("--turn", type=int)
    tts_state.add_argument("--phase")
    tts_state.add_argument("--life", type=int)
    tts_state.add_argument("--available-mana", type=int)
    tts_state.add_argument("--lands-played-this-turn", type=int)
    tts_state.add_argument("--commander-casts", type=int)
    tts_state.add_argument("--confidence", type=float)
    tts_state.add_argument("--opponent-a-life", type=int)
    tts_state.add_argument("--opponent-b-life", type=int)
    tts_state.add_argument("--opponent-c-life", type=int)

    tts_recommend = sub.add_parser(
        "recommend-from-tts-annotations",
        help="Create a state from reviewed TTS annotations and write recommendation reports.",
    )
    tts_recommend.add_argument("--annotations", required=True)
    tts_recommend.add_argument("--manifest", required=True)
    tts_recommend.add_argument(
        "--out-dir",
        default=str(PROJECT_ROOT / "runs" / "tts_recommendation"),
    )
    tts_recommend.add_argument("--db", default=str(DEFAULT_CARD_DB))
    tts_recommend.add_argument("--table-status")
    tts_recommend.add_argument("--turn", type=int)
    tts_recommend.add_argument("--phase")
    tts_recommend.add_argument("--life", type=int)
    tts_recommend.add_argument("--available-mana", type=int)
    tts_recommend.add_argument("--lands-played-this-turn", type=int)
    tts_recommend.add_argument("--commander-casts", type=int)
    tts_recommend.add_argument("--confidence", type=float)
    tts_recommend.add_argument("--opponent-a-life", type=int)
    tts_recommend.add_argument("--opponent-b-life", type=int)
    tts_recommend.add_argument("--opponent-c-life", type=int)
    tts_recommend.add_argument("--top-k", type=int, default=3)
    tts_recommend.add_argument("--model", help="Optional trained linear policy model JSON.")
    tts_recommend.add_argument("--forge-prior", help="Optional Forge-log-trained action prior model JSON.")
    tts_recommend.add_argument("--state-out")
    tts_recommend.add_argument("--text-report")
    tts_recommend.add_argument("--json-report")

    image_cache = sub.add_parser(
        "build-card-image-cache",
        help="Download/cache personal deck card images and build local image hashes.",
    )
    image_cache.add_argument("--manifest", required=True)
    image_cache.add_argument(
        "--out",
        default=str(PROJECT_ROOT / "data" / "card_images" / "personal_image_cache.json"),
    )
    image_cache.add_argument("--db", default=str(DEFAULT_CARD_DB))
    image_cache.add_argument("--image-dir")
    image_cache.add_argument("--max-cards", type=int)
    image_cache.add_argument("--force", action="store_true")

    suggest_cards = sub.add_parser(
        "suggest-tts-card-names",
        help="Suggest card names for TTS annotation crops using a card image cache.",
    )
    suggest_cards.add_argument("--annotations", required=True)
    suggest_cards.add_argument("--cache", required=True)
    suggest_cards.add_argument("--out", required=True)
    suggest_cards.add_argument("--csv")
    suggest_cards.add_argument("--top-k", type=int, default=3)
    suggest_cards.add_argument(
        "--fill-threshold",
        type=float,
        help="If set, auto-fill blank card_name only when best suggestion confidence is at least this value.",
    )

    screenshot_recommend = sub.add_parser(
        "recommend-from-tts-screenshot",
        help="Prepare annotations from a TTS screenshot, optionally suggest card names, and write recommendation reports.",
    )
    screenshot_recommend.add_argument("--image", required=True)
    screenshot_recommend.add_argument("--manifest", required=True)
    screenshot_recommend.add_argument(
        "--out-dir",
        default=str(PROJECT_ROOT / "runs" / "tts_screenshot_recommendation"),
    )
    screenshot_recommend.add_argument("--db", default=str(DEFAULT_CARD_DB))
    screenshot_recommend.add_argument("--image-cache")
    screenshot_recommend.add_argument("--zone-calibration")
    screenshot_recommend.add_argument("--fill-threshold", type=float)
    screenshot_recommend.add_argument("--table-status")
    screenshot_recommend.add_argument("--turn", type=int)
    screenshot_recommend.add_argument("--phase")
    screenshot_recommend.add_argument("--life", type=int)
    screenshot_recommend.add_argument("--available-mana", type=int)
    screenshot_recommend.add_argument("--lands-played-this-turn", type=int)
    screenshot_recommend.add_argument("--commander-casts", type=int)
    screenshot_recommend.add_argument("--confidence", type=float)
    screenshot_recommend.add_argument("--opponent-a-life", type=int)
    screenshot_recommend.add_argument("--opponent-b-life", type=int)
    screenshot_recommend.add_argument("--opponent-c-life", type=int)
    screenshot_recommend.add_argument("--top-k", type=int, default=3)
    screenshot_recommend.add_argument("--model", help="Optional trained linear policy model JSON.")
    screenshot_recommend.add_argument("--forge-prior", help="Optional Forge-log-trained action prior model JSON.")

    enrich_state_cmd = sub.add_parser("enrich-state", help="Fill state card metadata from local card DB.")
    enrich_state_cmd.add_argument("--state", required=True)
    enrich_state_cmd.add_argument("--out", required=True)
    enrich_state_cmd.add_argument("--db", default=str(DEFAULT_CARD_DB))

    forge_status = sub.add_parser("forge-status", help="Inspect local Forge runtime/source state.")
    forge_status.add_argument("--out", default=str(PROJECT_ROOT / "runs" / "forge_status.json"))
    forge_status.add_argument("--forge-home")

    export_forge = sub.add_parser("export-forge-decks", help="Convert .txt decklists to Forge .dck.")
    export_forge.add_argument("--deck", help="Single decklist file.")
    export_forge.add_argument("--folder", help="Folder of .txt decklists.")
    export_forge.add_argument("--out-dir", default=str(PROJECT_ROOT / "data" / "decks" / "forge"))

    forge_sim = sub.add_parser("forge-sim", help="Run Forge AI simulation with .dck decks.")
    forge_sim.add_argument("--deck", action="append", required=True, help="Forge .dck path; repeat.")
    forge_sim.add_argument("--games", type=int, default=1)
    forge_sim.add_argument("--format", default="commander")
    forge_sim.add_argument("--out", default=str(PROJECT_ROOT / "runs" / "forge" / "sim.log"))
    forge_sim.add_argument("--forge-home")
    forge_sim.add_argument("--verbose", action="store_true", help="Do not pass Forge quiet flag.")

    parse_forge = sub.add_parser("parse-forge-log", help="Parse Forge sim log into JSONL events.")
    parse_forge.add_argument("--log", required=True)
    parse_forge.add_argument("--out", required=True)

    forge_training = sub.add_parser(
        "forge-log-to-training", help="Convert Forge sim log into simple reward training rows."
    )
    forge_training.add_argument("--log", required=True)
    forge_training.add_argument("--out", required=True)

    forge_states = sub.add_parser(
        "forge-log-to-states",
        help="Convert Forge sim log into simplified recommendation state snapshots.",
    )
    forge_states.add_argument("--log", required=True)
    forge_states.add_argument("--out", required=True)
    forge_states.add_argument("--db", default=str(DEFAULT_CARD_DB))

    extract_forge_state = sub.add_parser(
        "extract-forge-state",
        help="Extract one state JSON from Forge state snapshot JSONL.",
    )
    extract_forge_state.add_argument("--snapshots", required=True)
    extract_forge_state.add_argument("--out", required=True)
    extract_forge_state.add_argument("--index", type=int, default=0)

    train_forge_prior = sub.add_parser(
        "train-forge-prior", help="Train an action prior from Forge training JSONL rows."
    )
    train_forge_prior.add_argument("--rows", action="append", required=True)
    train_forge_prior.add_argument("--db", default=str(DEFAULT_CARD_DB))
    train_forge_prior.add_argument(
        "--out",
        default=str(PROJECT_ROOT / "models" / "forge_action_prior.json"),
    )
    train_forge_prior.add_argument(
        "--report",
        default=str(PROJECT_ROOT / "runs" / "forge_prior_train_report.json"),
    )
    train_forge_prior.add_argument("--epochs", type=int, default=30)
    train_forge_prior.add_argument("--learning-rate", type=float, default=0.08)

    train_forge_state_policy = sub.add_parser(
        "train-forge-state-policy",
        help="Train the state-aware policy model from Forge state snapshot JSONL files.",
    )
    train_forge_state_policy.add_argument("--snapshots", action="append", required=True)
    train_forge_state_policy.add_argument(
        "--out",
        default=str(PROJECT_ROOT / "models" / "forge_state_policy.json"),
    )
    train_forge_state_policy.add_argument(
        "--report",
        default=str(PROJECT_ROOT / "runs" / "forge_state_policy_train_report.json"),
    )
    train_forge_state_policy.add_argument("--epochs", type=int, default=18)
    train_forge_state_policy.add_argument("--learning-rate", type=float, default=0.08)

    evaluate_forge_state_policy = sub.add_parser(
        "evaluate-forge-state-policy",
        help="Evaluate a trained state-aware policy model against Forge snapshot labels.",
    )
    evaluate_forge_state_policy.add_argument("--snapshots", action="append", required=True)
    evaluate_forge_state_policy.add_argument(
        "--model",
        default=str(PROJECT_ROOT / "models" / "forge_state_policy.json"),
    )
    evaluate_forge_state_policy.add_argument(
        "--report",
        default=str(PROJECT_ROOT / "runs" / "forge_state_policy_eval_report.json"),
    )

    evaluate_target_benchmark = sub.add_parser(
        "evaluate-target-benchmark",
        help="Evaluate target selection against random and basic heuristic baselines.",
    )
    evaluate_target_benchmark.add_argument(
        "--model",
        default=str(PROJECT_ROOT / "models" / "policy_linear.json"),
    )
    evaluate_target_benchmark.add_argument(
        "--state",
        default=str(PROJECT_ROOT / "data" / "sample_state.json"),
    )
    evaluate_target_benchmark.add_argument(
        "--report",
        default=str(PROJECT_ROOT / "runs" / "target_selection_eval_report.json"),
    )
    evaluate_target_benchmark.add_argument("--cases", type=int, default=48)
    evaluate_target_benchmark.add_argument("--seed", type=int, default=23)

    forge_pipeline = sub.add_parser(
        "forge-training-pipeline",
        help="Run or plan the Forge log -> snapshots -> model -> eval training pipeline.",
    )
    forge_pipeline.add_argument(
        "--deck-dir",
        default=str(PROJECT_ROOT / "data" / "decks" / "forge" / "builtin"),
    )
    forge_pipeline.add_argument(
        "--out-dir",
        default=str(PROJECT_ROOT / "runs" / "forge" / "pipeline"),
    )
    forge_pipeline.add_argument("--db", default=str(DEFAULT_CARD_DB))
    forge_pipeline.add_argument("--games-per-matchup", type=int, default=1)
    forge_pipeline.add_argument("--max-matchups", type=int)
    forge_pipeline.add_argument("--reuse-existing-logs", action="store_true")
    forge_pipeline.add_argument("--dry-run", action="store_true")
    forge_pipeline.set_defaults(verbose_forge=True)
    forge_pipeline.add_argument(
        "--verbose-forge",
        dest="verbose_forge",
        action="store_true",
        help="Keep detailed Forge logs for training data extraction. This is the default.",
    )
    forge_pipeline.add_argument(
        "--quiet-forge",
        dest="verbose_forge",
        action="store_false",
        help="Run Forge with quiet output. Not recommended for training because it may remove action logs.",
    )
    forge_pipeline.add_argument(
        "--prior-model",
        default=str(PROJECT_ROOT / "models" / "forge_action_prior.json"),
    )
    forge_pipeline.add_argument(
        "--prior-report",
        default=str(PROJECT_ROOT / "runs" / "forge_prior_train_report.json"),
    )
    forge_pipeline.add_argument(
        "--state-model",
        default=str(PROJECT_ROOT / "models" / "forge_state_policy.json"),
    )
    forge_pipeline.add_argument(
        "--state-report",
        default=str(PROJECT_ROOT / "runs" / "forge_state_policy_train_report.json"),
    )
    forge_pipeline.add_argument(
        "--eval-report",
        default=str(PROJECT_ROOT / "runs" / "forge_state_policy_eval_report.json"),
    )

    forge_legal = sub.add_parser(
        "forge-legal-actions",
        help="Use the experimental headless Forge probe to list playable actions for a state.",
    )
    forge_legal.add_argument("--state", required=True)
    forge_legal.add_argument("--json", action="store_true")

    args = parser.parse_args(argv)

    if args.cmd == "validate-state":
        result = validate_game_state_file(args.state, schema_path=args.schema)
        if args.json:
            print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))
        elif result.valid:
            print(f"VALID: {result.state}")
            print(f"Schema: {result.schema or SCHEMA_RESOURCE}")
        else:
            print(f"INVALID: {result.state}")
            for error in result.errors:
                print(f"  {error.path}: {error.message} [{error.validator}]")
        return 0 if result.valid else 1

    if args.cmd == "recommend":
        state = load_state(args.state)
        if args.forge_prior:
            policy = ForgePriorPolicy(
                ForgePriorModel.load(args.forge_prior),
                db=CardDatabase.load(args.db),
            )
        elif args.model:
            policy = LearnedPolicy(LinearPolicyModel.load(args.model))
        else:
            policy = None
        if args.forge_legal:
            rules_engine = ForgeProbeRulesEngine()
        else:
            rules_engine = ManualRulesEngine(trust_provided_actions=not args.generate_actions)
        recommendations = Coach(rules_engine=rules_engine, policy=policy).recommend(
            state,
            top_k=args.top_k,
        )
        if args.json:
            print(json.dumps([r.to_dict() for r in recommendations], ensure_ascii=False, indent=2))
        else:
            print(recommendations_as_text(recommendations))
        return 0

    if args.cmd == "overlay":
        run_overlay(
            args.state,
            model_path=args.model,
            forge_prior_path=args.forge_prior,
            db_path=args.db,
        )
        return 0

    if args.cmd == "capture":
        path = capture_screen(args.out)
        print(f"Saved screenshot: {path}")
        return 0

    if args.cmd == "vision":
        detections = analyze_tts_screenshot(args.image)
        if args.json:
            print(json.dumps([d.to_dict() for d in detections], ensure_ascii=False, indent=2))
        else:
            for detection in detections:
                print(f"{detection.label} | confidence={detection.confidence:.0%} | {detection.notes}")
        return 0

    if args.cmd == "prepare-tts-annotations":
        out = write_tts_annotation_manifest(
            image_path=args.image,
            out_path=args.out,
            crop_dir=args.crop_dir,
            csv_path=args.csv,
            zone_calibration_path=args.zone_calibration,
        )
        print(f"Saved TTS annotation manifest: {out}")
        print("Fill card_name in the CSV/JSON for trusted detections; leave uncertain rows blank.")
        return 0

    if args.cmd == "write-tts-zone-calibration":
        out = write_tts_zone_calibration_template(
            out_path=args.out,
            image_width=args.image_width,
            image_height=args.image_height,
        )
        print(f"Saved TTS zone calibration template: {out}")
        return 0

    if args.cmd == "write-table-status":
        out = write_table_status_template(
            out_path=args.out,
            turn=args.turn,
            phase=args.phase,
            life=args.life,
            available_mana=args.available_mana,
            lands_played_this_turn=args.lands_played_this_turn,
            commander_casts=args.commander_casts,
            confidence=args.confidence,
            opponent_a_life=args.opponent_a_life,
            opponent_b_life=args.opponent_b_life,
            opponent_c_life=args.opponent_c_life,
        )
        print(f"Saved table status template: {out}")
        return 0

    if args.cmd == "simulate":
        rates = run_builtin_smoke(args.decks, args.games, args.out)
        print(json.dumps(rates, ensure_ascii=False, indent=2))
        print(f"Saved logs: {args.out}")
        return 0

    if args.cmd == "train-policy":
        metrics = train_policy_from_sample(
            sample_state_path=args.sample_state,
            out_model=args.out,
            report_path=args.report,
            examples=args.examples,
            seed=args.seed,
        )
        print(json.dumps(metrics, ensure_ascii=False, indent=2))
        print(f"Saved model: {args.out}")
        print(f"Saved report: {args.report}")
        return 0

    if args.cmd == "download-data":
        out_dir = Path(args.out_dir)
        index_path = fetch_scryfall_bulk_index(out_dir / "scryfall_bulk_index.json")
        print(f"Saved Scryfall bulk index: {index_path}")
        if args.cards:
            cards_url = find_scryfall_default_cards_url(index_path)
            cards_path = download_url(cards_url, out_dir / "scryfall_default_cards.json", timeout=240)
            print(f"Saved Scryfall default cards: {cards_path}")
            if args.build_index:
                name_index = build_name_index(cards_path, out_dir / "card_name_index.json")
                print(f"Saved name index: {name_index}")
        return 0

    if args.cmd == "build-card-index":
        out = build_name_index(args.cards, args.out)
        print(f"Saved name index: {out}")
        return 0

    if args.cmd == "validate-deck":
        if not args.deck and not args.folder:
            parser.error("validate-deck requires --deck or --folder")
        if args.deck and args.folder:
            parser.error("validate-deck accepts only one of --deck or --folder")
        if args.deck:
            results = [validate_deck_file(args.deck, args.db)]
        else:
            results = validate_deck_folder(args.folder, args.db)
        payload = [result.to_dict() for result in results]
        if args.json:
            print(json.dumps(payload, ensure_ascii=False, indent=2))
        else:
            for result in results:
                status = "OK" if result.ok else "NEEDS FIX"
                print(
                    f"{result.deck_name}: {status} | found {result.found}/{result.total_entries}"
                )
                if result.missing:
                    print("  missing: " + ", ".join(result.missing))
                if result.not_commander_legal:
                    print("  not commander legal: " + ", ".join(result.not_commander_legal))
        return 0

    if args.cmd == "prepare-personal-deck":
        manifest = prepare_personal_deck(
            deck_path=args.deck,
            db_path=args.db,
            out_dir=args.out_dir,
            forge_out_dir=args.forge_out_dir,
            opponent_deck_dir=args.opponent_deck_dir,
            strict=args.strict,
        )
        if args.json:
            print(json.dumps(manifest, ensure_ascii=False, indent=2))
        else:
            status = "READY" if manifest["ready_for_training"] else "NEEDS FIX"
            print(f"{manifest['deck']['name']}: {status}")
            print(f"Saved manifest: {manifest['manifest']}")
            print(f"Exported Forge deck: {manifest['forge_deck']}")
            if manifest["blocking_issues"]:
                for issue in manifest["blocking_issues"]:
                    print(f"  issue: {issue}")
            else:
                print("Next smoke command:")
                print(manifest["commands"]["forge_smoke"])
        return 0

    if args.cmd == "personal-training-pipeline":
        report = run_personal_training_pipeline(
            PersonalTrainingPipelineConfig(
                manifest_path=Path(args.manifest),
                out_dir=Path(args.out_dir),
                db_path=Path(args.db),
                games=args.games,
                dry_run=args.dry_run,
                reuse_existing_log=args.reuse_existing_log,
                allow_not_ready=args.allow_not_ready,
                verbose_forge=args.verbose_forge,
                prior_model=Path(args.prior_model) if args.prior_model else None,
                prior_report=Path(args.prior_report) if args.prior_report else None,
                state_model=Path(args.state_model) if args.state_model else None,
                state_report=Path(args.state_report) if args.state_report else None,
                eval_report=Path(args.eval_report) if args.eval_report else None,
            )
        )
        print(json.dumps(report, ensure_ascii=False, indent=2))
        print(f"Saved manifest: {report['manifest']}")
        return 0

    if args.cmd == "create-personal-state":
        table_status = resolve_table_status_values(
            args.table_status,
            turn=args.turn,
            phase=args.phase,
            life=args.life,
            available_mana=args.available_mana,
            lands_played_this_turn=args.lands_played_this_turn,
            commander_casts=args.commander_casts,
            confidence=args.confidence,
            opponent_a_life=args.opponent_a_life,
            opponent_b_life=args.opponent_b_life,
            opponent_c_life=args.opponent_c_life,
        )
        out = create_personal_state_template(
            manifest_path=args.manifest,
            db_path=args.db,
            out_path=args.out,
            turn=table_status.turn,
            phase=table_status.phase,
            life=table_status.life,
            available_mana=table_status.available_mana,
            lands_played_this_turn=table_status.lands_played_this_turn,
            commander_casts=table_status.commander_casts,
            confidence=table_status.confidence,
            hand=parse_card_args(args.hand),
            battlefield=parse_card_args(args.battlefield),
            graveyard=parse_card_args(args.graveyard),
            stack=parse_card_args(args.stack),
            opponent_a_battlefield=parse_card_args(args.opponent_a_battlefield),
            opponent_b_battlefield=parse_card_args(args.opponent_b_battlefield),
            opponent_c_battlefield=parse_card_args(args.opponent_c_battlefield),
            opponent_a_life=table_status.opponent_a_life,
            opponent_b_life=table_status.opponent_b_life,
            opponent_c_life=table_status.opponent_c_life,
        )
        print(f"Saved personal state template: {out}")
        print("Next: python -m mtg_ai recommend --state " + str(out) + " --generate-actions")
        return 0

    if args.cmd == "state-from-tts-annotations":
        table_status = resolve_table_status_values(
            args.table_status,
            turn=args.turn,
            phase=args.phase,
            life=args.life,
            available_mana=args.available_mana,
            lands_played_this_turn=args.lands_played_this_turn,
            commander_casts=args.commander_casts,
            confidence=args.confidence,
            opponent_a_life=args.opponent_a_life,
            opponent_b_life=args.opponent_b_life,
            opponent_c_life=args.opponent_c_life,
        )
        out = create_personal_state_from_tts_annotations(
            annotations_path=args.annotations,
            manifest_path=args.manifest,
            db_path=args.db,
            out_path=args.out,
            turn=table_status.turn,
            phase=table_status.phase,
            life=table_status.life,
            available_mana=table_status.available_mana,
            lands_played_this_turn=table_status.lands_played_this_turn,
            commander_casts=table_status.commander_casts,
            confidence=table_status.confidence,
            opponent_a_life=table_status.opponent_a_life,
            opponent_b_life=table_status.opponent_b_life,
            opponent_c_life=table_status.opponent_c_life,
        )
        print(f"Saved personal state from TTS annotations: {out}")
        print("Next: python -m mtg_ai recommend --state " + str(out) + " --generate-actions")
        return 0

    if args.cmd == "recommend-from-tts-annotations":
        report = run_tts_recommendation_pipeline(
            TTSRecommendationConfig(
                annotations_path=Path(args.annotations),
                manifest_path=Path(args.manifest),
                out_dir=Path(args.out_dir),
                db_path=Path(args.db),
                table_status_path=Path(args.table_status) if args.table_status else None,
                turn=args.turn,
                phase=args.phase,
                life=args.life,
                available_mana=args.available_mana,
                lands_played_this_turn=args.lands_played_this_turn,
                commander_casts=args.commander_casts,
                confidence=args.confidence,
                opponent_a_life=args.opponent_a_life,
                opponent_b_life=args.opponent_b_life,
                opponent_c_life=args.opponent_c_life,
                top_k=args.top_k,
                model_path=Path(args.model) if args.model else None,
                forge_prior_path=Path(args.forge_prior) if args.forge_prior else None,
                state_path=Path(args.state_out) if args.state_out else None,
                text_report_path=Path(args.text_report) if args.text_report else None,
                json_report_path=Path(args.json_report) if args.json_report else None,
            )
        )
        print(json.dumps(report, ensure_ascii=False, indent=2))
        print(f"Saved state: {report['state']}")
        print(f"Saved text report: {report['text_report']}")
        print(f"Saved JSON report: {report['json_report']}")
        return 0

    if args.cmd == "build-card-image-cache":
        out = build_personal_card_image_cache(
            manifest_path=args.manifest,
            db_path=args.db,
            out_path=args.out,
            image_dir=args.image_dir,
            max_cards=args.max_cards,
            force=args.force,
        )
        print(f"Saved card image cache: {out}")
        return 0

    if args.cmd == "suggest-tts-card-names":
        out = suggest_tts_card_names(
            annotations_path=args.annotations,
            cache_path=args.cache,
            out_path=args.out,
            csv_path=args.csv,
            top_k=args.top_k,
            fill_threshold=args.fill_threshold,
        )
        print(f"Saved TTS card-name suggestions: {out}")
        if args.csv:
            print(f"Saved CSV suggestions: {args.csv}")
        return 0

    if args.cmd == "recommend-from-tts-screenshot":
        report = run_tts_screenshot_recommendation_pipeline(
            TTSScreenshotRecommendationConfig(
                image_path=Path(args.image),
                manifest_path=Path(args.manifest),
                out_dir=Path(args.out_dir),
                db_path=Path(args.db),
                image_cache_path=Path(args.image_cache) if args.image_cache else None,
                zone_calibration_path=Path(args.zone_calibration) if args.zone_calibration else None,
                fill_threshold=args.fill_threshold,
                table_status_path=Path(args.table_status) if args.table_status else None,
                turn=args.turn,
                phase=args.phase,
                life=args.life,
                available_mana=args.available_mana,
                lands_played_this_turn=args.lands_played_this_turn,
                commander_casts=args.commander_casts,
                confidence=args.confidence,
                opponent_a_life=args.opponent_a_life,
                opponent_b_life=args.opponent_b_life,
                opponent_c_life=args.opponent_c_life,
                top_k=args.top_k,
                model_path=Path(args.model) if args.model else None,
                forge_prior_path=Path(args.forge_prior) if args.forge_prior else None,
            )
        )
        print(json.dumps(report, ensure_ascii=False, indent=2))
        print(f"Saved annotations: {report['raw_annotations']}")
        if report.get("suggested_annotations"):
            print(f"Saved suggested annotations: {report['suggested_annotations']}")
        print(f"Saved state: {report['state']}")
        print(f"Saved text report: {report['text_report']}")
        print(f"Saved JSON report: {report['json_report']}")
        return 0

    if args.cmd == "enrich-state":
        out = enrich_state_file(args.state, args.db, args.out)
        print(f"Saved enriched state: {out}")
        return 0

    if args.cmd == "forge-status":
        out = write_forge_status(args.out, forge_home=args.forge_home)
        print(f"Saved Forge status: {out}")
        return 0

    if args.cmd == "export-forge-decks":
        if not args.deck and not args.folder:
            parser.error("export-forge-decks requires --deck or --folder")
        if args.deck and args.folder:
            parser.error("export-forge-decks accepts only one of --deck or --folder")
        if args.deck:
            paths = [export_single_deck(args.deck, args.out_dir)]
        else:
            paths = export_deck_folder_to_forge(args.folder, args.out_dir)
        for path in paths:
            print(f"Exported: {path}")
        return 0

    if args.cmd == "forge-sim":
        result = run_forge_sim(
            deck_paths=args.deck,
            out_log=args.out,
            games=args.games,
            forge_home=args.forge_home,
            game_format=args.format,
            quiet=not args.verbose,
        )
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0

    if args.cmd == "parse-forge-log":
        out = write_forge_events_jsonl(args.log, args.out)
        print(f"Saved Forge events: {out}")
        return 0

    if args.cmd == "forge-log-to-training":
        out = write_forge_training_jsonl(args.log, args.out)
        print(f"Saved Forge training rows: {out}")
        return 0

    if args.cmd == "forge-log-to-states":
        out = write_forge_state_snapshots_jsonl(args.log, args.out, db_path=args.db)
        print(f"Saved Forge state snapshots: {out}")
        return 0

    if args.cmd == "extract-forge-state":
        out = write_first_forge_state_json(args.snapshots, args.out, index=args.index)
        print(f"Saved Forge-derived state: {out}")
        return 0

    if args.cmd == "train-forge-prior":
        metrics = train_forge_prior_file(
            rows_path=args.rows,
            out_model=args.out,
            report_path=args.report,
            db_path=args.db,
            epochs=args.epochs,
            learning_rate=args.learning_rate,
        )
        print(json.dumps(metrics, ensure_ascii=False, indent=2))
        print(f"Saved Forge prior model: {args.out}")
        print(f"Saved report: {args.report}")
        return 0

    if args.cmd == "train-forge-state-policy":
        metrics = train_policy_from_forge_snapshots(
            snapshots_path=args.snapshots,
            out_model=args.out,
            report_path=args.report,
            epochs=args.epochs,
            learning_rate=args.learning_rate,
        )
        print(json.dumps(metrics, ensure_ascii=False, indent=2))
        print(f"Saved Forge state policy model: {args.out}")
        print(f"Saved report: {args.report}")
        return 0

    if args.cmd == "evaluate-forge-state-policy":
        metrics = evaluate_policy_on_forge_snapshots(
            snapshots_path=args.snapshots,
            model_path=args.model,
            report_path=args.report,
        )
        print(json.dumps(metrics, ensure_ascii=False, indent=2))
        print(f"Saved report: {args.report}")
        return 0

    if args.cmd == "evaluate-target-benchmark":
        metrics = evaluate_target_selection_benchmark(
            model_path=args.model,
            base_state_path=args.state,
            report_path=args.report,
            cases=args.cases,
            seed=args.seed,
        )
        print(json.dumps(metrics, ensure_ascii=False, indent=2))
        print(f"Saved report: {args.report}")
        return 0

    if args.cmd == "forge-training-pipeline":
        report = run_forge_training_pipeline(
            ForgeTrainingPipelineConfig(
                deck_dir=Path(args.deck_dir),
                out_dir=Path(args.out_dir),
                db_path=Path(args.db),
                games_per_matchup=args.games_per_matchup,
                max_matchups=args.max_matchups,
                reuse_existing_logs=args.reuse_existing_logs,
                dry_run=args.dry_run,
                verbose_forge=args.verbose_forge,
                prior_model=Path(args.prior_model),
                prior_report=Path(args.prior_report),
                state_model=Path(args.state_model),
                state_report=Path(args.state_report),
                eval_report=Path(args.eval_report),
            )
        )
        print(json.dumps(report, ensure_ascii=False, indent=2))
        print(f"Saved manifest: {report['manifest']}")
        return 0

    if args.cmd == "forge-legal-actions":
        state = load_state(args.state)
        actions = ForgeProbeRulesEngine().legal_actions(state)
        if args.json:
            print(json.dumps([action.to_dict() for action in actions], ensure_ascii=False, indent=2))
        else:
            for action in actions:
                print(action.text)
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
