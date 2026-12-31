"""Command-line interface for the local-first LLM retraining pipeline."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from retrain_pipeline.dashboard import serve_dashboard
from retrain_pipeline.data import curate_dataset
from retrain_pipeline.evaluator import EvalThresholds, evaluate_predictions
from retrain_pipeline.registry import ModelEntry, ModelRegistry
from retrain_pipeline.trace_ingestion import ingest_traces
from retrain_pipeline.trainer import TrainingConfig, create_trainer


def _print_json(payload: dict[str, Any]) -> None:
    print(json.dumps(payload, indent=2))


def _load_config(config_path: str | None, backend: str | None) -> TrainingConfig:
    cfg = TrainingConfig.from_json(config_path) if config_path else TrainingConfig()
    if backend is not None:
        cfg.backend = backend
    cfg.validate()
    return cfg


def _cmd_curate(args: argparse.Namespace) -> int:
    manifest = curate_dataset(
        raw_path=args.raw,
        out_dir=args.out_dir,
        eval_ratio=args.eval_ratio,
        seed=args.seed,
        scrub=not args.no_scrub,
    )
    _print_json(manifest.to_dict())
    return 0


def _cmd_train(args: argparse.Namespace) -> int:
    cfg = _load_config(args.config, args.backend)
    trainer = create_trainer(cfg)
    result = trainer.train(
        train_file=args.train_file,
        output_dir=args.out_dir,
        version=args.version,
        eval_set_path=args.eval_set,
        dry_run=args.dry_run,
    )
    _print_json(result.to_dict())
    return 0


def _cmd_eval(args: argparse.Namespace) -> int:
    thresholds = EvalThresholds(
        min_score=args.min_score,
        min_improvement=args.min_improvement,
        max_latency_ms=args.max_latency_ms,
        max_safety_violations=args.max_safety_violations,
        max_schema_failures=args.max_schema_failures,
    )
    report = evaluate_predictions(
        eval_set_path=args.eval_set,
        candidate_predictions_path=args.candidate_predictions,
        baseline_predictions_path=args.baseline_predictions,
        thresholds=thresholds,
    )
    if args.out_file:
        out_path = Path(args.out_file)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report.to_dict(), indent=2) + "\n", encoding="utf-8")
    _print_json(report.to_dict())
    return 0 if report.passed else 2


def _cmd_promote(args: argparse.Namespace) -> int:
    registry = ModelRegistry(args.registry, audit_path=args.audit_log)
    eval_metrics: dict[str, Any] | None = None
    if args.eval_report:
        report_data = json.loads(Path(args.eval_report).read_text(encoding="utf-8"))
        if not report_data.get("passed", False) and not args.force:
            print("Refusing to promote: evaluation report did not pass gate.", file=sys.stderr)
            return 2
        eval_metrics = report_data.get("candidate")

    entry = registry.promote(args.version, eval_metrics=eval_metrics, reason=args.reason)
    _print_json(entry.to_dict())
    return 0


def _cmd_rollback(args: argparse.Namespace) -> int:
    registry = ModelRegistry(args.registry, audit_path=args.audit_log)
    entry = registry.rollback(target_version=args.to_version, reason=args.reason)
    _print_json(entry.to_dict())
    return 0


def _cmd_status(args: argparse.Namespace) -> int:
    registry = ModelRegistry(args.registry)
    _print_json(
        {
            "active_version": registry.active_version,
            "models": [entry.to_dict() for entry in registry.list_models()],
            "history_count": len(registry.history),
        }
    )
    return 0


def _cmd_dashboard(args: argparse.Namespace) -> int:
    serve_dashboard(
        host=args.host,
        port=args.port,
        registry_path=args.registry,
        workdir=args.workdir,
        demo=args.demo,
        audit_path=args.audit_log,
    )
    return 0


def _cmd_ingest_traces(args: argparse.Namespace) -> int:
    result = ingest_traces(
        trace_path=args.traces,
        out_dir=args.out_dir,
        audit_path=args.audit_log,
        curate=args.curate,
        eval_ratio=args.eval_ratio,
        seed=args.seed,
    )
    _print_json(result.to_dict())
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    workdir = Path(args.workdir)
    manifest = curate_dataset(
        raw_path=args.raw,
        out_dir=workdir / "data",
        eval_ratio=args.eval_ratio,
        seed=args.seed,
    )

    cfg = _load_config(args.config, args.backend)
    trainer = create_trainer(cfg)
    train_result = trainer.train(
        train_file=manifest.train_path,
        output_dir=workdir / "models" / args.version,
        version=args.version,
        eval_set_path=args.eval_set,
        dry_run=args.dry_run,
    )

    thresholds = EvalThresholds(
        min_score=args.min_score,
        min_improvement=args.min_improvement,
        max_latency_ms=args.max_latency_ms,
    )
    eval_report = evaluate_predictions(
        eval_set_path=args.eval_set,
        candidate_predictions_path=train_result.predictions_path,
        baseline_predictions_path=args.baseline_predictions,
        thresholds=thresholds,
    )
    eval_path = workdir / "eval_report.json"
    eval_path.write_text(json.dumps(eval_report.to_dict(), indent=2) + "\n", encoding="utf-8")

    registry = ModelRegistry(args.registry, audit_path=args.audit_log)
    entry = ModelEntry(
        version=args.version,
        base_model=cfg.base_model,
        backend=cfg.backend,
        dataset_sha256=manifest.dataset_sha256,
        adapter_path=train_result.adapter_path,
        hyperparameters=cfg.to_dict(),
        eval_metrics=eval_report.candidate.to_dict(),
    )
    registry.register(entry)

    promoted = False
    if args.auto_promote and eval_report.passed:
        registry.promote(args.version, eval_metrics=eval_report.candidate.to_dict())
        promoted = True

    _print_json(
        {
            "version": args.version,
            "promoted": promoted,
            "active_version": registry.active_version,
            "eval_passed": eval_report.passed,
            "eval_reasons": eval_report.reasons,
            "manifest": manifest.to_dict(),
            "eval_report": eval_report.to_dict(),
        }
    )
    return 0 if eval_report.passed else 2


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="retrain",
        description="Local-first LLM fine-tuning and retraining pipeline.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    curate_p = sub.add_parser("curate", help="Scrub PII, deduplicate, and split feedback logs.")
    curate_p.add_argument("--raw", required=True, help="Path to raw JSONL feedback log.")
    curate_p.add_argument("--out-dir", required=True, help="Output directory for splits.")
    curate_p.add_argument("--eval-ratio", type=float, default=0.2)
    curate_p.add_argument("--seed", type=int, default=42)
    curate_p.add_argument("--no-scrub", action="store_true")
    curate_p.set_defaults(func=_cmd_curate)

    train_p = sub.add_parser("train", help="Run or stage a LoRA/QLoRA fine-tuning job.")
    train_p.add_argument("--train-file", required=True, help="Path to curated train JSONL.")
    train_p.add_argument("--out-dir", required=True, help="Directory for model artifacts.")
    train_p.add_argument("--config", help="Path to training config JSON.")
    train_p.add_argument("--backend", choices=["mock", "trl_peft", "unsloth"])
    train_p.add_argument("--version", default="v0.1.0")
    train_p.add_argument("--eval-set", help="Optional golden eval JSONL for MockTrainer.")
    train_p.add_argument("--dry-run", action="store_true")
    train_p.set_defaults(func=_cmd_train)

    eval_p = sub.add_parser("eval", help="Evaluate candidate predictions on a golden eval set.")
    eval_p.add_argument("--eval-set", required=True)
    eval_p.add_argument("--candidate-predictions", required=True)
    eval_p.add_argument("--baseline-predictions")
    eval_p.add_argument("--min-score", type=float, default=0.80)
    eval_p.add_argument("--min-improvement", type=float, default=0.0)
    eval_p.add_argument("--max-latency-ms", type=float, default=500.0)
    eval_p.add_argument("--max-safety-violations", type=int, default=0)
    eval_p.add_argument("--max-schema-failures", type=int, default=0)
    eval_p.add_argument("--out-file")
    eval_p.set_defaults(func=_cmd_eval)

    promote_p = sub.add_parser("promote", help="Promote a registered model version to active.")
    promote_p.add_argument("--registry", required=True)
    promote_p.add_argument("--version", required=True)
    promote_p.add_argument("--eval-report")
    promote_p.add_argument("--reason", default="passed_eval_gate")
    promote_p.add_argument("--force", action="store_true")
    promote_p.add_argument("--audit-log", help="Audit JSONL path (default: beside registry).")
    promote_p.set_defaults(func=_cmd_promote)

    rollback_p = sub.add_parser("rollback", help="Roll back the active model version.")
    rollback_p.add_argument("--registry", required=True)
    rollback_p.add_argument("--to-version")
    rollback_p.add_argument("--reason", default="manual_rollback")
    rollback_p.add_argument("--audit-log", help="Audit JSONL path (default: beside registry).")
    rollback_p.set_defaults(func=_cmd_rollback)

    status_p = sub.add_parser("status", help="Inspect model registry status.")
    status_p.add_argument("--registry", required=True)
    status_p.set_defaults(func=_cmd_status)

    dash_p = sub.add_parser("dashboard", help="Launch the local stdlib web dashboard.")
    dash_p.add_argument("--host", default="127.0.0.1")
    dash_p.add_argument("--port", type=int, default=8080)
    dash_p.add_argument("--registry", help="Path to local registry.json.")
    dash_p.add_argument("--workdir", help="Directory to scan for manifest/eval JSON files.")
    dash_p.add_argument("--demo", action="store_true", help="Serve seeded demo data.")
    dash_p.add_argument("--audit-log", help="Audit JSONL path (default: beside registry).")
    dash_p.set_defaults(func=_cmd_dashboard)

    run_p = sub.add_parser("run", help="Run the full curate -> train -> eval -> register flow.")
    run_p.add_argument("--raw", required=True)
    run_p.add_argument("--eval-set", required=True)
    run_p.add_argument("--workdir", required=True)
    run_p.add_argument("--registry", required=True)
    run_p.add_argument("--config")
    run_p.add_argument("--backend", choices=["mock", "trl_peft", "unsloth"], default="mock")
    run_p.add_argument("--version", default="v0.1.0")
    run_p.add_argument("--baseline-predictions")
    run_p.add_argument("--eval-ratio", type=float, default=0.2)
    run_p.add_argument("--seed", type=int, default=42)
    run_p.add_argument("--min-score", type=float, default=0.80)
    run_p.add_argument("--min-improvement", type=float, default=0.0)
    run_p.add_argument("--max-latency-ms", type=float, default=500.0)
    run_p.add_argument("--dry-run", action="store_true")
    run_p.add_argument("--auto-promote", action="store_true")
    run_p.add_argument("--audit-log", help="Audit JSONL path (default: beside registry).")
    run_p.set_defaults(func=_cmd_run)

    ingest_p = sub.add_parser(
        "ingest-traces",
        help="Ingest sibling JSONL traces, scrub payload PII, emit curation records.",
    )
    ingest_p.add_argument("--traces", required=True, help="Path to JSONL trace file.")
    ingest_p.add_argument("--out-dir", required=True, help="Output directory for ingested data.")
    ingest_p.add_argument("--audit-log", help="Audit JSONL path (default: <out-dir>/audit.jsonl).")
    ingest_p.add_argument(
        "--curate",
        action="store_true",
        help="Also curate accumulated trace feedback into train/eval splits.",
    )
    ingest_p.add_argument("--eval-ratio", type=float, default=0.2)
    ingest_p.add_argument("--seed", type=int, default=42)
    ingest_p.set_defaults(func=_cmd_ingest_traces)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point."""
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
