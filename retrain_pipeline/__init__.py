"""Local-first open-source LLM fine-tuning and retraining pipeline."""

from retrain_pipeline.dashboard import build_dashboard_state, create_dashboard_server
from retrain_pipeline.data import CurationManifest, curate_dataset, scrub_pii
from retrain_pipeline.evaluator import EvalReport, EvalThresholds, evaluate_predictions
from retrain_pipeline.registry import ModelEntry, ModelRegistry
from retrain_pipeline.trace_ingestion import TraceIngestionResult, ingest_traces
from retrain_pipeline.traces import emit_trace, make_trace, read_traces, validate_trace
from retrain_pipeline.trainer import (
    MockTrainer,
    TrainingConfig,
    TrainingResult,
    create_trainer,
    render_ollama_export,
)

__all__ = [
    "CurationManifest",
    "EvalReport",
    "EvalThresholds",
    "MockTrainer",
    "ModelEntry",
    "ModelRegistry",
    "TrainingConfig",
    "TraceIngestionResult",
    "TrainingResult",
    "build_dashboard_state",
    "create_dashboard_server",
    "create_trainer",
    "curate_dataset",
    "evaluate_predictions",
    "render_ollama_export",
    "emit_trace",
    "ingest_traces",
    "make_trace",
    "read_traces",
    "scrub_pii",
    "validate_trace",
]

__version__ = "0.1.0"
