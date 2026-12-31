"""Owner-only in-board chat: deterministic answers over a dashboard snapshot.

Stdlib only, no external calls. ``build_snapshot`` copies an allowlisted
summary out of dashboard state (never paths, hyperparameters, or any
secret-looking fields), and ``answer_question`` answers by keyword matching
against that snapshot.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

LOOPBACK_ADDRESSES = frozenset({"127.0.0.1", "::1"})

_HELP = (
    "I can answer questions about this board. Try asking about: "
    "counts (how many models, runs, or evaluations), the best model, "
    "the latest or active model, failures and rollbacks, "
    "metrics (exact match, latency, PII redactions, duplicates), "
    "or a summary of the current status."
)

_MODEL_FIELDS = ("version", "base_model", "backend", "status", "created_at")
_RUN_FIELDS = (
    "run",
    "total_raw_records",
    "invalid_records",
    "duplicate_records",
    "pii_redactions",
    "train_count",
    "eval_count",
    "seed",
)
_METRIC_FIELDS = (
    "total_cases",
    "exact_match_rate",
    "schema_adherence_rate",
    "schema_failures",
    "avg_latency_ms",
    "safety_violations",
)


def is_loopback_address(address: str | None) -> bool:
    """Return True only for the IPv4/IPv6 loopback addresses."""
    return address in LOOPBACK_ADDRESSES


def _as_list(value: Any) -> list[dict[str, Any]]:
    if not isinstance(value, list):
        return []
    return [item for item in value if isinstance(item, dict)]


def _pick(item: Mapping[str, Any], fields: tuple[str, ...]) -> dict[str, Any]:
    return {field: item[field] for field in fields if field in item}


def _number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def _int_total(items: list[dict[str, Any]], field: str) -> int:
    total = 0
    for item in items:
        value = _number(item.get(field))
        if value is not None:
            total += int(value)
    return total


def build_snapshot(state: Mapping[str, Any]) -> dict[str, Any]:
    """Return an allowlisted, secret-free summary of dashboard ``state``."""
    models = [_pick(model, _MODEL_FIELDS) for model in _as_list(state.get("models"))]
    runs = [_pick(run, _RUN_FIELDS) for run in _as_list(state.get("curation_runs"))]
    history = _as_list(state.get("history"))

    evaluations: list[dict[str, Any]] = []
    for evaluation in _as_list(state.get("evaluations")):
        candidate = evaluation.get("candidate")
        reasons = evaluation.get("reasons")
        evaluations.append(
            {
                "version": evaluation.get("version"),
                "passed": bool(evaluation.get("passed", False)),
                "score_delta": _number(evaluation.get("score_delta")),
                "candidate": (
                    _pick(candidate, _METRIC_FIELDS) if isinstance(candidate, dict) else {}
                ),
                "reasons": [str(reason) for reason in reasons] if isinstance(reasons, list) else [],
            }
        )

    failures = [
        {
            "version": evaluation["version"],
            "reasons": evaluation["reasons"],
            "safety_violations": evaluation["candidate"].get("safety_violations"),
        }
        for evaluation in evaluations
        if not evaluation["passed"]
    ]
    rollbacks = [
        {
            "from_version": event.get("from_version"),
            "to_version": event.get("to_version"),
            "reason": event.get("reason"),
        }
        for event in history
        if event.get("action") == "rollback"
    ]

    scored = [
        (rate, evaluation)
        for evaluation in evaluations
        if (rate := _number(evaluation["candidate"].get("exact_match_rate"))) is not None
    ]
    best_model: dict[str, Any] | None = None
    if scored:
        best_rate, best_eval = max(scored, key=lambda pair: pair[0])
        best_model = {
            "version": best_eval["version"],
            "exact_match_rate": best_rate,
            "passed": best_eval["passed"],
            "avg_latency_ms": best_eval["candidate"].get("avg_latency_ms"),
        }

    latest_model: dict[str, Any] | None = None
    if models:
        dated = [model for model in models if isinstance(model.get("created_at"), str)]
        latest_model = (
            max(dated, key=lambda model: str(model["created_at"])) if dated else models[-1]
        )

    rates = [rate for rate, _ in scored]
    latencies = [
        latency
        for evaluation in evaluations
        if (latency := _number(evaluation["candidate"].get("avg_latency_ms"))) is not None
    ]

    return {
        "source": state.get("source"),
        "active_version": state.get("active_version"),
        "counts": {
            "models": len(models),
            "runs": len(runs),
            "evaluations": len(evaluations),
            "passed_evaluations": sum(1 for e in evaluations if e["passed"]),
            "failed_evaluations": len(failures),
            "history_events": len(history),
            "rollbacks": len(rollbacks),
        },
        "models": models,
        "runs": runs,
        "evaluations": evaluations,
        "failures": failures,
        "rollbacks": rollbacks,
        "best_model": best_model,
        "latest_model": latest_model,
        "latest_evaluation": evaluations[-1] if evaluations else None,
        "metrics": {
            "total_raw_records": _int_total(runs, "total_raw_records"),
            "total_invalid_records": _int_total(runs, "invalid_records"),
            "total_duplicate_records": _int_total(runs, "duplicate_records"),
            "total_pii_redactions": _int_total(runs, "pii_redactions"),
            "average_exact_match_rate": (sum(rates) / len(rates)) if rates else None,
            "average_latency_ms": (sum(latencies) / len(latencies)) if latencies else None,
        },
    }


def _pct(value: Any) -> str:
    rate = _number(value)
    return "unknown" if rate is None else f"{rate * 100:.1f}%"


def _counts_answer(snapshot: Mapping[str, Any], question: str) -> str:
    counts = snapshot.get("counts") or {}
    if "model" in question:
        return f"There are {counts.get('models', 0)} registered models."
    if "run" in question:
        return f"There are {counts.get('runs', 0)} curation runs."
    if "eval" in question:
        return (
            f"There are {counts.get('evaluations', 0)} evaluations: "
            f"{counts.get('passed_evaluations', 0)} passed, "
            f"{counts.get('failed_evaluations', 0)} failed."
        )
    return (
        f"Counts: {counts.get('models', 0)} models, {counts.get('runs', 0)} curation runs, "
        f"{counts.get('evaluations', 0)} evaluations "
        f"({counts.get('passed_evaluations', 0)} passed, "
        f"{counts.get('failed_evaluations', 0)} failed), "
        f"{counts.get('history_events', 0)} ledger events, "
        f"{counts.get('rollbacks', 0)} rollbacks."
    )


def _summary_answer(snapshot: Mapping[str, Any]) -> str:
    active = snapshot.get("active_version") or "none"
    return (
        f"Source: {snapshot.get('source') or 'unknown'}. Active model: {active}. "
        + _counts_answer(snapshot, "")
    )


def _failures_answer(snapshot: Mapping[str, Any]) -> str:
    failures = _as_list(snapshot.get("failures"))
    rollbacks = _as_list(snapshot.get("rollbacks"))
    if not failures and not rollbacks:
        return "No failed evaluations or rollbacks are recorded."
    parts = [f"{len(failures)} failed evaluation(s) recorded."]
    for failure in failures:
        reasons = "; ".join(failure.get("reasons") or []) or "no reasons recorded"
        parts.append(f"- {failure.get('version')}: {reasons}")
    if rollbacks:
        parts.append(f"{len(rollbacks)} rollback(s) recorded.")
        for rollback in rollbacks:
            parts.append(
                f"- {rollback.get('from_version')} -> {rollback.get('to_version')}"
                f" ({rollback.get('reason') or 'no reason recorded'})"
            )
    return "\n".join(parts)


def _metrics_answer(snapshot: Mapping[str, Any]) -> str:
    metrics = snapshot.get("metrics") or {}
    latency = _number(metrics.get("average_latency_ms"))
    latency_text = "unknown" if latency is None else f"{latency:.1f} ms"
    return (
        f"Metrics across runs: {metrics.get('total_raw_records', 0)} raw records, "
        f"{metrics.get('total_invalid_records', 0)} invalid, "
        f"{metrics.get('total_duplicate_records', 0)} duplicates removed, "
        f"{metrics.get('total_pii_redactions', 0)} PII redactions. "
        f"Average candidate exact match: {_pct(metrics.get('average_exact_match_rate'))}; "
        f"average candidate latency: {latency_text}."
    )


def answer_question(question: str, snapshot: Mapping[str, Any]) -> str:
    """Answer ``question`` deterministically from ``snapshot`` by keyword."""
    text = " ".join(question.lower().split())
    if not text or any(word in text for word in ("help", "what can you", "topics", "options")):
        return _HELP

    if any(
        word in text
        for word in ("fail", "regression", "rollback", "safety", "violation", "broken", "wrong")
    ):
        return _failures_answer(snapshot)

    if any(word in text for word in ("best", "top model", "highest", "strongest")):
        best = snapshot.get("best_model")
        if not isinstance(best, dict):
            return "No evaluated model yet, so there is no best model to report."
        return (
            f"Best model by exact match is {best.get('version')} at "
            f"{_pct(best.get('exact_match_rate'))} "
            f"({'passed' if best.get('passed') else 'failed'} its evaluation gate)."
        )

    if any(word in text for word in ("active", "current", "promoted", "in production")):
        active = snapshot.get("active_version")
        return f"The active model is {active}." if active else "No model is currently active."

    if any(word in text for word in ("latest", "newest", "recent", "last")):
        latest = snapshot.get("latest_model")
        latest_eval = snapshot.get("latest_evaluation")
        if not isinstance(latest, dict):
            return "No models are registered yet."
        answer = (
            f"Latest model is {latest.get('version')} "
            f"(status: {latest.get('status') or 'unknown'}, "
            f"base: {latest.get('base_model') or 'unknown'})."
        )
        if isinstance(latest_eval, dict):
            gate = "passed" if latest_eval.get("passed") else "failed"
            answer += (
                f" Latest evaluation is {latest_eval.get('version')}, which {gate} "
                f"with exact match "
                f"{_pct((latest_eval.get('candidate') or {}).get('exact_match_rate'))}."
            )
        return answer

    if any(
        word in text
        for word in (
            "metric",
            "pii",
            "redact",
            "duplicate",
            "latency",
            "exact match",
            "score",
            "schema",
        )
    ):
        return _metrics_answer(snapshot)

    if any(word in text for word in ("how many", "count", "number of", "total")):
        return _counts_answer(snapshot, text)

    if any(
        word in text for word in ("summary", "overview", "status", "models", "runs", "evaluations")
    ):
        return _summary_answer(snapshot)

    return _HELP
