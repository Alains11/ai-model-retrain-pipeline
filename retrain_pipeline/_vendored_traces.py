# Vendored fallback copy. Delete once loop-core is published and depended on.
"""Suite-wide trace contract: JSONL events shared by all six suite repos.

One JSON object per line, with exactly these fields:

- ``trace_id``: str, uuid4 hex by default
- ``repo``: str, non-empty (this repo: ``ai-model-retrain-pipeline``)
- ``pillar``: one of ``"operate"``, ``"verify"``, ``"govern"``
- ``event``: str, non-empty, dotted (e.g. ``"model.promoted"``)
- ``severity``: one of ``"debug"``, ``"info"``, ``"warning"``, ``"error"``,
  ``"critical"`` (default ``"info"``)
- ``payload``: dict (default ``{}``)
- ``timestamp``: ISO-8601 UTC string (e.g. ``2026-12-31T04:00:00Z``)

This repo is the suite's Improve & Govern pillar, so traces it emits itself
(audit log entries) use pillar ``"govern"``; traces it ingests from sibling
repos may carry any pillar.
"""

from __future__ import annotations

import json
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

REPO_NAME = "ai-model-retrain-pipeline"
PILLAR = "govern"

PILLARS = frozenset({"operate", "verify", "govern"})
SEVERITIES = frozenset({"debug", "info", "warning", "error", "critical"})
TRACE_FIELDS = frozenset(
    {"trace_id", "repo", "pillar", "event", "severity", "payload", "timestamp"}
)


def _utc_now_iso() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _validate_timestamp(value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("trace timestamp must be a non-empty ISO-8601 UTC string")
    text = value.strip()
    candidate = text[:-1] + "+00:00" if text.endswith(("Z", "z")) else text
    try:
        parsed = datetime.fromisoformat(candidate)
    except ValueError as exc:
        raise ValueError(f"trace timestamp is not ISO-8601: {value!r}") from exc
    if parsed.tzinfo is None or parsed.utcoffset() != UTC.utcoffset(parsed):
        raise ValueError(f"trace timestamp must be in UTC: {value!r}")
    return text


def validate_trace(obj: Any) -> dict[str, Any]:
    """Validate ``obj`` against the trace contract, returning a clean copy.

    Raises ``ValueError`` for a non-dict object, missing or extra fields,
    missing/invalid pillar or severity, a non-dict payload, an empty
    repo/event/trace_id, or a non-UTC / unparseable timestamp.
    """
    if not isinstance(obj, dict):
        raise ValueError(f"trace must be a JSON object, got {type(obj).__name__}")
    keys = set(obj)
    if keys != TRACE_FIELDS:
        missing = sorted(TRACE_FIELDS - keys)
        extra = sorted(keys - TRACE_FIELDS)
        parts = []
        if missing:
            parts.append(f"missing fields: {', '.join(missing)}")
        if extra:
            parts.append(f"unexpected fields: {', '.join(extra)}")
        raise ValueError("invalid trace fields (" + "; ".join(parts) + ")")

    trace_id = obj["trace_id"]
    if not isinstance(trace_id, str) or not trace_id.strip():
        raise ValueError("trace trace_id must be a non-empty string")
    repo = obj["repo"]
    if not isinstance(repo, str) or not repo.strip():
        raise ValueError("trace repo must be a non-empty string")
    pillar = obj["pillar"]
    if pillar not in PILLARS:
        raise ValueError(f"trace pillar must be one of {sorted(PILLARS)}, got {pillar!r}")
    event = obj["event"]
    if not isinstance(event, str) or not event.strip():
        raise ValueError("trace event must be a non-empty string")
    severity = obj["severity"]
    if severity not in SEVERITIES:
        raise ValueError(f"trace severity must be one of {sorted(SEVERITIES)}, got {severity!r}")
    payload = obj["payload"]
    if not isinstance(payload, dict):
        raise ValueError("trace payload must be a dict")
    timestamp = _validate_timestamp(obj["timestamp"])

    return {
        "trace_id": trace_id,
        "repo": repo,
        "pillar": pillar,
        "event": event,
        "severity": severity,
        "payload": dict(payload),
        "timestamp": timestamp,
    }


def make_trace(
    repo: str,
    pillar: str,
    event: str,
    severity: str = "info",
    payload: dict[str, Any] | None = None,
    trace_id: str | None = None,
    timestamp: str | None = None,
) -> dict[str, Any]:
    """Build and validate a trace dict, filling in contract defaults."""
    return validate_trace(
        {
            "trace_id": trace_id if trace_id is not None else uuid.uuid4().hex,
            "repo": repo,
            "pillar": pillar,
            "event": event,
            "severity": severity,
            "payload": payload if payload is not None else {},
            "timestamp": timestamp if timestamp is not None else _utc_now_iso(),
        }
    )


def emit_trace(path: str | Path, trace: dict[str, Any]) -> dict[str, Any]:
    """Validate ``trace`` and append it as one JSONL line to ``path``.

    Parent directories are created as needed. Returns the validated trace.
    """
    validated = validate_trace(trace)
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(validated, ensure_ascii=False, sort_keys=True) + "\n")
    return validated


def read_traces(path: str | Path) -> list[dict[str, Any]]:
    """Read and validate every trace in the JSONL file at ``path``.

    Blank lines are skipped. Invalid JSON or a contract violation raises
    ``ValueError`` naming the offending line; a missing file raises
    ``FileNotFoundError``.
    """
    traces: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                parsed = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: invalid JSON: {exc}") from exc
            try:
                traces.append(validate_trace(parsed))
            except ValueError as exc:
                raise ValueError(f"{path}:{line_number}: {exc}") from exc
    return traces


def emit_audit_event(
    audit_path: str | Path,
    event: str,
    payload: dict[str, Any] | None = None,
    *,
    severity: str = "info",
) -> dict[str, Any]:
    """Append a govern-pillar audit trace for this repo to ``audit_path``."""
    return emit_trace(
        audit_path,
        make_trace(REPO_NAME, PILLAR, event, severity=severity, payload=payload),
    )
