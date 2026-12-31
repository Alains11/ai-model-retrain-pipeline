"""Ingest sibling-repo JSONL traces (Verify findings) into dataset curation.

Each incoming line is validated against the suite trace contract, its
payload is run through the existing PII scrubber (recursively, keys and
values) before anything is stored, and the scrubbed trace is appended to
``ingested_traces.jsonl`` under the output directory. Traces that carry a
usable correction (``prompt``/``completion``, ``edited_output``, an
``expected`` value, a ``fix``, ...) also become curation-ready
``{prompt, completion}`` records in ``trace_feedback.jsonl``, which
``retrain curate`` / :func:`curate_dataset` can split into train/eval sets
directly (pass ``curate=True`` to do that in the same step).

Ingestion is idempotent by ``trace_id``: re-ingesting the same file stores
nothing twice. Every run appends a govern-pillar ``traces.ingested`` audit
trace (counts only, never payload content) to the audit JSONL.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from retrain_pipeline.data import curate_dataset, scrub_pii
from retrain_pipeline.traces import emit_audit_event, read_traces, validate_trace

INGESTED_TRACES_FILENAME = "ingested_traces.jsonl"
TRACE_FEEDBACK_FILENAME = "trace_feedback.jsonl"
DEFAULT_AUDIT_FILENAME = "audit.jsonl"

_PROMPT_FIELDS = ("prompt", "input", "question")
_COMPLETION_FIELDS = (
    "completion",
    "edited_output",
    "expected",
    "expected_output",
    "fix",
    "recommendation",
    "resolution",
)
_DETAIL_FIELDS = ("message", "detail", "check", "title", "name")


@dataclass(frozen=True)
class TraceIngestionResult:
    """Summary of one trace-ingestion run."""

    source_path: str
    ingested_traces_path: str
    trace_feedback_path: str
    audit_path: str
    total_lines: int
    invalid_traces: int
    duplicate_traces: int
    stored_traces: int
    curation_records: int
    skipped_without_completion: int
    pii_redactions: int
    source_repos: list[str] = field(default_factory=list)
    manifest: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize the result to a JSON-compatible dictionary."""
        return asdict(self)


def scrub_payload(payload: dict[str, Any]) -> tuple[dict[str, Any], int]:
    """Recursively PII-scrub every string key/value in ``payload``.

    Returns ``(scrubbed_payload, redaction_count)`` using the existing
    :func:`retrain_pipeline.data.scrub_pii` patterns.
    """
    scrubbed, count = _scrub_value(payload)
    assert isinstance(scrubbed, dict)
    return scrubbed, count


def _scrub_value(value: Any) -> tuple[Any, int]:
    if isinstance(value, str):
        return scrub_pii(value)
    if isinstance(value, dict):
        total = 0
        scrubbed: dict[str, Any] = {}
        for key, item in value.items():
            clean_key, key_count = scrub_pii(str(key))
            clean_item, item_count = _scrub_value(item)
            scrubbed[clean_key] = clean_item
            total += key_count + item_count
        return scrubbed, total
    if isinstance(value, (list, tuple)):
        total = 0
        items: list[Any] = []
        for item in value:
            clean_item, item_count = _scrub_value(item)
            items.append(clean_item)
            total += item_count
        return items, total
    return value, 0


def _as_text(value: Any) -> str | None:
    if isinstance(value, str):
        return value.strip() or None
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False, sort_keys=True) if value else None
    if isinstance(value, (int, float, bool)):
        return str(value)
    return None


def _first_text(payload: dict[str, Any], fields: tuple[str, ...]) -> str | None:
    for name in fields:
        text = _as_text(payload.get(name))
        if text is not None:
            return text
    return None


def trace_to_curation_record(trace: dict[str, Any]) -> dict[str, Any] | None:
    """Convert a scrubbed trace into a ``{prompt, completion}`` record.

    Returns ``None`` when the payload carries no usable completion /
    expected / fix value to learn from.
    """
    payload = trace["payload"]
    completion = _first_text(payload, _COMPLETION_FIELDS)
    if completion is None:
        return None
    prompt = _first_text(payload, _PROMPT_FIELDS)
    if prompt is None:
        detail = _first_text(payload, _DETAIL_FIELDS)
        prompt = f"Resolve {trace['event']} finding from {trace['repo']}"
        if detail is not None:
            prompt = f"{prompt}: {detail}"
    return {
        "id": trace["trace_id"],
        "prompt": prompt,
        "completion": completion,
        "source": f"trace:{trace['repo']}",
        "metadata": {
            "trace_id": trace["trace_id"],
            "repo": trace["repo"],
            "pillar": trace["pillar"],
            "event": trace["event"],
            "severity": trace["severity"],
            "timestamp": trace["timestamp"],
        },
    }


def _existing_ids(path: Path, *, traces: bool) -> set[str]:
    if not path.is_file():
        return set()
    if traces:
        return {trace["trace_id"] for trace in read_traces(path)}
    ids: set[str] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        try:
            parsed = json.loads(stripped)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict) and parsed.get("id") is not None:
            ids.add(str(parsed["id"]))
    return ids


def _append_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    if not records:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")


def ingest_traces(
    trace_path: str | Path,
    out_dir: str | Path,
    *,
    audit_path: str | Path | None = None,
    curate: bool = False,
    eval_ratio: float = 0.2,
    seed: int = 42,
) -> TraceIngestionResult:
    """Ingest a JSONL trace file into ``out_dir``, scrubbing payload PII.

    Invalid lines are counted and skipped rather than aborting the batch.
    With ``curate=True`` the accumulated ``trace_feedback.jsonl`` is also
    run through :func:`curate_dataset` into ``out_dir/curated``.
    """
    source = Path(trace_path)
    if not source.is_file():
        raise FileNotFoundError(f"Trace file not found: {source}")
    output_dir = Path(out_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    ingested_path = output_dir / INGESTED_TRACES_FILENAME
    feedback_path = output_dir / TRACE_FEEDBACK_FILENAME
    audit = Path(audit_path) if audit_path is not None else output_dir / DEFAULT_AUDIT_FILENAME

    known_trace_ids = _existing_ids(ingested_path, traces=True)
    known_record_ids = _existing_ids(feedback_path, traces=False)

    total = 0
    invalid = 0
    duplicates = 0
    redactions = 0
    skipped_without_completion = 0
    source_repos: set[str] = set()
    new_traces: list[dict[str, Any]] = []
    new_records: list[dict[str, Any]] = []

    for line in source.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        total += 1
        try:
            trace = validate_trace(json.loads(stripped))
        except (json.JSONDecodeError, ValueError):
            invalid += 1
            continue
        if trace["trace_id"] in known_trace_ids:
            duplicates += 1
            continue
        known_trace_ids.add(trace["trace_id"])
        source_repos.add(str(trace["repo"]))

        scrubbed_payload, count = scrub_payload(trace["payload"])
        redactions += count
        scrubbed_trace = {**trace, "payload": scrubbed_payload}
        new_traces.append(scrubbed_trace)

        record = trace_to_curation_record(scrubbed_trace)
        if record is None:
            skipped_without_completion += 1
        elif record["id"] not in known_record_ids:
            known_record_ids.add(str(record["id"]))
            new_records.append(record)

    _append_jsonl(ingested_path, new_traces)
    _append_jsonl(feedback_path, new_records)
    # Keep both outputs present (possibly empty) so callers can rely on them.
    ingested_path.touch(exist_ok=True)
    feedback_path.touch(exist_ok=True)

    manifest: dict[str, Any] | None = None
    if curate:
        if not known_record_ids:
            raise ValueError(
                "No curation records available from ingested traces; "
                "payloads need a completion/edited_output/expected/fix value."
            )
        manifest = curate_dataset(
            feedback_path,
            output_dir / "curated",
            eval_ratio=eval_ratio,
            seed=seed,
        ).to_dict()

    result = TraceIngestionResult(
        source_path=str(source),
        ingested_traces_path=str(ingested_path),
        trace_feedback_path=str(feedback_path),
        audit_path=str(audit),
        total_lines=total,
        invalid_traces=invalid,
        duplicate_traces=duplicates,
        stored_traces=len(new_traces),
        curation_records=len(new_records),
        skipped_without_completion=skipped_without_completion,
        pii_redactions=redactions,
        source_repos=sorted(source_repos),
        manifest=manifest,
    )
    emit_audit_event(
        audit,
        "traces.ingested",
        {
            "source_file": source.name,
            "source_repos": result.source_repos,
            "total_lines": total,
            "invalid_traces": invalid,
            "duplicate_traces": duplicates,
            "stored_traces": result.stored_traces,
            "curation_records": result.curation_records,
            "skipped_without_completion": skipped_without_completion,
            "pii_redactions": redactions,
            "curated": curate,
        },
    )
    return result
