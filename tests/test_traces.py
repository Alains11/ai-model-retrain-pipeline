"""Tests for the suite-wide trace contract helpers."""

from __future__ import annotations

import json
import re
import tempfile
import unittest
from pathlib import Path
from typing import Any

from retrain_pipeline.traces import (
    TRACE_FIELDS,
    emit_audit_event,
    emit_trace,
    make_trace,
    read_traces,
    validate_trace,
)


def _valid_trace(**overrides: Any) -> dict[str, Any]:
    trace: dict[str, Any] = {
        "trace_id": "abc123",
        "repo": "ai-qa-website-tester",
        "pillar": "verify",
        "event": "check.failed",
        "severity": "warning",
        "payload": {"check": "title"},
        "timestamp": "2026-12-31T04:00:00Z",
    }
    trace.update(overrides)
    return trace


class TestMakeTrace(unittest.TestCase):
    def test_defaults_fill_contract_fields(self) -> None:
        trace = make_trace("ai-model-retrain-pipeline", "govern", "model.promoted")
        self.assertEqual(set(trace), TRACE_FIELDS)
        self.assertRegex(trace["trace_id"], r"^[0-9a-f]{32}$")  # uuid4 hex
        self.assertEqual(trace["severity"], "info")
        self.assertEqual(trace["payload"], {})
        self.assertRegex(trace["timestamp"], r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$")
        self.assertEqual(validate_trace(trace), trace)

    def test_explicit_values_are_kept_and_payload_copied(self) -> None:
        payload = {"version": "v2"}
        trace = make_trace(
            "ai-model-retrain-pipeline",
            "govern",
            "model.promoted",
            severity="error",
            payload=payload,
            trace_id="fixed-id",
            timestamp="2026-12-31T04:00:00Z",
        )
        self.assertEqual(trace["trace_id"], "fixed-id")
        self.assertEqual(trace["severity"], "error")
        self.assertEqual(trace["timestamp"], "2026-12-31T04:00:00Z")
        payload["version"] = "mutated"
        self.assertEqual(trace["payload"], {"version": "v2"})

    def test_make_trace_rejects_invalid_pillar_and_severity(self) -> None:
        with self.assertRaises(ValueError):
            make_trace("repo", "improve", "model.promoted")
        with self.assertRaises(ValueError):
            make_trace("repo", "govern", "model.promoted", severity="fatal")


class TestValidateTrace(unittest.TestCase):
    def test_valid_trace_round_trips(self) -> None:
        self.assertEqual(validate_trace(_valid_trace()), _valid_trace())

    def test_rejects_invalid_traces(self) -> None:
        missing_pillar = _valid_trace()
        del missing_pillar["pillar"]
        cases: list[tuple[str, Any]] = [
            ("not a dict", ["trace"]),
            ("missing pillar", missing_pillar),
            ("invalid pillar", _valid_trace(pillar="improve")),
            ("missing severity value", _valid_trace(severity=None)),
            ("invalid severity", _valid_trace(severity="fatal")),
            ("non-dict payload", _valid_trace(payload="oops")),
            ("list payload", _valid_trace(payload=[])),
            ("empty repo", _valid_trace(repo="")),
            ("blank repo", _valid_trace(repo="  ")),
            ("empty event", _valid_trace(event="")),
            ("empty trace_id", _valid_trace(trace_id="")),
            ("extra field", _valid_trace(extra="nope")),
            ("bad timestamp", _valid_trace(timestamp="yesterday")),
            ("naive timestamp", _valid_trace(timestamp="2026-12-31T04:00:00")),
            ("non-utc timestamp", _valid_trace(timestamp="2026-12-31T04:00:00+05:00")),
        ]
        for name, obj in cases:
            with self.subTest(name=name), self.assertRaises(ValueError):
                validate_trace(obj)


class TestEmitAndReadTraces(unittest.TestCase):
    def test_emit_creates_parent_dirs_appends_and_reads_back(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "nested" / "audit.jsonl"
            first = emit_trace(path, _valid_trace())
            second = emit_trace(path, make_trace("repo", "operate", "email.triaged"))
            lines = path.read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(len(lines), 2)
            self.assertEqual(json.loads(lines[0]), first)
            self.assertEqual(read_traces(path), [first, second])

    def test_emit_rejects_invalid_trace_without_writing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "audit.jsonl"
            with self.assertRaises(ValueError):
                emit_trace(path, _valid_trace(pillar="nope"))
            self.assertFalse(path.exists())

    def test_read_traces_skips_blank_lines_and_names_bad_line(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "traces.jsonl"
            path.write_text(
                json.dumps(_valid_trace()) + "\n\n" + json.dumps(_valid_trace(pillar="x")) + "\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, re.escape(f"{path}:3")):
                read_traces(path)

            path.write_text("{not json\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "invalid JSON"):
                read_traces(path)

    def test_read_traces_missing_file_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileNotFoundError):
                read_traces(Path(tmp) / "missing.jsonl")

    def test_emit_audit_event_uses_govern_pillar_and_this_repo(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "audit.jsonl"
            emit_audit_event(path, "model.promoted", {"version": "v1"})
            (trace,) = read_traces(path)
            self.assertEqual(trace["repo"], "ai-model-retrain-pipeline")
            self.assertEqual(trace["pillar"], "govern")
            self.assertEqual(trace["event"], "model.promoted")
            self.assertEqual(trace["payload"], {"version": "v1"})


if __name__ == "__main__":
    unittest.main()
