"""Tests for ingesting sibling JSONL traces into dataset curation."""

from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from typing import Any

from retrain_pipeline.cli import main
from retrain_pipeline.trace_ingestion import ingest_traces, scrub_payload
from retrain_pipeline.traces import make_trace, read_traces

PII_VALUES = (
    "jane.doe@example.com",
    "(555) 234-5678",
    "123-45-6789",
    "sk-abcdefghijklmnopqrstuvwxyz0123456789",
)


def _write_traces(path: Path, traces: list[dict[str, Any]]) -> None:
    path.write_text(
        "".join(json.dumps(trace) + "\n" for trace in traces),
        encoding="utf-8",
    )


def _finding(trace_id: str, payload: dict[str, Any]) -> dict[str, Any]:
    return make_trace(
        "ai-qa-website-tester",
        "verify",
        "check.failed",
        severity="warning",
        payload=payload,
        trace_id=trace_id,
        timestamp="2026-12-31T04:00:00Z",
    )


class TestTraceIngestion(unittest.TestCase):
    def test_scrub_payload_recurses_into_nested_values_and_keys(self) -> None:
        scrubbed, count = scrub_payload(
            {
                "contact jane.doe@example.com": {
                    "notes": ["call (555) 234-5678", {"ssn": "123-45-6789"}],
                    "attempts": 2,
                }
            }
        )
        self.assertGreaterEqual(count, 3)
        rendered = json.dumps(scrubbed)
        for value in PII_VALUES[:3]:
            self.assertNotIn(value, rendered)
        self.assertIn("[REDACTED_EMAIL]", rendered)

    def test_ingest_scrubs_pii_before_storing_and_builds_curation_records(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "verify-traces.jsonl"
            _write_traces(
                source,
                [
                    _finding(
                        "trace-1",
                        {
                            "prompt": "Email jane.doe@example.com about the failure",
                            "completion": "Call (555) 234-5678, SSN 123-45-6789",
                            "api_key": "sk-abcdefghijklmnopqrstuvwxyz0123456789",
                            "nested": {"owner": "jane.doe@example.com"},
                        },
                    ),
                    _finding(
                        "trace-2",
                        {"message": "Title mismatch for jane.doe@example.com", "expected": "Home"},
                    ),
                    _finding("trace-3", {"message": "No correction recorded"}),
                ],
            )
            out_dir = root / "ingested"
            result = ingest_traces(source, out_dir)

            self.assertEqual(result.total_lines, 3)
            self.assertEqual(result.stored_traces, 3)
            self.assertEqual(result.curation_records, 2)
            self.assertEqual(result.skipped_without_completion, 1)
            self.assertGreaterEqual(result.pii_redactions, 5)
            self.assertEqual(result.source_repos, ["ai-qa-website-tester"])

            stored_text = Path(result.ingested_traces_path).read_text(encoding="utf-8")
            feedback_text = Path(result.trace_feedback_path).read_text(encoding="utf-8")
            for value in PII_VALUES:
                self.assertNotIn(value, stored_text)
                self.assertNotIn(value, feedback_text)
            self.assertIn("[REDACTED_EMAIL]", stored_text)
            self.assertIn("[REDACTED_API_KEY]", stored_text)

            stored = read_traces(result.ingested_traces_path)
            self.assertEqual([t["trace_id"] for t in stored], ["trace-1", "trace-2", "trace-3"])
            records = [json.loads(line) for line in feedback_text.splitlines()]
            self.assertEqual(records[0]["id"], "trace-1")
            self.assertEqual(records[0]["source"], "trace:ai-qa-website-tester")
            # Finding without an explicit prompt gets a synthesized one.
            self.assertIn("check.failed", records[1]["prompt"])
            self.assertEqual(records[1]["completion"], "Home")

            audit = read_traces(result.audit_path)
            self.assertEqual(len(audit), 1)
            self.assertEqual(audit[0]["repo"], "ai-model-retrain-pipeline")
            self.assertEqual(audit[0]["pillar"], "govern")
            self.assertEqual(audit[0]["event"], "traces.ingested")
            self.assertEqual(audit[0]["payload"]["stored_traces"], 3)
            for value in PII_VALUES:
                self.assertNotIn(value, json.dumps(audit))

    def test_ingest_counts_invalid_and_duplicate_lines(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "traces.jsonl"
            trace = _finding("trace-1", {"prompt": "p", "completion": "c"})
            source.write_text(
                json.dumps(trace)
                + "\n{not json\n"
                + json.dumps({**trace, "trace_id": "trace-2", "pillar": "bogus"})
                + "\n",
                encoding="utf-8",
            )
            out_dir = root / "out"
            first = ingest_traces(source, out_dir)
            self.assertEqual(
                (first.total_lines, first.invalid_traces, first.stored_traces), (3, 2, 1)
            )

            second = ingest_traces(source, out_dir)
            self.assertEqual(second.stored_traces, 0)
            self.assertEqual(second.duplicate_traces, 1)
            self.assertEqual(second.curation_records, 0)
            self.assertEqual(len(read_traces(first.ingested_traces_path)), 1)
            # Both runs are audited.
            self.assertEqual(len(read_traces(first.audit_path)), 2)

    def test_ingest_with_curate_writes_train_eval_splits(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "traces.jsonl"
            _write_traces(
                source,
                [
                    _finding(f"trace-{i}", {"prompt": f"prompt {i}", "completion": f"fix {i}"})
                    for i in range(4)
                ],
            )
            result = ingest_traces(source, root / "out", curate=True, eval_ratio=0.25)
            self.assertIsNotNone(result.manifest)
            assert result.manifest is not None
            self.assertEqual(
                result.manifest["train_count"] + result.manifest["eval_count"],
                4,
            )
            self.assertTrue(Path(result.manifest["train_path"]).is_file())
            self.assertTrue((root / "out" / "curated" / "manifest.json").is_file())

    def test_ingest_missing_source_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileNotFoundError):
                ingest_traces(Path(tmp) / "missing.jsonl", Path(tmp) / "out")

    def test_cli_ingest_traces(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "traces.jsonl"
            _write_traces(
                source,
                [_finding("trace-1", {"prompt": "mail a@b.example.com", "expected": "ok"})],
            )
            audit_path = root / "custom-audit.jsonl"
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                code = main(
                    [
                        "ingest-traces",
                        "--traces",
                        str(source),
                        "--out-dir",
                        str(root / "out"),
                        "--audit-log",
                        str(audit_path),
                    ]
                )
            self.assertEqual(code, 0)
            payload = json.loads(buf.getvalue())
            self.assertEqual(payload["stored_traces"], 1)
            self.assertEqual(payload["audit_path"], str(audit_path))
            self.assertEqual(read_traces(audit_path)[0]["event"], "traces.ingested")
            stored = Path(payload["ingested_traces_path"]).read_text(encoding="utf-8")
            self.assertNotIn("a@b.example.com", stored)


if __name__ == "__main__":
    unittest.main()
