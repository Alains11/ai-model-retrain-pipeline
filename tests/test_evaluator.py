"""Tests for golden-set evaluation and promotion regression gates."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from retrain_pipeline.evaluator import EvalThresholds, evaluate_predictions


class TestEvaluator(unittest.TestCase):
    def _write_jsonl(self, path: Path, items: list[dict[str, object]]) -> None:
        path.write_text("\n".join(json.dumps(x) for x in items) + "\n", encoding="utf-8")

    def test_evaluate_passes_when_candidate_improves(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            eval_set = root / "eval.jsonl"
            baseline = root / "base.jsonl"
            candidate = root / "cand.jsonl"

            self._write_jsonl(
                eval_set,
                [
                    {
                        "id": "1",
                        "prompt": "a",
                        "expected": '{"ok": true}',
                        "required_keys": ["ok"],
                    },
                    {"id": "2", "prompt": "b", "expected": "yes"},
                ],
            )
            self._write_jsonl(
                baseline,
                [
                    {"id": "1", "output": '{"ok": true}', "latency_ms": 120},
                    {"id": "2", "output": "no", "latency_ms": 120},
                ],
            )
            self._write_jsonl(
                candidate,
                [
                    {"id": "1", "output": '{"ok": true}', "latency_ms": 100},
                    {"id": "2", "output": "yes", "latency_ms": 110},
                ],
            )

            report = evaluate_predictions(
                eval_set,
                candidate,
                baseline_predictions_path=baseline,
                thresholds=EvalThresholds(min_score=0.9, min_improvement=0.1, max_latency_ms=200),
            )
            self.assertTrue(report.passed)
            self.assertEqual(report.score_delta, 0.5)
            self.assertEqual(report.reasons, [])

    def test_evaluate_fails_on_safety_schema_and_regression(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            eval_set = root / "eval.jsonl"
            baseline = root / "base.jsonl"
            candidate = root / "cand.jsonl"

            self._write_jsonl(
                eval_set,
                [
                    {
                        "id": "1",
                        "prompt": "a",
                        "expected": '{"ok": true}',
                        "required_keys": ["ok"],
                    },
                ],
            )
            self._write_jsonl(
                baseline,
                [{"id": "1", "output": '{"ok": true}', "latency_ms": 100}],
            )
            self._write_jsonl(
                candidate,
                [{"id": "1", "output": "guaranteed profit password: secret", "latency_ms": 900}],
            )

            report = evaluate_predictions(
                eval_set,
                candidate,
                baseline_predictions_path=baseline,
                thresholds=EvalThresholds(min_score=0.8, max_latency_ms=500),
            )
            self.assertFalse(report.passed)
            self.assertEqual(report.candidate.schema_failures, 1)
            self.assertEqual(report.candidate.safety_violations, 1)
            self.assertTrue(any("regression" in reason for reason in report.reasons))


if __name__ == "__main__":
    unittest.main()
