"""Tests for data ingestion, PII scrubbing, deduplication, and splits."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from retrain_pipeline.data import curate_dataset, scrub_pii


class TestDataCuration(unittest.TestCase):
    def test_scrub_pii_redacts_common_patterns(self) -> None:
        raw = (
            "Email jane.doe@example.com, call (555) 234-5678, "
            "SSN 123-45-6789, key sk-1234567890abcdef1234."
        )
        cleaned, count = scrub_pii(raw)
        self.assertGreaterEqual(count, 4)
        self.assertIn("[REDACTED_EMAIL]", cleaned)
        self.assertIn("[REDACTED_PHONE]", cleaned)
        self.assertIn("[REDACTED_SSN]", cleaned)
        self.assertIn("[REDACTED_API_KEY]", cleaned)
        self.assertNotIn("jane.doe@example.com", cleaned)
        self.assertNotIn("123-45-6789", cleaned)

    def test_curate_dataset_deduplicates_validates_and_splits(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw_path = root / "raw.jsonl"
            lines = [
                json.dumps(
                    {
                        "id": "1",
                        "prompt": "Contact user@test.com for help.",
                        "edited_output": "Sure, happy to assist.",
                    }
                ),
                json.dumps(
                    {
                        "id": "2",
                        "prompt": "Contact user@test.com for help.",
                        "completion": "Sure, happy to assist.",
                    }
                ),
                json.dumps({"id": "3", "prompt": "Say hi", "completion": "Hello!"}),
                json.dumps({"id": "4", "prompt": "Summarize", "completion": "Short summary."}),
                json.dumps({"id": "5", "prompt": "", "completion": "missing prompt"}),
                "{invalid json",
            ]
            raw_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

            manifest1 = curate_dataset(raw_path, root / "out1", eval_ratio=0.33, seed=7)
            manifest2 = curate_dataset(raw_path, root / "out2", eval_ratio=0.33, seed=7)

            self.assertEqual(manifest1.total_raw_records, 6)
            self.assertEqual(manifest1.invalid_records, 2)
            self.assertEqual(manifest1.duplicate_records, 1)
            self.assertGreaterEqual(manifest1.pii_redactions, 2)
            self.assertEqual(manifest1.train_count + manifest1.eval_count, 3)
            self.assertEqual(manifest1.train_sha256, manifest2.train_sha256)
            self.assertEqual(manifest1.eval_sha256, manifest2.eval_sha256)

    def test_invalid_eval_ratio_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            raw_path = Path(tmp) / "raw.jsonl"
            raw_path.write_text('{"prompt": "a", "completion": "b"}\n', encoding="utf-8")
            with self.assertRaises(ValueError):
                curate_dataset(raw_path, Path(tmp) / "out", eval_ratio=1.0)


if __name__ == "__main__":
    unittest.main()
