"""Tests for the versioned model registry and rollback ledger."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from retrain_pipeline.registry import ModelEntry, ModelRegistry


class TestModelRegistry(unittest.TestCase):
    def test_register_promote_persist_and_rollback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            reg_path = Path(tmp) / "registry.json"
            registry = ModelRegistry(reg_path)
            registry.register(
                ModelEntry(
                    version="v1",
                    base_model="Qwen/Qwen2.5-7B-Instruct",
                    backend="mock",
                    dataset_sha256="aaa",
                    adapter_path="/tmp/v1",
                )
            )
            registry.register(
                ModelEntry(
                    version="v2",
                    base_model="Qwen/Qwen2.5-7B-Instruct",
                    backend="mock",
                    dataset_sha256="bbb",
                    adapter_path="/tmp/v2",
                )
            )

            registry.promote("v1", eval_metrics={"exact_match_rate": 0.85})
            registry.promote("v2", eval_metrics={"exact_match_rate": 0.92})

            # Reload from disk to verify persistence.
            reloaded = ModelRegistry(reg_path)
            self.assertEqual(reloaded.active_version, "v2")
            self.assertEqual(reloaded.get("v1").status, "archived")

            rolled = reloaded.rollback(reason="latency_spike")
            self.assertEqual(rolled.version, "v1")
            self.assertEqual(reloaded.active_version, "v1")
            self.assertEqual(reloaded.get("v2").status, "rolled_back")

    def test_duplicate_version_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            registry = ModelRegistry(Path(tmp) / "registry.json")
            entry = ModelEntry(
                version="v1",
                base_model="model",
                backend="mock",
                dataset_sha256="abc",
                adapter_path="/tmp/v1",
            )
            registry.register(entry)
            with self.assertRaises(ValueError):
                registry.register(entry)


if __name__ == "__main__":
    unittest.main()
