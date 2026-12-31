"""Tests for the local stdlib web dashboard data loader and HTTP endpoints."""

from __future__ import annotations

import json
import tempfile
import threading
import unittest
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import urlopen

from retrain_pipeline.dashboard import build_dashboard_state, create_dashboard_server
from retrain_pipeline.registry import ModelEntry, ModelRegistry


class TestDashboard(unittest.TestCase):
    def test_demo_state_when_registry_missing(self) -> None:
        state = build_dashboard_state(registry_path="/nonexistent/registry.json")
        self.assertEqual(state["source"], "demo")
        self.assertEqual(state["active_version"], "v0.2.0")
        self.assertGreaterEqual(len(state["evaluations"]), 3)
        self.assertGreaterEqual(len(state["curation_runs"]), 3)
        self.assertGreaterEqual(len(state["latency_series"]), 3)
        self.assertTrue(any(ev["action"] == "rollback" for ev in state["history"]))

    def test_live_state_reads_registry_manifest_and_eval_report(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            reg_path = root / "registry.json"
            registry = ModelRegistry(reg_path)
            registry.register(
                ModelEntry(
                    version="v1",
                    base_model="Qwen/Qwen2.5-7B-Instruct",
                    backend="mock",
                    dataset_sha256="abc123",
                    adapter_path=str(root / "adapter"),
                )
            )
            registry.promote("v1")

            data_dir = root / "run-v1" / "data"
            data_dir.mkdir(parents=True)
            (data_dir / "manifest.json").write_text(
                json.dumps(
                    {
                        "total_raw_records": 10,
                        "invalid_records": 1,
                        "duplicate_records": 2,
                        "pii_redactions": 4,
                        "train_count": 5,
                        "eval_count": 2,
                        "seed": 42,
                        "dataset_sha256": "deadbeef12345678",
                    }
                ),
                encoding="utf-8",
            )
            (root / "run-v1" / "eval_report.json").write_text(
                json.dumps(
                    {
                        "candidate": {
                            "exact_match_rate": 0.95,
                            "schema_adherence_rate": 1.0,
                            "avg_latency_ms": 150.0,
                            "safety_violations": 0,
                        },
                        "baseline": {
                            "exact_match_rate": 0.80,
                            "schema_adherence_rate": 0.90,
                            "avg_latency_ms": 210.0,
                            "safety_violations": 0,
                        },
                        "score_delta": 0.15,
                        "passed": True,
                        "reasons": [],
                    }
                ),
                encoding="utf-8",
            )

            state = build_dashboard_state(registry_path=reg_path, workdir=root)
            self.assertEqual(state["source"], "live")
            self.assertEqual(state["active_version"], "v1")
            self.assertEqual(len(state["curation_runs"]), 1)
            self.assertEqual(state["curation_runs"][0]["pii_redactions"], 4)
            self.assertEqual(state["evaluations"][0]["version"], "run-v1")
            self.assertTrue(state["evaluations"][0]["passed"])
            self.assertEqual(len(state["latency_series"]), 2)

    def test_http_endpoints_serve_html_api_and_404(self) -> None:
        server = create_dashboard_server(host="127.0.0.1", port=0, demo=True)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with urlopen(f"http://127.0.0.1:{port}/", timeout=5) as resp:
                self.assertEqual(resp.status, 200)
                html = resp.read().decode("utf-8")
                self.assertIn("ai-model-retrain-pipeline", html)
                self.assertIn("Candidate vs. Baseline Evaluation Gates", html)

            with urlopen(f"http://127.0.0.1:{port}/api/health", timeout=5) as resp:
                self.assertEqual(resp.status, 200)
                health = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(health, {"status": "ok", "source": "demo"})

            with urlopen(f"http://127.0.0.1:{port}/api/state", timeout=5) as resp:
                self.assertEqual(resp.status, 200)
                payload = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(payload["source"], "demo")
                self.assertEqual(payload["active_version"], "v0.2.0")

            with self.assertRaises(HTTPError) as ctx:
                urlopen(f"http://127.0.0.1:{port}/api/missing", timeout=5)
            self.assertEqual(ctx.exception.code, 404)
            ctx.exception.close()
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)


if __name__ == "__main__":
    unittest.main()
