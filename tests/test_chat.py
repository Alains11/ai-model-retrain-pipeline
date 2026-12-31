"""Tests for the owner-only in-board chat snapshot, answers, and endpoint."""

from __future__ import annotations

import json
import threading
import unittest
from typing import Any
from urllib.request import Request, urlopen

from retrain_pipeline.chat import answer_question, build_snapshot, is_loopback_address
from retrain_pipeline.dashboard import build_dashboard_state, create_dashboard_server


def _state() -> dict[str, Any]:
    state = build_dashboard_state(demo=True)
    # Secret-looking / local-only fields must never reach the snapshot.
    state["models"][0]["adapter_path"] = "/home/owner/secret-adapter"
    state["models"][0]["hyperparameters"] = {"api_key": "sk-not-a-real-key"}
    state["api_token"] = "not-a-real-token"
    return state


class TestChatSnapshot(unittest.TestCase):
    def test_snapshot_summarizes_models_runs_and_metrics(self) -> None:
        snapshot = build_snapshot(_state())
        self.assertEqual(snapshot["source"], "demo")
        self.assertEqual(snapshot["active_version"], "v0.2.0")
        self.assertEqual(snapshot["counts"]["models"], 3)
        self.assertEqual(snapshot["counts"]["runs"], 3)
        self.assertEqual(snapshot["counts"]["evaluations"], 3)
        self.assertEqual(snapshot["counts"]["passed_evaluations"], 2)
        self.assertEqual(snapshot["counts"]["failed_evaluations"], 1)
        self.assertEqual(snapshot["metrics"]["total_pii_redactions"], 27 + 43 + 31)
        self.assertEqual(snapshot["best_model"]["version"], "v0.2.0")
        self.assertEqual(snapshot["latest_model"]["version"], "v0.2.1")
        self.assertEqual(len(snapshot["failures"]), 1)
        self.assertEqual(snapshot["failures"][0]["version"], "v0.2.1")

    def test_snapshot_excludes_secrets_and_local_paths(self) -> None:
        rendered = json.dumps(build_snapshot(_state()))
        self.assertNotIn("secret-adapter", rendered)
        self.assertNotIn("sk-not-a-real-key", rendered)
        self.assertNotIn("not-a-real-token", rendered)
        self.assertNotIn("adapter_path", rendered)
        self.assertNotIn("hyperparameters", rendered)
        self.assertNotIn("dataset_sha256", rendered)

    def test_snapshot_handles_empty_state(self) -> None:
        snapshot = build_snapshot({})
        self.assertEqual(snapshot["counts"]["models"], 0)
        self.assertIsNone(snapshot["best_model"])
        self.assertIsNone(snapshot["latest_model"])
        self.assertEqual(snapshot["failures"], [])


class TestChatAnswers(unittest.TestCase):
    def setUp(self) -> None:
        self.snapshot = build_snapshot(_state())

    def test_counts_answer(self) -> None:
        self.assertIn("3 registered models", answer_question("How many models?", self.snapshot))
        self.assertIn("3 curation runs", answer_question("How many runs?", self.snapshot))
        answer = answer_question("How many evaluations passed?", self.snapshot)
        self.assertIn("2 passed", answer)
        self.assertIn("1 failed", answer)

    def test_best_latest_and_active_answers(self) -> None:
        best = answer_question("Which model is best?", self.snapshot)
        self.assertIn("v0.2.0", best)
        self.assertIn("90.0%", best)
        latest = answer_question("What is the latest model?", self.snapshot)
        self.assertIn("v0.2.1", latest)
        self.assertIn("failed", latest)
        active = answer_question("Which model is active?", self.snapshot)
        self.assertIn("v0.2.0", active)

    def test_failures_answer_lists_reasons_and_rollbacks(self) -> None:
        answer = answer_question("Any failures or rollbacks?", self.snapshot)
        self.assertIn("1 failed evaluation", answer)
        self.assertIn("v0.2.1", answer)
        self.assertIn("safety_violations", answer)
        self.assertIn("1 rollback", answer)

    def test_metrics_answer(self) -> None:
        answer = answer_question("How many PII redactions and duplicates?", self.snapshot)
        self.assertIn("101 PII redactions", answer)
        self.assertIn("133 duplicates removed", answer)

    def test_help_fallback_lists_topics(self) -> None:
        for question in ("help", "", "tell me a joke"):
            answer = answer_question(question, self.snapshot)
            self.assertIn("best model", answer)
            self.assertIn("failures", answer)
            self.assertIn("metrics", answer)


class TestLoopbackAndEndpoint(unittest.TestCase):
    def test_loopback_check_allows_only_loopback(self) -> None:
        self.assertTrue(is_loopback_address("127.0.0.1"))
        self.assertTrue(is_loopback_address("::1"))
        for address in ("192.168.1.10", "10.0.0.5", "8.8.8.8", "localhost", "", None):
            self.assertFalse(is_loopback_address(address))

    def test_chat_endpoint_and_panel_over_loopback(self) -> None:
        server = create_dashboard_server(host="127.0.0.1", port=0, demo=True)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with urlopen(f"http://127.0.0.1:{port}/", timeout=5) as resp:
                html = resp.read().decode("utf-8")
                self.assertIn("chat-panel", html)
                self.assertIn("/api/chat", html)
                self.assertIn("Candidate vs. Baseline Evaluation Gates", html)

            request = Request(
                f"http://127.0.0.1:{port}/api/chat",
                data=json.dumps({"question": "Which model is best?"}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urlopen(request, timeout=5) as resp:
                self.assertEqual(resp.status, 200)
                payload = json.loads(resp.read().decode("utf-8"))
                self.assertIn("v0.2.0", payload["answer"])
                self.assertEqual(payload["snapshot"]["counts"]["models"], 3)
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)


if __name__ == "__main__":
    unittest.main()
