"""Tests for the loopback registry API and promotion/rollback audit traces."""

from __future__ import annotations

import json
import tempfile
import threading
import unittest
from pathlib import Path
from typing import Any
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from retrain_pipeline.dashboard import create_dashboard_server
from retrain_pipeline.registry import ModelEntry, ModelRegistry, default_audit_path
from retrain_pipeline.traces import read_traces


def _entry(version: str) -> ModelEntry:
    return ModelEntry(
        version=version,
        base_model="Qwen/Qwen2.5-7B-Instruct",
        backend="mock",
        dataset_sha256=f"sha-{version}",
        adapter_path=f"/tmp/{version}",
    )


def _request(
    port: int, method: str, route: str, body: dict[str, Any] | None = None
) -> tuple[int, dict[str, Any]]:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    request = Request(
        f"http://127.0.0.1:{port}{route}",
        data=data,
        method=method,
        headers={"Content-Type": "application/json"},
    )
    try:
        with urlopen(request, timeout=5) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except HTTPError as exc:
        payload = json.loads(exc.read().decode("utf-8"))
        exc.close()
        return exc.code, payload


class _Server:
    """Context manager running a dashboard server on an ephemeral port."""

    def __init__(self, **kwargs: Any) -> None:
        self.server = create_dashboard_server(host="127.0.0.1", port=0, **kwargs)
        self.port = int(self.server.server_address[1])
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    def __enter__(self) -> _Server:
        self.thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)


class TestRegistryAuditLog(unittest.TestCase):
    def test_promote_and_rollback_append_govern_audit_traces(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            reg_path = Path(tmp) / "registry.json"
            registry = ModelRegistry(reg_path)
            registry.register(_entry("v1"))
            registry.register(_entry("v2"))
            registry.promote("v1")
            registry.promote("v2", reason="better_eval")
            registry.rollback(reason="latency_spike")

            audit_path = default_audit_path(reg_path)
            self.assertEqual(audit_path, Path(tmp) / "audit.jsonl")
            audit = read_traces(audit_path)
            self.assertEqual(
                [trace["event"] for trace in audit],
                ["model.promoted", "model.promoted", "model.rolled_back"],
            )
            for trace in audit:
                self.assertEqual(trace["repo"], "ai-model-retrain-pipeline")
                self.assertEqual(trace["pillar"], "govern")
                self.assertEqual(trace["severity"], "info")
            self.assertEqual(audit[1]["payload"]["from_version"], "v1")
            self.assertEqual(audit[1]["payload"]["to_version"], "v2")
            self.assertEqual(audit[1]["payload"]["reason"], "better_eval")
            self.assertEqual(audit[2]["payload"]["from_version"], "v2")
            self.assertEqual(audit[2]["payload"]["to_version"], "v1")
            active = registry.active_entry()
            assert active is not None
            self.assertEqual(active.version, "v1")

    def test_custom_audit_path_and_no_active_entry(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            registry = ModelRegistry(root / "registry.json", audit_path=root / "logs" / "a.jsonl")
            self.assertIsNone(registry.active_entry())
            registry.register(_entry("v1"))
            registry.promote("v1")
            self.assertTrue((root / "logs" / "a.jsonl").is_file())
            self.assertFalse((root / "audit.jsonl").exists())


class TestRegistryApi(unittest.TestCase):
    def test_http_round_trip_active_list_promote_rollback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            reg_path = Path(tmp) / "registry.json"
            registry = ModelRegistry(reg_path)
            registry.register(_entry("v1"))
            registry.register(_entry("v2"))

            with _Server(registry_path=reg_path, workdir=tmp) as server:
                # Nothing promoted yet: 404 empty state, empty-ish list.
                status, payload = _request(server.port, "GET", "/api/registry/active")
                self.assertEqual(status, 404)
                self.assertIsNone(payload["active_version"])
                self.assertIsNone(payload["model"])

                status, payload = _request(server.port, "GET", "/api/registry/models")
                self.assertEqual(status, 200)
                self.assertIsNone(payload["active_version"])
                self.assertEqual([m["version"] for m in payload["models"]], ["v1", "v2"])

                status, payload = _request(
                    server.port, "POST", "/api/registry/promote", {"version": "v1"}
                )
                self.assertEqual(status, 200)
                self.assertEqual(payload["version"], "v1")
                self.assertEqual(payload["status"], "active")

                status, payload = _request(server.port, "GET", "/api/registry/active")
                self.assertEqual(status, 200)
                self.assertEqual(payload["version"], "v1")
                self.assertEqual(payload["dataset_sha256"], "sha-v1")

                status, _ = _request(
                    server.port,
                    "POST",
                    "/api/registry/promote",
                    {"version": "v2", "reason": "better_eval"},
                )
                self.assertEqual(status, 200)
                status, payload = _request(server.port, "GET", "/api/registry/active")
                self.assertEqual(payload["version"], "v2")

                status, payload = _request(
                    server.port, "POST", "/api/registry/rollback", {"reason": "regression"}
                )
                self.assertEqual(status, 200)
                self.assertEqual(payload["version"], "v1")
                status, payload = _request(server.port, "GET", "/api/registry/active")
                self.assertEqual(payload["version"], "v1")

                # Error cases: unknown version, missing version, bad rollback target.
                status, _ = _request(
                    server.port, "POST", "/api/registry/promote", {"version": "nope"}
                )
                self.assertEqual(status, 404)
                status, _ = _request(server.port, "POST", "/api/registry/promote", {})
                self.assertEqual(status, 400)
                status, _ = _request(
                    server.port, "POST", "/api/registry/rollback", {"to_version": "v1"}
                )
                self.assertEqual(status, 409)

            # API-driven promote/rollback are audited like CLI ones.
            audit = read_traces(default_audit_path(reg_path))
            self.assertEqual(
                [trace["event"] for trace in audit],
                ["model.promoted", "model.promoted", "model.rolled_back"],
            )
            self.assertTrue(all(trace["pillar"] == "govern" for trace in audit))
            self.assertEqual(audit[-1]["payload"]["reason"], "regression")

    def test_active_is_404_in_demo_mode_and_without_registry(self) -> None:
        with _Server(demo=True) as server:
            status, payload = _request(server.port, "GET", "/api/registry/active")
            self.assertEqual(status, 404)
            self.assertIsNone(payload["model"])
            status, payload = _request(server.port, "GET", "/api/registry/models")
            self.assertEqual(status, 200)
            self.assertEqual(payload["models"], [])
            status, _ = _request(server.port, "POST", "/api/registry/promote", {"version": "v1"})
            self.assertEqual(status, 404)

        with tempfile.TemporaryDirectory() as tmp:
            missing = Path(tmp) / "registry.json"
            with _Server(registry_path=missing) as server:
                status, _ = _request(server.port, "GET", "/api/registry/active")
                self.assertEqual(status, 404)


if __name__ == "__main__":
    unittest.main()
