"""Local JSON versioned model registry with promotion and rollback ledger.

Promotion and rollback also append govern-pillar audit traces
(``model.promoted`` / ``model.rolled_back``) to the audit JSONL beside the
registry file (override with ``audit_path``).
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from retrain_pipeline.traces import emit_audit_event

DEFAULT_AUDIT_FILENAME = "audit.jsonl"


def default_audit_path(registry_path: str | Path) -> Path:
    """Return the default audit JSONL path beside a registry file."""
    return Path(registry_path).parent / DEFAULT_AUDIT_FILENAME


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


@dataclass
class ModelEntry:
    """Registered model version record."""

    version: str
    base_model: str
    backend: str
    dataset_sha256: str
    adapter_path: str
    hyperparameters: dict[str, Any] = field(default_factory=dict)
    eval_metrics: dict[str, Any] = field(default_factory=dict)
    status: str = "candidate"
    created_at: str = field(default_factory=_utc_now_iso)

    def to_dict(self) -> dict[str, Any]:
        """Serialize model entry to a JSON-compatible dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ModelEntry:
        """Deserialize a model entry from a dictionary."""
        return cls(**data)


class ModelRegistry:
    """File-backed JSON ledger tracking model versions and active promotions."""

    def __init__(self, path: str | Path, audit_path: str | Path | None = None) -> None:
        self.path = Path(path)
        self.audit_path = Path(audit_path) if audit_path is not None else default_audit_path(path)
        self._active_version: str | None = None
        self._models: dict[str, ModelEntry] = {}
        self._history: list[dict[str, Any]] = []
        if self.path.is_file():
            self._load()

    def _load(self) -> None:
        raw = json.loads(self.path.read_text(encoding="utf-8"))
        self._active_version = raw.get("active_version")
        self._models = {
            version: ModelEntry.from_dict(entry) for version, entry in raw.get("models", {}).items()
        }
        self._history = list(raw.get("history", []))

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "active_version": self._active_version,
            "models": {v: entry.to_dict() for v, entry in self._models.items()},
            "history": self._history,
        }
        self.path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    @property
    def active_version(self) -> str | None:
        """Return the currently promoted model version, if any."""
        return self._active_version

    def active_entry(self) -> ModelEntry | None:
        """Return the active model entry, or ``None`` if none is promoted."""
        if self._active_version is None:
            return None
        return self._models.get(self._active_version)

    @property
    def history(self) -> list[dict[str, Any]]:
        """Return immutable copy of promotion/rollback events."""
        return list(self._history)

    def get(self, version: str) -> ModelEntry:
        """Return a registered model entry by version."""
        if version not in self._models:
            raise KeyError(f"Model version not found in registry: {version}")
        return self._models[version]

    def list_models(self) -> list[ModelEntry]:
        """List all registered models ordered by version name."""
        return [self._models[v] for v in sorted(self._models)]

    def register(self, entry: ModelEntry) -> ModelEntry:
        """Register a new candidate model version."""
        if entry.version in self._models:
            raise ValueError(f"Model version already exists: {entry.version}")
        self._models[entry.version] = entry
        self._history.append(
            {
                "action": "register",
                "version": entry.version,
                "timestamp": _utc_now_iso(),
            }
        )
        self._save()
        return entry

    def promote(
        self,
        version: str,
        *,
        eval_metrics: dict[str, Any] | None = None,
        reason: str = "passed_eval_gate",
    ) -> ModelEntry:
        """Promote a registered version to active status."""
        entry = self.get(version)
        previous = self._active_version
        if previous is not None and previous != version and previous in self._models:
            self._models[previous].status = "archived"

        if eval_metrics is not None:
            entry.eval_metrics = dict(eval_metrics)
        entry.status = "active"
        self._active_version = version
        self._history.append(
            {
                "action": "promote",
                "from_version": previous,
                "to_version": version,
                "reason": reason,
                "timestamp": _utc_now_iso(),
            }
        )
        self._save()
        emit_audit_event(
            self.audit_path,
            "model.promoted",
            {
                "from_version": previous,
                "to_version": version,
                "version": version,
                "reason": reason,
            },
        )
        return entry

    def rollback(
        self,
        target_version: str | None = None,
        *,
        reason: str = "manual_rollback",
    ) -> ModelEntry:
        """Roll back the active model to the previous promoted or target version."""
        current = self._active_version
        if current is None:
            raise ValueError("No active model to roll back from.")

        if target_version is None:
            for event in reversed(self._history):
                if (
                    event.get("action") in ("promote", "rollback")
                    and event.get("to_version") == current
                    and event.get("from_version") is not None
                ):
                    target_version = str(event["from_version"])
                    break
        if target_version is None:
            raise ValueError("No previous promoted version found to roll back to.")
        if target_version == current:
            raise ValueError(f"Target version {target_version} is already active.")

        target_entry = self.get(target_version)
        self._models[current].status = "rolled_back"
        target_entry.status = "active"
        self._active_version = target_version
        self._history.append(
            {
                "action": "rollback",
                "from_version": current,
                "to_version": target_version,
                "reason": reason,
                "timestamp": _utc_now_iso(),
            }
        )
        self._save()
        emit_audit_event(
            self.audit_path,
            "model.rolled_back",
            {
                "from_version": current,
                "to_version": target_version,
                "version": target_version,
                "reason": reason,
            },
        )
        return target_entry
