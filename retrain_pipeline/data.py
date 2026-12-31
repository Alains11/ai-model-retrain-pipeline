"""Data ingestion, PII scrubbing, deduplication, and deterministic splitting."""

from __future__ import annotations

import hashlib
import json
import random
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
PHONE_RE = re.compile(
    r"(?<!\w)(?:\+?1[-.\s]?)?(?:\(\d{3}\)|\d{3})[-.\s]?\d{3}[-.\s]?\d{4}(?!\w)"
)
SSN_RE = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
API_KEY_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(?:sk|pk|rk)-[A-Za-z0-9_-]{16,}\b"),
    re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"\bAIza[0-9A-Za-z_-]{20,}\b"),
    re.compile(r"(?i)\b(?:api[_-]?key|secret|token)\s*[:=]\s*['\"]?[A-Za-z0-9_-]{16,}['\"]?"),
)

REQUIRED_FIELDS = ("prompt", "completion")


@dataclass(frozen=True)
class CurationManifest:
    """Summary metadata produced by dataset curation."""

    input_path: str
    train_path: str
    eval_path: str
    total_raw_records: int
    invalid_records: int
    duplicate_records: int
    pii_redactions: int
    train_count: int
    eval_count: int
    eval_ratio: float
    seed: int
    train_sha256: str
    eval_sha256: str
    dataset_sha256: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize manifest to a JSON-compatible dictionary."""
        return asdict(self)


def scrub_pii(text: str) -> tuple[str, int]:
    """Redact common PII and secret patterns from text.

    Returns a tuple of ``(scrubbed_text, redaction_count)``.
    """
    redactions = 0

    def _replace(pattern: re.Pattern[str], replacement: str, value: str) -> str:
        nonlocal redactions
        updated, count = pattern.subn(replacement, value)
        redactions += count
        return updated

    cleaned = _replace(EMAIL_RE, "[REDACTED_EMAIL]", text)
    cleaned = _replace(SSN_RE, "[REDACTED_SSN]", cleaned)
    cleaned = _replace(PHONE_RE, "[REDACTED_PHONE]", cleaned)
    for key_pattern in API_KEY_PATTERNS:
        cleaned = _replace(key_pattern, "[REDACTED_API_KEY]", cleaned)

    return cleaned, redactions


def _normalize_for_dedup(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def _extract_record(raw: dict[str, Any]) -> dict[str, Any] | None:
    """Validate and normalize a raw feedback/trace record.

    Supports both ``{prompt, completion}`` and trace logs that include
    ``edited_output`` as a human-corrected completion.
    """
    prompt = raw.get("prompt")
    completion = raw.get("completion")
    if completion is None and "edited_output" in raw:
        completion = raw.get("edited_output")

    if not isinstance(prompt, str) or not prompt.strip():
        return None
    if not isinstance(completion, str) or not completion.strip():
        return None

    record: dict[str, Any] = {
        "id": str(raw["id"]) if raw.get("id") is not None else "",
        "prompt": prompt.strip(),
        "completion": completion.strip(),
        "source": str(raw.get("source", "feedback_log")),
    }
    metadata = raw.get("metadata")
    if isinstance(metadata, dict):
        record["metadata"] = metadata
    return record


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8192), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")


def _scrub_record(record: dict[str, Any]) -> tuple[dict[str, Any], int]:
    prompt_clean, p_count = scrub_pii(record["prompt"])
    completion_clean, c_count = scrub_pii(record["completion"])
    scrubbed = dict(record)
    scrubbed["prompt"] = prompt_clean
    scrubbed["completion"] = completion_clean
    if not scrubbed.get("id"):
        key = f"{prompt_clean}\n---\n{completion_clean}".encode()
        scrubbed["id"] = hashlib.sha256(key).hexdigest()[:12]
    return scrubbed, p_count + c_count


def curate_dataset(
    raw_path: str | Path,
    out_dir: str | Path,
    *,
    eval_ratio: float = 0.2,
    seed: int = 42,
    scrub: bool = True,
) -> CurationManifest:
    """Ingest raw JSONL feedback logs, scrub PII, deduplicate, and split.

    Writes ``train.jsonl``, ``eval.jsonl``, and ``manifest.json`` into ``out_dir``.
    """
    if not 0.0 < eval_ratio < 1.0:
        raise ValueError("eval_ratio must be strictly between 0 and 1.")

    input_file = Path(raw_path)
    output_dir = Path(out_dir)
    if not input_file.is_file():
        raise FileNotFoundError(f"Raw dataset file not found: {input_file}")

    total_raw = 0
    invalid = 0
    duplicates = 0
    total_redactions = 0
    seen_hashes: set[str] = set()
    curated: list[dict[str, Any]] = []

    with input_file.open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped:
                continue
            total_raw += 1
            try:
                parsed = json.loads(stripped)
            except json.JSONDecodeError:
                invalid += 1
                continue
            if not isinstance(parsed, dict):
                invalid += 1
                continue
            record = _extract_record(parsed)
            if record is None:
                invalid += 1
                continue

            if scrub:
                record, count = _scrub_record(record)
                total_redactions += count
            elif not record.get("id"):
                key = f"{record['prompt']}\n---\n{record['completion']}".encode()
                record["id"] = hashlib.sha256(key).hexdigest()[:12]

            dedup_payload = (
                f"{_normalize_for_dedup(record['prompt'])}"
                f"\n---\n"
                f"{_normalize_for_dedup(record['completion'])}"
            )
            dedup_hash = hashlib.sha256(dedup_payload.encode("utf-8")).hexdigest()
            if dedup_hash in seen_hashes:
                duplicates += 1
                continue
            seen_hashes.add(dedup_hash)
            curated.append(record)

    if not curated:
        raise ValueError("No valid records remained after schema validation.")

    # Deterministic shuffle before splitting.
    ordered = sorted(curated, key=lambda item: (item["id"], item["prompt"]))
    rng = random.Random(seed)
    rng.shuffle(ordered)

    if len(ordered) == 1:
        train_records = ordered
        eval_records: list[dict[str, Any]] = []
    else:
        eval_count = max(1, round(len(ordered) * eval_ratio))
        if eval_count >= len(ordered):
            eval_count = len(ordered) - 1
        eval_records = ordered[:eval_count]
        train_records = ordered[eval_count:]

    train_path = output_dir / "train.jsonl"
    eval_path = output_dir / "eval.jsonl"
    _write_jsonl(train_path, train_records)
    _write_jsonl(eval_path, eval_records)

    train_sha = _sha256_file(train_path)
    eval_sha = _sha256_file(eval_path)
    dataset_sha = hashlib.sha256(f"{train_sha}:{eval_sha}".encode()).hexdigest()

    manifest = CurationManifest(
        input_path=str(input_file),
        train_path=str(train_path),
        eval_path=str(eval_path),
        total_raw_records=total_raw,
        invalid_records=invalid,
        duplicate_records=duplicates,
        pii_redactions=total_redactions,
        train_count=len(train_records),
        eval_count=len(eval_records),
        eval_ratio=eval_ratio,
        seed=seed,
        train_sha256=train_sha,
        eval_sha256=eval_sha,
        dataset_sha256=dataset_sha,
    )
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest.to_dict(), indent=2) + "\n", encoding="utf-8")
    return manifest
