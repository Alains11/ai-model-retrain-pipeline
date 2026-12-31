# ai-model-retrain-pipeline

The **central model lifecycle & governance engine** of a local-first, guardrailed AI operations suite structured around three pillars: **Operate**, **Verify**, and **Improve & Govern**. This repository owns the **Improve & Govern** layer—turning anonymized feedback and trace logs from sibling agents into curated datasets, fine-tuned open-source LLMs, gated promotions, and auditable rollbacks.

Core ingestion, evaluation, registry, CLI, web dashboard, and offline tests run on the Python 3.11 standard library with zero mandatory GPU or cloud dependencies.

## Scope & Sibling Integration

**What this repo owns (exclusively):**
- PII-scrubbed JSONL curation (emails, phone numbers, SSNs, API keys/tokens), schema validation, and deduplication
- Versioned, deterministic `train.jsonl` / `eval.jsonl` datasets with SHA-256 manifests
- Config-driven LoRA/QLoRA fine-tuning wrappers (Hugging Face TRL/PEFT & Unsloth) plus deterministic `MockTrainer`
- Ollama GGUF export scripts and `Modelfile` generation
- Golden-set evaluation with schema, latency, safety, and zero-regression promotion gates
- Local JSON versioned model registry with one-command rollback
- Zero-dependency local web dashboard on `:8080`

**What stays out of this repo:**
- Web crawling and browser automation
- Mobile device drivers and UI automation
- Email ingestion, scraping, or external API polling logic

**Sibling repositories feeding anonymized JSONL traces in:**
- [`ai-qa-website-tester`](https://github.com/Alains11/ai-qa-website-tester) *(Verify)* — failed assertions and web QA trace logs
- [`ai-qa-app-tester`](https://github.com/Alains11/ai-qa-app-tester) *(Verify)* — mobile/app test traces and extraction fixes
- [`ai-email-admin-agent`](https://github.com/Alains11/ai-email-admin-agent) *(Operate)* — human-edited email drafts and triage corrections
- [`ai-stock-earnings-agent`](https://github.com/Alains11/ai-stock-earnings-agent) *(Operate)* — structured earnings extraction feedback
- [`ai-travel-card-agent`](https://github.com/Alains11/ai-travel-card-agent) *(Operate)* — recommendation and policy-compliance traces

## Architecture

1. **Data ingestion & PII-scrubbing curation (`retrain_pipeline/data.py`)**: Validates `{prompt, completion}` / `edited_output` JSONL logs, redacts PII/secrets, deduplicates, and writes deterministic splits plus `manifest.json`.
2. **Training config & runner abstraction (`retrain_pipeline/trainer.py`)**: Dataclass-backed LoRA/QLoRA config supporting `mock`, `trl_peft`, and `unsloth` backends; stages `train_spec.json`, `run_train.py`, `Modelfile`, and `ollama_export.sh`.
3. **Evaluation & regression gate (`retrain_pipeline/evaluator.py`)**: Compares candidate vs. baseline predictions on a golden eval set across exact match, JSON schema adherence, latency budget, safety rules, and regression deltas.
4. **Model registry & rollback ledger (`retrain_pipeline/registry.py`)**: Tracks versions, dataset SHA-256 hashes, hyperparameters, metrics, active status, and promotion/rollback history in a local JSON ledger.
5. **Local web dashboard (`retrain_pipeline/dashboard.py`)**: `http.server` UI and JSON API (`/api/state`, `/api/health`) on `:8080` with automatic seeded demo mode when no registry exists yet.
6. **CLI entry point (`retrain_pipeline/cli.py`)**: Unified `retrain` interface for every stage.
7. **Trace contract & audit log (`retrain_pipeline/traces.py`)**: Suite-wide JSONL trace events (exactly `trace_id`, `repo`, `pillar`, `event`, `severity`, `payload`, `timestamp`); this repo emits govern-pillar audit traces.
8. **Trace ingestion (`retrain_pipeline/trace_ingestion.py`)**: Validates sibling-repo traces (e.g. Verify findings), PII-scrubs payloads before storing them, and emits curation-ready `{prompt, completion}` records.

## Quickstart (Offline / No GPU)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

# End-to-end smoke test using bundled sample data and MockTrainer
retrain run \
  --raw examples/raw_feedback.jsonl \
  --eval-set examples/golden_eval.jsonl \
  --config examples/train_config.json \
  --workdir ./runs/demo \
  --registry ./runs/demo/registry.json \
  --backend mock \
  --auto-promote

# Launch the local governance dashboard on :8080
retrain dashboard --port 8080 --registry ./runs/demo/registry.json --workdir ./runs/demo
```

## CLI Commands

| Command | Purpose |
| --- | --- |
| `retrain curate` | Scrub PII, deduplicate, and split raw JSONL logs (`--raw`, `--out-dir`, `--eval-ratio`, `--seed`) |
| `retrain train` | Run `MockTrainer` or stage a `trl_peft` / `unsloth` LoRA job (`--train-file`, `--out-dir`, `--config`, `--dry-run`) |
| `retrain eval` | Evaluate candidate vs. baseline predictions against a golden eval set (`--eval-set`, `--candidate-predictions`) |
| `retrain promote` | Promote a registered model version to active after passing eval gates (`--registry`, `--version`, `--eval-report`) |
| `retrain rollback` | Roll back the active model to the previous promoted or named version (`--registry`, `--to-version`) |
| `retrain status` | Inspect active version, registered models, and history count (`--registry`) |
| `retrain run` | Execute the full `curate -> train -> eval -> register` pipeline (`--auto-promote` optional) |
| `retrain dashboard --port 8080` | Serve the local web dashboard (`--registry`, `--workdir`, `--demo` optional) |
| `retrain ingest-traces` | Ingest sibling JSONL traces, scrub payload PII, write curation records (`--traces`, `--out-dir`, `--curate`, `--audit-log`) |

Example stage-by-stage invocation:

```bash
retrain curate --raw examples/raw_feedback.jsonl --out-dir ./runs/manual/data
retrain train --config examples/train_config.json --train-file ./runs/manual/data/train.jsonl --out-dir ./runs/manual/model --backend mock
retrain eval --eval-set examples/golden_eval.jsonl --candidate-predictions ./runs/manual/model/predictions.jsonl
retrain promote --registry ./runs/manual/registry.json --version v0.1.0 --eval-report ./runs/manual/eval.json
retrain rollback --registry ./runs/manual/registry.json
```

## Local Web Dashboard

Launch with seeded demo data immediately (no registry required):

```bash
retrain dashboard --port 8080
```

Endpoints:
- `GET /` — Static HTML/CSS/JS dashboard (zero external CDN requests)
- `GET /api/state` — JSON state covering models, history, curation manifests, evaluation reports, and latency series
- `GET /api/health` — Liveness probe returning `{"status": "ok", "source": "demo" | "live"}`
- `GET /api/registry/active` — Loopback-only; active model JSON, or `404` with an empty state when no model is promoted (demo data is never reported as active)
- `GET /api/registry/models` — Loopback-only; `{"active_version", "models"}` list
- `POST /api/registry/promote` — Loopback-only; body `{"version", "reason"?}` promotes a registered version
- `POST /api/registry/rollback` — Loopback-only; optional body `{"to_version"?, "reason"?}` rolls back the active model

Pass `--demo` to force seeded preview data even when a local registry exists. To add auth or OpenAPI docs later, wrap `build_dashboard_state()` in an optional FastAPI app.

## Trace Contract, Ingestion & Audit Log

All six suite repos exchange JSONL traces with exactly these fields:
`trace_id` (uuid4 hex), `repo`, `pillar` (`operate` | `verify` | `govern`),
`event` (dotted, e.g. `model.promoted`), `severity` (`debug` | `info` |
`warning` | `error` | `critical`), `payload` (dict), and `timestamp`
(ISO-8601 UTC, e.g. `2026-12-31T04:00:00Z`). Helpers live in
`retrain_pipeline/traces.py`: `make_trace`, `validate_trace`, `emit_trace`,
`read_traces`.

```bash
# Ingest Verify findings: payloads are PII-scrubbed before storage, traces
# land in <out-dir>/ingested_traces.jsonl, curation-ready records in
# <out-dir>/trace_feedback.jsonl (--curate also writes train/eval splits).
retrain ingest-traces --traces ./verify-traces.jsonl --out-dir ./runs/ingested --curate
```

Promotion, rollback, and trace ingestion append govern-pillar audit traces
(`model.promoted`, `model.rolled_back`, `traces.ingested`) to an audit JSONL
— by default `audit.jsonl` beside the registry file (or in the ingestion
output directory); override with `--audit-log`.

## Optional GPU Training & Ollama GGUF Export

Install training extras on a GPU host:

```bash
pip install -e ".[train]"      # Hugging Face TRL / PEFT / bitsandbytes
# or
pip install -e ".[unsloth]"    # Unsloth acceleration
```

Stage a training spec and runner script without local GPU execution:

```bash
retrain train \
  --config examples/train_config.json \
  --train-file ./runs/demo/data/train.jsonl \
  --out-dir ./runs/gpu-job \
  --backend trl_peft \
  --dry-run
```

For cloud GPU runs (RunPod, Modal, Lambda, AWS EC2), upload `train.jsonl` with the generated `train_spec.json` and `run_train.py`, run training, and bring back the adapter or merged model for local gating and promotion.

To export a merged model to GGUF for Ollama (also scripted in `ollama_export.sh`):

```bash
python3 /path/to/llama.cpp/convert_hf_to_gguf.py ./runs/gpu-job/merged_model \
  --outfile ./runs/gpu-job/model-f16.gguf \
  --outtype f16

/path/to/llama.cpp/llama-quantize ./runs/gpu-job/model-f16.gguf \
  ./runs/gpu-job/model-q4_k_m.gguf Q4_K_M

ollama create retrain-model:v1 -f ./runs/gpu-job/Modelfile
```

## CI & Quality Checks

GitHub Actions (`.github/workflows/ci.yml`) runs these checks on every push and pull request:

```bash
ruff check retrain_pipeline tests
ruff format --check retrain_pipeline tests
mypy retrain_pipeline tests
pytest
# Or stdlib-only:
python3 -m unittest discover -s tests -v
```

## License

MIT — see [LICENSE](LICENSE).
