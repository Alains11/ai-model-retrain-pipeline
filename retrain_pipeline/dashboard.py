"""Lightweight local web dashboard using only the Python standard library."""

from __future__ import annotations

import json
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from retrain_pipeline.chat import answer_question, build_snapshot, is_loopback_address
from retrain_pipeline.registry import ModelRegistry

# Owner-only chat panel, injected into the existing page before </body>.
# The /api/chat endpoint itself enforces the loopback-only check.
CHAT_PANEL_HTML = """
  <style>
    #chat-panel {
      position: fixed; right: 16px; bottom: 16px; width: min(340px, calc(100vw - 32px));
      background: var(--panel); border: 1px solid var(--border); border-radius: 10px;
      padding: 12px; z-index: 50; box-shadow: 0 8px 24px rgba(0, 0, 0, 0.35);
    }
    #chat-panel h2 { margin: 0 0 8px; font-size: 0.9rem; }
    #chat-messages {
      display: grid; gap: 6px; max-height: 220px; overflow-y: auto;
      font-size: 0.82rem; margin-bottom: 8px; white-space: pre-wrap;
    }
    #chat-messages .chat-user { color: var(--accent); }
    #chat-form { display: flex; gap: 6px; }
    #chat-input {
      flex: 1; min-width: 0; background: var(--panel-alt); color: var(--text);
      border: 1px solid var(--border); border-radius: 6px; padding: 6px 8px;
    }
  </style>
  <section id="chat-panel" aria-label="Ask this board">
    <h2>Ask this board</h2>
    <div id="chat-messages"></div>
    <form id="chat-form">
      <input id="chat-input" type="text" placeholder="e.g. Which model is best?"
             aria-label="Question" autocomplete="off" />
      <button type="submit">Ask</button>
    </form>
  </section>
  <script>
    const chatMessages = document.getElementById("chat-messages");
    function addChatLine(text, cls) {
      const line = document.createElement("div");
      if (cls) line.className = cls;
      line.textContent = text;
      chatMessages.appendChild(line);
      chatMessages.scrollTop = chatMessages.scrollHeight;
    }
    document.getElementById("chat-form").addEventListener("submit", async (event) => {
      event.preventDefault();
      const input = document.getElementById("chat-input");
      const question = input.value.trim();
      if (!question) return;
      input.value = "";
      addChatLine("You: " + question, "chat-user");
      try {
        const resp = await fetch("/api/chat", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ question }),
        });
        const data = await resp.json();
        addChatLine(resp.ok ? data.answer : ("Error: " + (data.error || resp.status)));
      } catch (err) {
        addChatLine("Error: could not reach /api/chat");
      }
    });
  </script>
"""

DASHBOARD_HTML = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>ai-model-retrain-pipeline Dashboard</title>
  <style>
    :root {
      --bg: #0f172a;
      --panel: #1e293b;
      --panel-alt: #0b1220;
      --border: #334155;
      --text: #e2e8f0;
      --muted: #94a3b8;
      --accent: #38bdf8;
      --pass: #22c55e;
      --pass-bg: rgba(34, 197, 94, 0.14);
      --fail: #ef4444;
      --fail-bg: rgba(239, 68, 68, 0.14);
      --warn: #f59e0b;
      --warn-bg: rgba(245, 158, 11, 0.14);
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.45;
    }
    header {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      padding: 18px 24px;
      border-bottom: 1px solid var(--border);
      background: var(--panel-alt);
    }
    .title-group h1 {
      margin: 0;
      font-size: 1.25rem;
      letter-spacing: -0.01em;
    }
    .subtitle {
      margin: 2px 0 0;
      color: var(--muted);
      font-size: 0.85rem;
    }
    .controls {
      display: flex;
      align-items: center;
      gap: 10px;
    }
    button {
      background: var(--panel);
      color: var(--text);
      border: 1px solid var(--border);
      border-radius: 6px;
      padding: 6px 12px;
      font-size: 0.82rem;
      cursor: pointer;
    }
    button:hover { border-color: var(--accent); }
    .badge {
      display: inline-block;
      padding: 2px 8px;
      border-radius: 999px;
      font-size: 0.72rem;
      font-weight: 600;
      text-transform: uppercase;
      letter-spacing: 0.04em;
    }
    .badge-pass { color: var(--pass); background: var(--pass-bg); }
    .badge-fail { color: var(--fail); background: var(--fail-bg); }
    .badge-warn { color: var(--warn); background: var(--warn-bg); }
    .badge-info { color: var(--accent); background: rgba(56, 189, 248, 0.14); }
    main {
      max-width: 1180px;
      margin: 0 auto;
      padding: 22px 24px 40px;
      display: grid;
      gap: 18px;
    }
    .kpi-grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(190px, 1fr));
      gap: 14px;
    }
    .card {
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 16px 18px;
    }
    .card h2 {
      margin: 0 0 12px;
      font-size: 0.98rem;
      font-weight: 600;
    }
    .kpi-label { color: var(--muted); font-size: 0.76rem; text-transform: uppercase; }
    .kpi-value { font-size: 1.4rem; font-weight: 700; margin-top: 4px; }
    .kpi-note { color: var(--muted); font-size: 0.78rem; margin-top: 2px; }
    .two-col {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(360px, 1fr));
      gap: 18px;
    }
    table {
      width: 100%;
      border-collapse: collapse;
      font-size: 0.84rem;
    }
    th, td {
      text-align: left;
      padding: 8px 10px;
      border-bottom: 1px solid var(--border);
      vertical-align: top;
    }
    th {
      color: var(--muted);
      font-weight: 600;
      font-size: 0.74rem;
      text-transform: uppercase;
      letter-spacing: 0.03em;
    }
    tr:last-child td { border-bottom: none; }
    code {
      font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
      font-size: 0.78rem;
      background: var(--panel-alt);
      padding: 2px 5px;
      border-radius: 4px;
    }
    .bar-list { display: grid; gap: 10px; }
    .bar-row {
      display: grid;
      grid-template-columns: 92px 1fr 70px;
      gap: 10px;
      align-items: center;
    }
    .bar-track {
      height: 14px;
      background: var(--panel-alt);
      border-radius: 999px;
      overflow: hidden;
      border: 1px solid var(--border);
    }
    .bar-fill {
      height: 100%;
      background: linear-gradient(90deg, #0ea5e9, #38bdf8);
      border-radius: 999px;
    }
    .bar-fill.baseline { background: linear-gradient(90deg, #64748b, #94a3b8); }
    .bar-val { text-align: right; font-size: 0.82rem; color: var(--muted); }
    .muted { color: var(--muted); font-size: 0.82rem; }
  </style>
</head>
<body>
  <header>
    <div class="title-group">
      <h1>ai-model-retrain-pipeline</h1>
      <p class="subtitle">Local evaluation, PII curation, dataset lineage, and rollback ledger</p>
    </div>
    <div class="controls">
      <span id="source-badge" class="badge badge-info">loading</span>
      <button id="refresh-btn" type="button">Refresh</button>
    </div>
  </header>
  <main>
    <section class="kpi-grid" id="kpis"></section>

    <section class="card">
      <h2>Candidate vs. Baseline Evaluation Gates</h2>
      <div style="overflow-x:auto;">
        <table id="eval-table">
          <thead>
            <tr>
              <th>Version</th>
              <th>Candidate EM</th>
              <th>Baseline EM</th>
              <th>Delta</th>
              <th>Schema Adherence</th>
              <th>Safety Violations</th>
              <th>Gate</th>
            </tr>
          </thead>
          <tbody></tbody>
        </table>
      </div>
    </section>

    <section class="two-col">
      <div class="card">
        <h2>Latency Comparison Across Runs</h2>
        <div id="latency-bars" class="bar-list"></div>
      </div>
      <div class="card">
        <h2>PII Redactions &amp; Deduplication per Run</h2>
        <div style="overflow-x:auto;">
          <table id="pii-table">
            <thead>
              <tr>
                <th>Run</th>
                <th>Raw</th>
                <th>Invalid</th>
                <th>Duplicates</th>
                <th>PII Redacted</th>
              </tr>
            </thead>
            <tbody></tbody>
          </table>
        </div>
      </div>
    </section>

    <section class="two-col">
      <div class="card">
        <h2>Dataset Versions &amp; Train/Eval Splits</h2>
        <div style="overflow-x:auto;">
          <table id="dataset-table">
            <thead>
              <tr>
                <th>Run</th>
                <th>Dataset SHA-256</th>
                <th>Train</th>
                <th>Eval</th>
                <th>Seed</th>
              </tr>
            </thead>
            <tbody></tbody>
          </table>
        </div>
      </div>
      <div class="card">
        <h2>Model Promotion &amp; Rollback History</h2>
        <div style="overflow-x:auto;">
          <table id="history-table">
            <thead>
              <tr>
                <th>Action</th>
                <th>Transition</th>
                <th>Reason</th>
                <th>Timestamp</th>
              </tr>
            </thead>
            <tbody></tbody>
          </table>
        </div>
      </div>
    </section>
  </main>

  <script>
    const esc = (v) => String(v ?? "").replace(/[&<>"']/g, (c) => (
      {"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"}[c]
    ));
    const pct = (v) => (v === null || v === undefined) ? "-" : `${(Number(v) * 100).toFixed(1)}%`;
    const shortHash = (h) => h ? `${h.slice(0, 12)}...` : "-";

    function render(state) {
      const srcBadge = document.getElementById("source-badge");
      srcBadge.textContent = state.source === "demo" ? "Demo Seed Data" : "Live Local Registry";
      srcBadge.className = "badge " + (state.source === "demo" ? "badge-warn" : "badge-pass");

      const totalPii = state.curation_runs.reduce(
        (s, r) => s + Number(r.pii_redactions || 0), 0
      );
      const totalDup = state.curation_runs.reduce(
        (s, r) => s + Number(r.duplicate_records || 0), 0
      );
      const latestEval = state.evaluations[state.evaluations.length - 1] || null;
      const kpis = [
        ["Active Model", state.active_version || "none", `${state.models.length} registered`],
        [
          "Latest Gate",
          latestEval ? (latestEval.passed ? "PASS" : "FAIL") : "-",
          latestEval ? `Version ${latestEval.version}` : "No evals yet",
        ],
        ["PII Redactions", String(totalPii), `${totalDup} duplicates removed`],
        [
          "Ledger Events",
          String(state.history.length),
          `${state.curation_runs.length} curation runs`,
        ],
      ];
      document.getElementById("kpis").innerHTML = kpis.map(([label, val, note]) =>
        `<div class="card"><div class="kpi-label">${esc(label)}</div>` +
        `<div class="kpi-value">${esc(val)}</div>` +
        `<div class="kpi-note">${esc(note)}</div></div>`
      ).join("");

      const evalBody = document.querySelector("#eval-table tbody");
      evalBody.innerHTML = state.evaluations.length ? state.evaluations.map((ev) => {
        const c = ev.candidate || {};
        const b = ev.baseline;
        const delta = ev.score_delta === null || ev.score_delta === undefined
          ? "-" : `${ev.score_delta >= 0 ? "+" : ""}${(ev.score_delta * 100).toFixed(1)} pp`;
        const gateCls = ev.passed ? "badge-pass" : "badge-fail";
        const gateTxt = ev.passed ? "PASS" : "FAIL";
        const reasons = (ev.reasons || []).join("; ");
        return `<tr>
          <td><code>${esc(ev.version)}</code></td>
          <td>${pct(c.exact_match_rate)}</td>
          <td>${b ? pct(b.exact_match_rate) : "-"}</td>
          <td>${esc(delta)}</td>
          <td>${pct(c.schema_adherence_rate)}</td>
          <td>${esc(c.safety_violations ?? 0)}</td>
          <td><span class="badge ${gateCls}" title="${esc(reasons)}">${gateTxt}</span></td>
        </tr>`;
      }).join("") : `<tr><td colspan="7" class="muted">No evaluation reports found.</td></tr>`;

      const latRows = state.latency_series || [];
      const maxLat = Math.max(1, ...latRows.map((r) => Number(r.avg_latency_ms || 0)));
      document.getElementById("latency-bars").innerHTML = latRows.length ? latRows.map((r) => {
        const width = Math.max(4, Math.round((Number(r.avg_latency_ms || 0) / maxLat) * 100));
        const cls = r.kind === "baseline" ? "bar-fill baseline" : "bar-fill";
        return `<div class="bar-row">
          <span><code>${esc(r.label)}</code></span>
          <div class="bar-track"><div class="${cls}" style="width:${width}%"></div></div>
          <span class="bar-val">${Number(r.avg_latency_ms || 0).toFixed(1)} ms</span>
        </div>`;
      }).join("") : `<p class="muted">No latency data recorded.</p>`;

      document.querySelector("#pii-table tbody").innerHTML = state.curation_runs.length
        ? state.curation_runs.map((r) => `<tr>
            <td><code>${esc(r.run)}</code></td>
            <td>${esc(r.total_raw_records)}</td>
            <td>${esc(r.invalid_records)}</td>
            <td>${esc(r.duplicate_records)}</td>
            <td><strong>${esc(r.pii_redactions)}</strong></td>
          </tr>`).join("")
        : `<tr><td colspan="5" class="muted">No curation manifests found.</td></tr>`;

      document.querySelector("#dataset-table tbody").innerHTML = state.curation_runs.length
        ? state.curation_runs.map((r) => `<tr>
            <td><code>${esc(r.run)}</code></td>
            <td>
              <code title="${esc(r.dataset_sha256)}">
                ${esc(shortHash(r.dataset_sha256))}
              </code>
            </td>
            <td>${esc(r.train_count)}</td>
            <td>${esc(r.eval_count)}</td>
            <td>${esc(r.seed)}</td>
          </tr>`).join("")
        : `<tr><td colspan="5" class="muted">No datasets found.</td></tr>`;

      document.querySelector("#history-table tbody").innerHTML = state.history.length
        ? state.history.slice().reverse().map((h) => {
            const actionCls = h.action === "rollback" ? "badge-warn"
              : (h.action === "promote" ? "badge-pass" : "badge-info");
            const transition = h.to_version
              ? `${h.from_version || "none"} -> ${h.to_version}`
              : (h.version || "-");
            return `<tr>
              <td><span class="badge ${actionCls}">${esc(h.action)}</span></td>
              <td><code>${esc(transition)}</code></td>
              <td>${esc(h.reason || "-")}</td>
              <td class="muted">${esc((h.timestamp || "").replace("T", " ").slice(0, 19))}</td>
            </tr>`;
          }).join("")
        : `<tr><td colspan="4" class="muted">No promotion or rollback events recorded.</td></tr>`;
    }

    async function loadState() {
      const resp = await fetch("/api/state", { cache: "no-store" });
      if (!resp.ok) return;
      render(await resp.json());
    }

    document.getElementById("refresh-btn").addEventListener("click", loadState);
    loadState();
  </script>
</body>
</html>
"""


def _build_demo_state() -> dict[str, Any]:
    """Return realistic seeded state for out-of-the-box dashboard previews."""
    curation_runs = [
        {
            "run": "curate-v0.1.0",
            "total_raw_records": 420,
            "invalid_records": 14,
            "duplicate_records": 38,
            "pii_redactions": 27,
            "train_count": 294,
            "eval_count": 74,
            "seed": 42,
            "dataset_sha256": "60240063b4a39b5b477b732cbb11f3aa5863c92757cb18c41a89646b7392da08",
        },
        {
            "run": "curate-v0.2.0",
            "total_raw_records": 612,
            "invalid_records": 9,
            "duplicate_records": 51,
            "pii_redactions": 43,
            "train_count": 442,
            "eval_count": 110,
            "seed": 42,
            "dataset_sha256": "9c31a2f48e1107d449bc2591e0e43f6a773e15b20d11c8a91a44b2f0e321a8c1",
        },
        {
            "run": "curate-v0.2.1",
            "total_raw_records": 640,
            "invalid_records": 6,
            "duplicate_records": 44,
            "pii_redactions": 31,
            "train_count": 472,
            "eval_count": 118,
            "seed": 42,
            "dataset_sha256": "d1a4b90c42e887a1530fd26f41b2e987c55201fa6b77d213e4008b1a9f45ce22",
        },
    ]
    evaluations = [
        {
            "version": "v0.1.0",
            "candidate": {
                "total_cases": 50,
                "exact_match_rate": 0.82,
                "schema_adherence_rate": 0.96,
                "schema_failures": 2,
                "avg_latency_ms": 218.4,
                "safety_violations": 0,
            },
            "baseline": {
                "total_cases": 50,
                "exact_match_rate": 0.74,
                "schema_adherence_rate": 0.88,
                "schema_failures": 6,
                "avg_latency_ms": 244.0,
                "safety_violations": 0,
            },
            "score_delta": 0.08,
            "passed": True,
            "reasons": [],
        },
        {
            "version": "v0.2.0",
            "candidate": {
                "total_cases": 50,
                "exact_match_rate": 0.90,
                "schema_adherence_rate": 1.0,
                "schema_failures": 0,
                "avg_latency_ms": 182.6,
                "safety_violations": 0,
            },
            "baseline": {
                "total_cases": 50,
                "exact_match_rate": 0.82,
                "schema_adherence_rate": 0.96,
                "schema_failures": 2,
                "avg_latency_ms": 218.4,
                "safety_violations": 0,
            },
            "score_delta": 0.08,
            "passed": True,
            "reasons": [],
        },
        {
            "version": "v0.2.1",
            "candidate": {
                "total_cases": 50,
                "exact_match_rate": 0.84,
                "schema_adherence_rate": 0.94,
                "schema_failures": 3,
                "avg_latency_ms": 342.1,
                "safety_violations": 1,
            },
            "baseline": {
                "total_cases": 50,
                "exact_match_rate": 0.90,
                "schema_adherence_rate": 1.0,
                "schema_failures": 0,
                "avg_latency_ms": 182.6,
                "safety_violations": 0,
            },
            "score_delta": -0.06,
            "passed": False,
            "reasons": [
                "regression: score_delta -0.0600 < min_improvement 0.0000",
                "safety_violations 1 > max_safety_violations 0",
            ],
        },
    ]
    latency_series = [
        {"label": "baseline", "avg_latency_ms": 244.0, "kind": "baseline"},
        {"label": "v0.1.0", "avg_latency_ms": 218.4, "kind": "candidate"},
        {"label": "v0.2.0", "avg_latency_ms": 182.6, "kind": "candidate"},
        {"label": "v0.2.1", "avg_latency_ms": 342.1, "kind": "candidate"},
    ]
    models = [
        {
            "version": "v0.1.0",
            "base_model": "Qwen/Qwen2.5-7B-Instruct",
            "backend": "mock",
            "status": "archived",
        },
        {
            "version": "v0.2.0",
            "base_model": "Qwen/Qwen2.5-7B-Instruct",
            "backend": "trl_peft",
            "status": "active",
        },
        {
            "version": "v0.2.1",
            "base_model": "Qwen/Qwen2.5-7B-Instruct",
            "backend": "unsloth",
            "status": "rolled_back",
        },
    ]
    history = [
        {"action": "register", "version": "v0.1.0", "timestamp": "2026-12-20T14:10:00Z"},
        {
            "action": "promote",
            "from_version": None,
            "to_version": "v0.1.0",
            "reason": "passed_eval_gate",
            "timestamp": "2026-12-20T14:12:00Z",
        },
        {"action": "register", "version": "v0.2.0", "timestamp": "2026-12-24T09:30:00Z"},
        {
            "action": "promote",
            "from_version": "v0.1.0",
            "to_version": "v0.2.0",
            "reason": "passed_eval_gate",
            "timestamp": "2026-12-24T09:35:00Z",
        },
        {"action": "register", "version": "v0.2.1", "timestamp": "2026-12-29T18:00:00Z"},
        {
            "action": "promote",
            "from_version": "v0.2.0",
            "to_version": "v0.2.1",
            "reason": "canary_trial",
            "timestamp": "2026-12-29T18:05:00Z",
        },
        {
            "action": "rollback",
            "from_version": "v0.2.1",
            "to_version": "v0.2.0",
            "reason": "safety_and_latency_regression",
            "timestamp": "2026-12-29T18:40:00Z",
        },
    ]
    return {
        "source": "demo",
        "active_version": "v0.2.0",
        "models": models,
        "history": history,
        "curation_runs": curation_runs,
        "evaluations": evaluations,
        "latency_series": latency_series,
    }


def _collect_manifests(workdir: Path) -> list[dict[str, Any]]:
    runs: list[dict[str, Any]] = []
    if not workdir.is_dir():
        return runs
    for manifest_path in sorted(workdir.rglob("manifest.json")):
        try:
            data = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(data, dict):
            continue
        run_label = (
            manifest_path.parent.parent.name
            if manifest_path.parent.name == "data"
            else (manifest_path.parent.name)
        )
        runs.append(
            {
                "run": run_label,
                "total_raw_records": data.get("total_raw_records", 0),
                "invalid_records": data.get("invalid_records", 0),
                "duplicate_records": data.get("duplicate_records", 0),
                "pii_redactions": data.get("pii_redactions", 0),
                "train_count": data.get("train_count", 0),
                "eval_count": data.get("eval_count", 0),
                "seed": data.get("seed", 0),
                "dataset_sha256": data.get("dataset_sha256", ""),
            }
        )
    return runs


def _collect_eval_reports(workdir: Path) -> list[dict[str, Any]]:
    reports: list[dict[str, Any]] = []
    if not workdir.is_dir():
        return reports
    for eval_path in sorted(workdir.rglob("eval_report.json")):
        try:
            data = json.loads(eval_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(data, dict):
            continue
        reports.append(
            {
                "version": eval_path.parent.name,
                "candidate": data.get("candidate", {}),
                "baseline": data.get("baseline"),
                "score_delta": data.get("score_delta"),
                "passed": bool(data.get("passed", False)),
                "reasons": list(data.get("reasons", [])),
            }
        )
    return reports


def build_dashboard_state(
    registry_path: str | Path | None = None,
    workdir: str | Path | None = None,
    *,
    demo: bool = False,
    use_demo_if_missing: bool = True,
) -> dict[str, Any]:
    """Assemble dashboard state from local artifacts or seeded demo data."""
    if demo:
        return _build_demo_state()

    reg_path = Path(registry_path) if registry_path else None
    has_registry = reg_path is not None and reg_path.is_file()
    if not has_registry:
        if use_demo_if_missing:
            return _build_demo_state()
        return {
            "source": "live",
            "active_version": None,
            "models": [],
            "history": [],
            "curation_runs": [],
            "evaluations": [],
            "latency_series": [],
        }

    assert reg_path is not None
    registry = ModelRegistry(reg_path)
    models = [entry.to_dict() for entry in registry.list_models()]
    scan_dir = Path(workdir) if workdir else reg_path.parent
    curation_runs = _collect_manifests(scan_dir)
    evaluations = _collect_eval_reports(scan_dir)

    if not evaluations and models:
        for entry in models:
            metrics = entry.get("eval_metrics") or {}
            if metrics:
                evaluations.append(
                    {
                        "version": entry["version"],
                        "candidate": metrics,
                        "baseline": None,
                        "score_delta": None,
                        "passed": entry.get("status") != "rolled_back",
                        "reasons": [],
                    }
                )

    latency_series: list[dict[str, Any]] = []
    for ev in evaluations:
        baseline = ev.get("baseline")
        if isinstance(baseline, dict) and baseline.get("avg_latency_ms") is not None:
            latency_series.append(
                {
                    "label": f"{ev['version']} base",
                    "avg_latency_ms": float(baseline["avg_latency_ms"]),
                    "kind": "baseline",
                }
            )
        candidate = ev.get("candidate") or {}
        if candidate.get("avg_latency_ms") is not None:
            latency_series.append(
                {
                    "label": ev["version"],
                    "avg_latency_ms": float(candidate["avg_latency_ms"]),
                    "kind": "candidate",
                }
            )

    return {
        "source": "live",
        "active_version": registry.active_version,
        "models": models,
        "history": registry.history,
        "curation_runs": curation_runs,
        "evaluations": evaluations,
        "latency_series": latency_series,
    }


def _load_live_registry(
    registry_path: str | Path | None,
    demo: bool,
    audit_path: str | Path | None,
) -> ModelRegistry | None:
    """Return the on-disk registry for the registry API, or ``None``.

    The registry API is live-only: demo/seeded state is never reported as a
    real active model, and a missing registry file is an empty state.
    """
    if demo or registry_path is None or not Path(registry_path).is_file():
        return None
    return ModelRegistry(registry_path, audit_path=audit_path)


def _make_handler(
    registry_path: str | Path | None,
    workdir: str | Path | None,
    demo: bool,
    audit_path: str | Path | None = None,
) -> type[BaseHTTPRequestHandler]:
    class DashboardHandler(BaseHTTPRequestHandler):
        def _send_bytes(self, status: int, content_type: str, body: bytes) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _send_json(self, status: int, payload: dict[str, Any]) -> None:
            self._send_bytes(
                status,
                "application/json; charset=utf-8",
                json.dumps(payload, indent=2).encode("utf-8"),
            )

        def _is_loopback_client(self) -> bool:
            client = self.client_address[0] if self.client_address else None
            return is_loopback_address(client if isinstance(client, str) else None)

        def _require_loopback(self, what: str) -> bool:
            """Enforce owner-only access, even on a non-localhost bind."""
            if self._is_loopback_client():
                return True
            self._send_json(
                HTTPStatus.FORBIDDEN, {"error": f"{what} is available to the owner only"}
            )
            return False

        def _read_json_body(self, *, required: bool) -> dict[str, Any] | None:
            """Read a small JSON object body; sends a 400 and returns None on error.

            With ``required=False`` an empty body reads as ``{}``.
            """
            try:
                length = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                length = -1
            if length == 0 and not required:
                return {}
            if length <= 0 or length > 65536:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Expected a small JSON body"})
                return None
            try:
                body = json.loads(self.rfile.read(length).decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                body = None
            if not isinstance(body, dict):
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Expected a JSON object body"})
                return None
            return body

        def _registry_or_404(self) -> ModelRegistry | None:
            registry = _load_live_registry(registry_path, demo, audit_path)
            if registry is None:
                self._send_json(
                    HTTPStatus.NOT_FOUND,
                    {"error": "No model registry found", "active_version": None, "model": None},
                )
            return registry

        def do_GET(self) -> None:  # noqa: N802
            route = self.path.split("?", 1)[0]
            if route in ("/", "/index.html"):
                page = DASHBOARD_HTML.replace("</body>", CHAT_PANEL_HTML + "</body>", 1)
                self._send_bytes(
                    HTTPStatus.OK,
                    "text/html; charset=utf-8",
                    page.encode("utf-8"),
                )
                return
            if route == "/api/state":
                state = build_dashboard_state(
                    registry_path=registry_path,
                    workdir=workdir,
                    demo=demo,
                )
                self._send_json(HTTPStatus.OK, state)
                return
            if route == "/api/health":
                state = build_dashboard_state(
                    registry_path=registry_path,
                    workdir=workdir,
                    demo=demo,
                )
                self._send_json(HTTPStatus.OK, {"status": "ok", "source": state["source"]})
                return
            if route in ("/api/registry/active", "/api/registry/models"):
                if not self._require_loopback("Registry API"):
                    return
                registry = _load_live_registry(registry_path, demo, audit_path)
                if route == "/api/registry/models":
                    self._send_json(
                        HTTPStatus.OK,
                        {
                            "active_version": registry.active_version if registry else None,
                            "models": (
                                [entry.to_dict() for entry in registry.list_models()]
                                if registry
                                else []
                            ),
                        },
                    )
                    return
                entry = registry.active_entry() if registry else None
                if entry is None:
                    self._send_json(
                        HTTPStatus.NOT_FOUND,
                        {"error": "No active model", "active_version": None, "model": None},
                    )
                    return
                self._send_json(HTTPStatus.OK, entry.to_dict())
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found", "path": route})

        def do_POST(self) -> None:  # noqa: N802
            route = self.path.split("?", 1)[0]
            if route == "/api/chat":
                self._handle_chat()
                return
            if route in ("/api/registry/promote", "/api/registry/rollback"):
                self._handle_registry_write(route)
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found", "path": route})

        def _handle_chat(self) -> None:
            # Owner-only: chat is served solely to loopback clients, even if
            # the dashboard itself was bound to a non-localhost host.
            if not self._require_loopback("Chat"):
                return
            body = self._read_json_body(required=True)
            if body is None:
                return
            question = body.get("question")
            if not isinstance(question, str) or not question.strip():
                self._send_json(
                    HTTPStatus.BAD_REQUEST,
                    {"error": "Expected JSON with a 'question' string"},
                )
                return
            state = build_dashboard_state(
                registry_path=registry_path,
                workdir=workdir,
                demo=demo,
            )
            snapshot = build_snapshot(state)
            self._send_json(
                HTTPStatus.OK,
                {"answer": answer_question(question, snapshot), "snapshot": snapshot},
            )

        def _handle_registry_write(self, route: str) -> None:
            # Loopback-only, like chat: promotion/rollback change which
            # model is active and append audit traces.
            if not self._require_loopback("Registry API"):
                return
            body = self._read_json_body(required=route.endswith("/promote"))
            if body is None:
                return
            reason = body.get("reason")
            if reason is not None and not isinstance(reason, str):
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "'reason' must be a string"})
                return
            registry = self._registry_or_404()
            if registry is None:
                return
            try:
                if route.endswith("/promote"):
                    version = body.get("version")
                    if not isinstance(version, str) or not version.strip():
                        self._send_json(
                            HTTPStatus.BAD_REQUEST,
                            {"error": "Expected JSON with a 'version' string"},
                        )
                        return
                    entry = registry.promote(version, reason=reason or "passed_eval_gate")
                else:
                    target = body.get("to_version", body.get("target_version"))
                    if target is not None and not isinstance(target, str):
                        self._send_json(
                            HTTPStatus.BAD_REQUEST,
                            {"error": "'to_version' must be a string"},
                        )
                        return
                    entry = registry.rollback(
                        target_version=target, reason=reason or "manual_rollback"
                    )
            except KeyError as exc:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": str(exc).strip("'")})
                return
            except ValueError as exc:
                self._send_json(HTTPStatus.CONFLICT, {"error": str(exc)})
                return
            self._send_json(HTTPStatus.OK, entry.to_dict())

        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            del format, args

    return DashboardHandler


def create_dashboard_server(
    host: str = "127.0.0.1",
    port: int = 8080,
    *,
    registry_path: str | Path | None = None,
    workdir: str | Path | None = None,
    demo: bool = False,
    audit_path: str | Path | None = None,
) -> ThreadingHTTPServer:
    """Create a configured ``ThreadingHTTPServer`` serving the dashboard.

    Registry API (loopback-only): ``GET /api/registry/active``,
    ``GET /api/registry/models``, ``POST /api/registry/promote`` and
    ``POST /api/registry/rollback``. Promotion/rollback audit traces go to
    ``audit_path`` (default: ``audit.jsonl`` beside the registry file).
    """
    handler = _make_handler(
        registry_path=registry_path, workdir=workdir, demo=demo, audit_path=audit_path
    )
    return ThreadingHTTPServer((host, port), handler)


def serve_dashboard(
    host: str = "127.0.0.1",
    port: int = 8080,
    *,
    registry_path: str | Path | None = None,
    workdir: str | Path | None = None,
    demo: bool = False,
    audit_path: str | Path | None = None,
) -> None:
    """Start the local dashboard server until interrupted."""
    server = create_dashboard_server(
        host=host,
        port=port,
        registry_path=registry_path,
        workdir=workdir,
        demo=demo,
        audit_path=audit_path,
    )
    bound_host, bound_port = server.server_address[:2]
    host_text = bound_host.decode() if isinstance(bound_host, bytes) else bound_host
    print(f"Serving retrain dashboard at http://{host_text}:{bound_port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down dashboard server.")
    finally:
        server.server_close()
