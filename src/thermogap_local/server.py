"""FastAPI local Web Console backend for ThermoGap-Local (Spark-X2.6 x SkillHub)."""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, PlainTextResponse
from pydantic import BaseModel, Field

from thermogap_local.sensors import (
    TelemetrySample,
    capture_live_sample,
    load_jsonl_trace,
    load_replay_scenarios,
    parse_csv_trace,
    sanitize_record,
    scenario_to_samples,
)
from thermogap_local.skillhub_runner import load_skillhub_skill, run_skillhub_preflight
from thermogap_local.spark_engine import SparkEndpointConfig, run_spark_diagnosis


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SKILL_DIR = PROJECT_ROOT / "skills" / "thermogap-audit"
LIVE_JSONL_PATH = PROJECT_ROOT / "data" / "live_rtx3070_telemetry.jsonl"
REPLAY_PATH = PROJECT_ROOT / "data" / "replay_scenarios.json"
STATIC_HTML_PATH = Path(__file__).resolve().parent / "static" / "index.html"


class DiagnoseRequest(BaseModel):
    source: str = Field(default="live_jsonl", description="live_jsonl | replay | csv")
    scenario_id: str | None = Field(default=None, description="Replay scenario ID when source=replay")
    csv_text: str | None = Field(default=None, description="Optional raw CSV when source=csv")
    expected_cadence_sec: float = Field(default=60.0, gt=0.0)
    gap_multiplier: float = Field(default=2.5, gt=1.0)
    endpoint_url: str | None = None
    model_id: str | None = None
    try_live_endpoint: bool = False
    simulate_hallucination: bool = False


def create_app() -> FastAPI:
    app = FastAPI(
        title="ThermoGap-Local · Spark-X2.6 x SkillHub Edge Hardware Console",
        version="1.0.0",
    )

    state: dict[str, Any] = {
        "start_epoch": time.time(),
        "live_ring": [],
        "last_report": None,
    }

    def _load_initial_live_ring() -> list[TelemetrySample]:
        if LIVE_JSONL_PATH.exists():
            samples, _ = load_jsonl_trace(LIVE_JSONL_PATH)
            return samples
        return []

    state["live_ring"] = _load_initial_live_ring()

    @app.get("/", response_class=HTMLResponse)
    def serve_console() -> HTMLResponse:
        if not STATIC_HTML_PATH.exists():
            raise HTTPException(status_code=500, detail="Web console HTML asset missing.")
        return HTMLResponse(STATIC_HTML_PATH.read_text(encoding="utf-8"))

    @app.get("/api/health")
    def api_health() -> dict[str, Any]:
        skill = load_skillhub_skill(SKILL_DIR)
        cfg = SparkEndpointConfig.from_env()
        return {
            "status": "ok",
            "app": "ThermoGap-Local",
            "version": "1.0.0",
            "offline_ready": True,
            "skill_verified": skill.manifest_verified,
            "skill_name": skill.name,
            "skill_version": skill.version,
            "spark_config": cfg.to_public_dict(),
            "live_samples_buffered": len(state["live_ring"]),
        }

    @app.get("/api/skill/manifest")
    def api_skill_manifest() -> dict[str, Any]:
        skill = load_skillhub_skill(SKILL_DIR)
        return skill.to_dict()

    @app.get("/api/telemetry/live")
    def api_telemetry_live(probe_now: bool = True) -> dict[str, Any]:
        """Return live physical RTX 3070 + CPU + RAM sensor reading plus recent history."""
        if probe_now:
            next_id = (state["live_ring"][-1].row_id + 1) if state["live_ring"] else 1
            sample = capture_live_sample(next_id, state["start_epoch"], include_cpu_cim=True)
            if state["live_ring"]:
                last_ts = state["live_ring"][-1].timestamp_sec
                mono_ts = round(max(last_ts + 1.0, sample.timestamp_sec), 2)
                sample = TelemetrySample(**{**sample.to_dict(), "timestamp_sec": mono_ts})
            state["live_ring"].append(sample)
            if len(state["live_ring"]) > 40:
                state["live_ring"] = state["live_ring"][-40:]
        latest = state["live_ring"][-1] if state["live_ring"] else capture_live_sample(1, state["start_epoch"])
        return sanitize_record(
            {
                "latest": latest.to_dict(),
                "history": [s.to_dict() for s in state["live_ring"][-24:]],
                "captured_count": len(state["live_ring"]),
            }
        )

    @app.get("/api/telemetry/scenarios")
    def api_telemetry_scenarios() -> dict[str, Any]:
        scenarios = load_replay_scenarios(REPLAY_PATH) if REPLAY_PATH.exists() else []
        summary = [
            {
                "id": s["id"],
                "title": s["title"],
                "category": s["category"],
                "expected_cadence_sec": s.get("expected_cadence_sec", 60.0),
                "description": s["description"],
                "sample_count": len(s.get("samples", [])),
                "hardware_origin": s.get("hardware_origin", "offline_replay"),
            }
            for s in scenarios
        ]
        return {"scenarios": summary}

    @app.post("/api/diagnose")
    def api_diagnose(req: DiagnoseRequest) -> dict[str, Any]:
        skill = load_skillhub_skill(SKILL_DIR)
        cadence = req.expected_cadence_sec

        if req.source == "replay":
            scenarios = load_replay_scenarios(REPLAY_PATH) if REPLAY_PATH.exists() else []
            target = next((s for s in scenarios if s["id"] == req.scenario_id), None)
            if target is None:
                raise HTTPException(status_code=404, detail=f"Replay scenario not found: {req.scenario_id!r}")
            samples, sha = scenario_to_samples(target)
            cadence = float(target.get("expected_cadence_sec", req.expected_cadence_sec))
            label = str(target["title"])
        elif req.source == "csv":
            if not req.csv_text or not req.csv_text.strip():
                raise HTTPException(status_code=400, detail="csv_text is required when source='csv'.")
            samples, sha = parse_csv_trace(req.csv_text)
            label = "Custom Hardware CSV Trace"
        else:
            if not LIVE_JSONL_PATH.exists():
                raise HTTPException(status_code=404, detail="Live RTX 3070 JSONL telemetry ledger not found.")
            samples, sha = load_jsonl_trace(LIVE_JSONL_PATH)
            cadence = 2.0
            label = "Real RTX 3070 Live Capture (with Physical Collector Pause Gap)"

        audit = run_skillhub_preflight(
            samples,
            sha,
            skill,
            expected_cadence_sec=cadence,
            gap_multiplier=req.gap_multiplier,
        )
        base_cfg = SparkEndpointConfig.from_env()
        cfg = SparkEndpointConfig(
            endpoint_url=req.endpoint_url or base_cfg.endpoint_url,
            model_id=req.model_id or base_cfg.model_id,
            quantization=base_cfg.quantization,
            api_key=base_cfg.api_key,
        )
        report = run_spark_diagnosis(
            audit,
            scenario_label=label,
            config=cfg,
            try_live_endpoint=req.try_live_endpoint,
            simulate_hallucination=req.simulate_hallucination,
        )
        out = sanitize_record(report.to_dict())
        state["last_report"] = out
        return out

    @app.get("/api/export/markdown", response_class=PlainTextResponse)
    def api_export_markdown(scenario_id: str | None = None) -> PlainTextResponse:
        if scenario_id:
            rep = api_diagnose(DiagnoseRequest(source="replay", scenario_id=scenario_id))
        elif state["last_report"] is not None:
            rep = state["last_report"]
        else:
            rep = api_diagnose(DiagnoseRequest(source="live_jsonl"))

        md = format_report_markdown(rep)
        return PlainTextResponse(md, media_type="text/markdown; charset=utf-8")

    return app


def format_report_markdown(rep: dict[str, Any]) -> str:
    """Render a clean, sanitized, zero-dollar-sign Markdown audit receipt for export."""
    audit = rep["audit"]
    spark = rep["spark_raw_json"]
    health = rep["health"]
    now_utc = datetime.now(tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%SZ")

    lines = [
        f"# ThermoGap-Local Hardware Audit Receipt",
        "",
        f"- **Generated (UTC)**: `{now_utc}`",
        f"- **Scenario**: {rep['scenario_label']}",
        f"- **SkillHub Skill**: `{audit['skill_name']}` `v{audit['skill_version']}` (manifest verified: `{audit['manifest_verified']}`, SHA-256 `{audit['skill_sha256'][:16]}...`)",
        f"- **Trace Provenance SHA-256**: `{audit['trace_sha256']}`",
        f"- **Spark-X2.6 Model**: `{rep['endpoint_meta']['hf_repo_id']}` (`{rep['endpoint_meta']['quantization']}`, rev `{rep['endpoint_meta']['hf_revision'][:12]}`)",
        f"- **Execution Mode**: `{rep['execution_mode']}` ({rep['latency_ms']} ms)",
        f"- **Fail-Closed Provenance Gate**: **{rep['fail_closed_gate']}**",
        f"- **Hardware Health Score**: **{health['score']} / 100 ({health['grade']})**",
        "",
        "## Preflight Summary",
        "",
        f"- Deterministic Class: `{audit['deterministic_class']}`",
        f"- Sample Count: `{audit['sample_count']}` (expected cadence `{audit['expected_cadence_sec']}s`, gap threshold `{audit['gap_threshold_sec']}s`)",
        f"- Temperature Range: `{audit['min_celsius']} C` to `{audit['max_celsius']} C` (avg `{audit['avg_celsius']} C`, net delta `{audit['net_delta_celsius']:+.2f} C`)",
        f"- Detected Gaps (`TS_GAP`): `{len(audit['gaps'])}` | Clock Rollbacks: `{len(audit['clock_rollbacks'])}` | Unit Conversions: `{audit['unit_conversions']}`",
        "",
        "## Spark-X2.6 Structured Diagnosis",
        "",
        f"- **Verdict**: `{spark.get('verdict')}`",
        f"- **Summary**: {spark.get('summary')}",
        f"- **Explanation**: {spark.get('explanation')}",
        f"- **Cited Rows Verified**: `{rep['cited_rows_verified']}` | **Gap Preserved**: `{rep['gap_preserved']}`",
        "",
        "### Recommendations",
    ]
    for rec in spark.get("recommendations", []):
        lines.append(f"- {rec}")

    if rep["gate_reasons"]:
        lines.extend(["", "### Fail-Closed Gate Escalation Reasons"])
        for r in rep["gate_reasons"]:
            lines.append(f"- {r}")

    lines.append("")
    return "\n".join(lines).replace(chr(36), "USD ")


app = create_app()
