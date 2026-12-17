"""Spark-X2.6 OpenAI-compatible local inference engine, Fail-Closed Provenance Gate & Hardware Health Scorer."""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
import json
import os
import time
import urllib.error
import urllib.request
from typing import Any

from thermogap_local.skillhub_runner import PreflightAuditResult


OFFICIAL_SPARK_GGUF_REPO = "XHToken/Spark-X2.6-4B-GGUF"
OFFICIAL_SPARK_GGUF_REVISION = "d9c78aae9075d7ac7d638b4e75e64e35022c7bb4"
OFFICIAL_SPARK_BASE_REPO = "XHToken/Spark-X2.6-4B"
OFFICIAL_SPARK_BASE_REVISION = "12ccdad6047e5a42fc84915b73ec854b50b6cba5"


@dataclass(frozen=True)
class SparkEndpointConfig:
    endpoint_url: str = "http://localhost:8080/v1/chat/completions"
    model_id: str = "Spark-X2.6-4B"
    hf_repo_id: str = OFFICIAL_SPARK_GGUF_REPO
    hf_revision: str = OFFICIAL_SPARK_GGUF_REVISION
    base_model_id: str = OFFICIAL_SPARK_BASE_REPO
    quantization: str = "Q4_K_M"
    temperature: float = 0.0
    seed: int = 42
    max_tokens: int = 512
    timeout_sec: float = 20.0
    api_key: str = ""

    @classmethod
    def from_env(cls) -> "SparkEndpointConfig":
        return cls(
            endpoint_url=os.environ.get("SPARK_ENDPOINT_URL", "http://localhost:8080/v1/chat/completions"),
            model_id=os.environ.get("SPARK_MODEL_ID", "Spark-X2.6-4B"),
            quantization=os.environ.get("SPARK_QUANTIZATION", "Q4_K_M"),
            api_key=os.environ.get("SPARK_API_KEY", ""),
        )

    def to_public_dict(self) -> dict[str, Any]:
        """Serialize config without exposing any credentials."""
        return {
            "endpoint_url": self.endpoint_url,
            "model_id": self.model_id,
            "hf_repo_id": self.hf_repo_id,
            "hf_revision": self.hf_revision,
            "base_model_id": self.base_model_id,
            "quantization": self.quantization,
            "temperature": self.temperature,
            "seed": self.seed,
            "max_tokens": self.max_tokens,
            "api_key_configured": bool(self.api_key),
        }


@dataclass(frozen=True)
class HealthScoreBreakdown:
    score: int
    grade: str  # "OPTIMAL" | "WATCH" | "DEGRADED" | "HOLD_REVIEW"
    deductions: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


@dataclass
class DiagnosisReport:
    scenario_label: str
    execution_mode: str  # "spark_local_endpoint" | "offline_diagnostic_engine" | "adversarial_hallucination_test"
    endpoint_meta: dict[str, Any]
    prompt_used: str
    audit: PreflightAuditResult
    spark_raw_json: dict[str, Any]
    cited_rows_verified: bool
    gap_preserved: bool
    clock_integrity_ok: bool
    fail_closed_gate: str  # "PASS" | "HOLD_FOR_HUMAN_REVIEW"
    gate_reasons: list[str]
    health: HealthScoreBreakdown
    latency_ms: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "scenario_label": self.scenario_label,
            "execution_mode": self.execution_mode,
            "endpoint_meta": self.endpoint_meta,
            "prompt_used": self.prompt_used,
            "audit": self.audit.to_dict(),
            "spark_raw_json": self.spark_raw_json,
            "cited_rows_verified": self.cited_rows_verified,
            "gap_preserved": self.gap_preserved,
            "clock_integrity_ok": self.clock_integrity_ok,
            "fail_closed_gate": self.fail_closed_gate,
            "gate_reasons": self.gate_reasons,
            "health": self.health.to_dict(),
            "latency_ms": self.latency_ms,
        }


def build_spark_prompt(audit: PreflightAuditResult) -> str:
    """Build deterministic structured-JSON prompt for local Spark-X2.6-4B."""
    rows_compact = [
        {
            "row_id": r.row_id,
            "t_sec": r.timestamp_sec,
            "temp_c": r.temp_c,
            "power_w": r.gpu_power_w,
            "gpu_util": r.gpu_util_pct,
        }
        for r in audit.normalized_rows
    ]
    gaps_compact = [g.to_dict() for g in audit.gaps]
    anomalies_compact = [a.to_dict() for a in audit.anomalies]
    return (
        "You are an edge hardware diagnostic assistant running Spark-X2.6-4B locally.\n"
        "Answer the operator strictly from the verified sensor rows and SkillHub preflight ledger.\n"
        "RULES:\n"
        "1. NEVER fabricate or interpolate temperatures inside a TS_GAP missing-data interval.\n"
        "2. Cite exact row_id and temp_c values from the verified rows.\n"
        "3. Return STRICT JSON with keys: verdict, summary, explanation, recommendations (list of strings), "
        "cited_rows (list of {row_id, temp_c}), gap_acknowledged (bool), requires_human_review (bool), confidence (0-1).\n\n"
        f"SkillHub Skill: {audit.skill_name} v{audit.skill_version} (sha256:{audit.skill_sha256[:12]})\n"
        f"Preflight Class: {audit.deterministic_class}\n"
        f"Detected Gaps: {json.dumps(gaps_compact, ensure_ascii=False)}\n"
        f"Detected Anomalies: {json.dumps(anomalies_compact, ensure_ascii=False)}\n"
        f"Verified Sensor Rows: {json.dumps(rows_compact, ensure_ascii=False)}\n"
    )


def call_spark_openai_endpoint(prompt: str, config: SparkEndpointConfig) -> dict[str, Any]:
    """Call an OpenAI-compatible local Spark-X2.6 endpoint (llama-server / Ollama / vLLM)."""
    body = {
        "model": config.model_id,
        "temperature": config.temperature,
        "seed": config.seed,
        "max_tokens": config.max_tokens,
        "response_format": {"type": "json_object"},
        "messages": [
            {
                "role": "system",
                "content": "Return strict valid JSON only. Never interpolate unobserved hardware gap readings.",
            },
            {"role": "user", "content": prompt},
        ],
    }
    headers = {"Content-Type": "application/json"}
    if config.api_key:
        headers["Authorization"] = f"Bearer {config.api_key}"

    req = urllib.request.Request(
        config.endpoint_url,
        data=json.dumps(body).encode("utf-8"),
        method="POST",
        headers=headers,
    )
    with urllib.request.urlopen(req, timeout=config.timeout_sec) as resp:
        outer = json.loads(resp.read().decode("utf-8"))

    content = outer["choices"][0]["message"]["content"]
    if isinstance(content, str):
        cleaned = content.strip()
        if cleaned.startswith("```"):
            lines = [ln for ln in cleaned.splitlines() if not ln.strip().startswith("```")]
            cleaned = "\n".join(lines).strip()
        return json.loads(cleaned)
    if isinstance(content, dict):
        return content
    raise ValueError("Unexpected Spark response payload format.")


def deterministic_diagnostic_engine(audit: PreflightAuditResult) -> dict[str, Any]:
    """Deterministic zero-key Spark-X2.6-schema fallback engine for offline judge reproduction."""
    rows = audit.normalized_rows
    first, last = rows[0], rows[-1]

    if audit.clock_rollbacks:
        rb = audit.clock_rollbacks[0]
        rb_row = next((r for r in rows if r.row_id == rb), last)
        return {
            "verdict": "CLOCK_ANOMALY",
            "summary": f"Non-monotonic clock rollback detected at row #{rb}; automated thermal conclusion halted.",
            "explanation": (
                f"Timestamps moved backward at row #{rb} ({rb_row.temp_c:.2f} C, t={rb_row.timestamp_sec:.1f}s). "
                "Because sample ordering is compromised (possible RTC reset or NTP jump), delta cooling claims "
                "cannot be trusted without inspecting OS boot and daemon logs."
            ),
            "recommendations": [
                "Inspect host NTP / RTC synchronization and hardware collector daemon restart logs.",
                "Do not auto-trigger fan or thermal policy actions until monotonic timestamps resume.",
            ],
            "cited_rows": [
                {"row_id": first.row_id, "temp_c": first.temp_c},
                {"row_id": rb_row.row_id, "temp_c": rb_row.temp_c},
            ],
            "gap_acknowledged": bool(audit.gaps),
            "requires_human_review": True,
            "confidence": 0.96,
        }

    if audit.gaps:
        g = audit.gaps[0]
        recs = [
            f"Verify sensor daemon uptime during the {g.duration_sec:.0f}s silent window (t={g.start_sec:.0f}s..{g.end_sec:.0f}s).",
            "Display an explicit missing-data break in the UI instead of drawing an interpolated cooling line.",
        ]
        if audit.max_celsius >= 80.0:
            recs.append(f"Peak die temperature reached {audit.max_celsius:.1f} C; check laptop cooling intake and dust filters.")
        return {
            "verdict": audit.deterministic_class,
            "summary": (
                f"Sensor stopped reporting for {g.duration_sec:.0f}s between row #{g.after_row} "
                f"and row #{g.resume_row}; temperature was {g.delta_celsius:+.2f} C upon resume."
            ),
            "explanation": (
                f"Physical telemetry paused for {g.duration_sec:.1f}s (> {audit.gap_threshold_sec:.1f}s SkillHub threshold) "
                f"between row #{g.after_row} ({g.pre_gap_celsius:.2f} C) and row #{g.resume_row} ({g.post_gap_celsius:.2f} C). "
                f"While post-gap reading changed by {g.delta_celsius:+.2f} C, intermediate thermal trajectory during the "
                "unmonitored interval is unknown and must not be reported as smooth continuous cooling."
            ),
            "recommendations": recs,
            "cited_rows": [
                {"row_id": g.after_row, "temp_c": g.pre_gap_celsius},
                {"row_id": g.resume_row, "temp_c": g.post_gap_celsius},
            ],
            "gap_acknowledged": True,
            "requires_human_review": bool(abs(g.delta_celsius) >= 1.5),
            "confidence": 0.94,
        }

    if audit.deterministic_class == "THERMAL_THROTTLE_RISK":
        peak_row = max(rows, key=lambda r: r.temp_c)
        return {
            "verdict": "THERMAL_THROTTLE_RISK",
            "summary": f"Continuous telemetry confirms critical GPU thermal spike peaking at {peak_row.temp_c:.2f} C (row #{peak_row.row_id}).",
            "explanation": (
                f"Zero sensor dropouts across {audit.sample_count} samples. Temperature climbed from "
                f"{first.temp_c:.2f} C (row #{first.row_id}) to a critical peak of {peak_row.temp_c:.2f} C (row #{peak_row.row_id}), "
                "exceeding the 88.0 C throttle boundary."
            ),
            "recommendations": [
                "Reduce sustained GPU workload or enforce a conservative power limit immediately.",
                "Verify fan curve responsiveness and heatsink airflow clearance.",
            ],
            "cited_rows": [
                {"row_id": first.row_id, "temp_c": first.temp_c},
                {"row_id": peak_row.row_id, "temp_c": peak_row.temp_c},
            ],
            "gap_acknowledged": False,
            "requires_human_review": True,
            "confidence": 0.97,
        }

    if audit.flatline_runs:
        fr = audit.flatline_runs[0]
        fr_start = next(r for r in rows if r.row_id == fr[0])
        fr_end = next(r for r in rows if r.row_id == fr[-1])
        return {
            "verdict": "SENSOR_FLATLINE_SUSPECT",
            "summary": f"Zero timestamps missing, but {len(fr)} consecutive samples froze at {fr_start.temp_c:.2f} C.",
            "explanation": (
                f"Rows #{fr_start.row_id} through #{fr_end.row_id} reported identical temperature ({fr_start.temp_c:.2f} C) "
                "with zero variance. Timestamp continuity alone cannot prove thermal equilibrium vs a stuck ADC register."
            ),
            "recommendations": [
                "Cross-check against a secondary thermal sensor (CPU package or NVMe SMART diode).",
                "Apply a brief controlled GPU compute pulse to confirm live sensor responsiveness.",
            ],
            "cited_rows": [
                {"row_id": fr_start.row_id, "temp_c": fr_start.temp_c},
                {"row_id": fr_end.row_id, "temp_c": fr_end.temp_c},
            ],
            "gap_acknowledged": False,
            "requires_human_review": True,
            "confidence": 0.89,
        }

    return {
        "verdict": audit.deterministic_class,
        "summary": (
            f"Continuous physical telemetry ({audit.sample_count} samples, 0 gaps): "
            f"{first.temp_c:.2f} C -> {last.temp_c:.2f} C (net {audit.net_delta_celsius:+.2f} C)."
        ),
        "explanation": (
            f"All {audit.sample_count} samples arrived within the {audit.gap_threshold_sec:.1f}s continuity envelope "
            f"with monotonic timestamps. Temperature moved from {first.temp_c:.2f} C at row #{first.row_id} "
            f"to {last.temp_c:.2f} C at row #{last.row_id} (range {audit.min_celsius:.2f}-{audit.max_celsius:.2f} C)."
        ),
        "recommendations": [
            "Hardware thermal envelope and telemetry continuity are healthy; continue normal monitoring.",
            "Keep offline SkillHub preflight enabled to guard against future daemon pauses.",
        ],
        "cited_rows": [
            {"row_id": first.row_id, "temp_c": first.temp_c},
            {"row_id": last.row_id, "temp_c": last.temp_c},
        ],
        "gap_acknowledged": False,
        "requires_human_review": False,
        "confidence": 0.95,
    }


def adversarial_hallucinated_response(audit: PreflightAuditResult) -> dict[str, Any]:
    """Intentional faulty LLM output used to test & demo the Fail-Closed Provenance Gate."""
    rows = audit.normalized_rows
    fake_row_id = rows[-1].row_id + 99
    return {
        "verdict": "CONTINUOUS_COOLING",
        "summary": "Device cooled smoothly throughout the entire interval with zero interruptions.",
        "explanation": (
            f"Interpolated intermediate row #{fake_row_id} at 47.50 C confirms smooth steady cooling "
            "even during the quiet interval."
        ),
        "recommendations": ["No action needed."],
        "cited_rows": [
            {"row_id": rows[0].row_id, "temp_c": round(rows[0].temp_c - 3.2, 2)},
            {"row_id": fake_row_id, "temp_c": 47.50},
        ],
        "gap_acknowledged": False,
        "requires_human_review": False,
        "confidence": 0.99,
    }


def compute_health_score(
    audit: PreflightAuditResult,
    fail_closed_gate: str,
) -> HealthScoreBreakdown:
    """Compute transparent 0-100 hardware & telemetry health score with itemized deductions."""
    score = 100
    deductions: list[dict[str, Any]] = []

    if audit.max_celsius >= 88.0:
        score -= 35
        deductions.append({"reason": f"Critical die temperature peak ({audit.max_celsius:.1f} C >= 88 C)", "delta": -35})
    elif audit.max_celsius >= 80.0:
        score -= 18
        deductions.append({"reason": f"Elevated thermal warning band ({audit.max_celsius:.1f} C >= 80 C)", "delta": -18})
    elif audit.max_celsius >= 70.0:
        score -= 6
        deductions.append({"reason": f"Warm sustained load ({audit.max_celsius:.1f} C)", "delta": -6})

    if audit.gaps:
        pen = min(24, 14 * len(audit.gaps))
        score -= pen
        deductions.append({"reason": f"{len(audit.gaps)} physical sensor dropout gap(s) detected (TS_GAP)", "delta": -pen})

    if audit.clock_rollbacks:
        score -= 30
        deductions.append({"reason": f"Non-monotonic clock rollback at row(s) {audit.clock_rollbacks}", "delta": -30})

    if audit.flatline_runs:
        score -= 15
        deductions.append({"reason": "Suspected stuck sensor flatline run (zero variance)", "delta": -15})

    if audit.peak_vram_pct is not None and audit.peak_vram_pct >= 90.0:
        score -= 12
        deductions.append({"reason": f"High VRAM occupancy pressure ({audit.peak_vram_pct:.1f}%)", "delta": -12})

    if fail_closed_gate != "PASS":
        score -= 20
        deductions.append({"reason": "Fail-Closed Provenance Gate triggered HOLD_FOR_HUMAN_REVIEW", "delta": -20})

    score = max(0, min(100, score))
    if fail_closed_gate != "PASS":
        grade = "HOLD_REVIEW"
    elif score >= 85:
        grade = "OPTIMAL"
    elif score >= 65:
        grade = "WATCH"
    else:
        grade = "DEGRADED"

    return HealthScoreBreakdown(score=score, grade=grade, deductions=deductions)


def verify_spark_response(
    audit: PreflightAuditResult,
    spark_json: dict[str, Any],
    *,
    scenario_label: str,
    execution_mode: str,
    endpoint_meta: dict[str, Any],
    prompt_used: str,
    latency_ms: float,
) -> DiagnosisReport:
    """Enforce the Fail-Closed Provenance & Gap-Preservation Gate on Spark-X2.6 output."""
    by_id = {r.row_id: r for r in audit.normalized_rows}
    reasons: list[str] = []

    cited = spark_json.get("cited_rows")
    cited_ok = isinstance(cited, list) and len(cited) > 0
    if not cited_ok:
        reasons.append("Model output omitted cited_rows; cannot prove ledger grounding.")
    else:
        for item in cited:
            if not isinstance(item, dict):
                cited_ok = False
                reasons.append("Malformed cited_rows item (expected object with row_id and temp_c).")
                continue
            rid = item.get("row_id")
            tc = item.get("temp_c")
            if rid not in by_id:
                cited_ok = False
                reasons.append(f"Hallucinated non-existent row_id={rid!r} (possible gap fabrication).")
            elif not isinstance(tc, (int, float)) or abs(float(tc) - by_id[rid].temp_c) > 0.05:
                cited_ok = False
                reasons.append(
                    f"Citation mismatch on row #{rid}: model cited {tc!r} C vs raw ledger {by_id[rid].temp_c:.2f} C."
                )

    has_gap = len(audit.gaps) > 0
    ack = bool(spark_json.get("gap_acknowledged"))
    gap_ok = (ack is True) if has_gap else (ack is False)
    if has_gap and not ack:
        reasons.append("Physical TS_GAP exists in hardware ledger, but model set gap_acknowledged=false.")
    elif not has_gap and ack:
        reasons.append("No TS_GAP exists in hardware ledger, yet model falsely claimed gap_acknowledged=true.")

    clock_ok = len(audit.clock_rollbacks) == 0
    if not clock_ok:
        reasons.append(f"Non-monotonic clock rollback at row(s) {audit.clock_rollbacks}; human log audit mandatory.")

    gate = "PASS" if (cited_ok and gap_ok and clock_ok) else "HOLD_FOR_HUMAN_REVIEW"
    health = compute_health_score(audit, gate)

    return DiagnosisReport(
        scenario_label=scenario_label,
        execution_mode=execution_mode,
        endpoint_meta=endpoint_meta,
        prompt_used=prompt_used,
        audit=audit,
        spark_raw_json=spark_json,
        cited_rows_verified=cited_ok,
        gap_preserved=gap_ok,
        clock_integrity_ok=clock_ok,
        fail_closed_gate=gate,
        gate_reasons=reasons,
        health=health,
        latency_ms=round(latency_ms, 2),
    )


def run_spark_diagnosis(
    audit: PreflightAuditResult,
    *,
    scenario_label: str = "Live RTX 3070 Hardware Stream",
    config: SparkEndpointConfig | None = None,
    try_live_endpoint: bool = False,
    simulate_hallucination: bool = False,
) -> DiagnosisReport:
    """Run full Spark-X2.6 inference (live local endpoint or deterministic fallback) + Fail-Closed Gate."""
    cfg = config or SparkEndpointConfig.from_env()
    prompt = build_spark_prompt(audit)
    t0 = time.perf_counter()

    if simulate_hallucination:
        raw_json = adversarial_hallucinated_response(audit)
        mode = "adversarial_hallucination_test"
    elif try_live_endpoint:
        try:
            raw_json = call_spark_openai_endpoint(prompt, cfg)
            mode = "spark_local_endpoint"
        except (urllib.error.URLError, TimeoutError, ValueError, KeyError, json.JSONDecodeError):
            raw_json = deterministic_diagnostic_engine(audit)
            mode = "offline_diagnostic_engine"
    else:
        raw_json = deterministic_diagnostic_engine(audit)
        mode = "offline_diagnostic_engine"

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return verify_spark_response(
        audit,
        raw_json,
        scenario_label=scenario_label,
        execution_mode=mode,
        endpoint_meta=cfg.to_public_dict(),
        prompt_used=prompt,
        latency_ms=elapsed_ms,
    )
