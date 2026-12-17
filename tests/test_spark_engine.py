"""Unit tests for Spark-X2.6 OpenAI-compatible client, Fail-Closed Provenance Gate, and Health Scorer."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from thermogap_local.sensors import load_replay_scenarios, scenario_to_samples
from thermogap_local.skillhub_runner import load_skillhub_skill, run_skillhub_preflight
from thermogap_local.spark_engine import (
    SparkEndpointConfig,
    run_spark_diagnosis,
    verify_spark_response,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SKILL_DIR = PROJECT_ROOT / "skills" / "thermogap-audit"
REPLAY_JSON = PROJECT_ROOT / "data" / "replay_scenarios.json"


def _load_audit(scenario_id: str):
    skill = load_skillhub_skill(SKILL_DIR)
    scenarios = {s["id"]: s for s in load_replay_scenarios(REPLAY_JSON)}
    sc = scenarios[scenario_id]
    samples, sha = scenario_to_samples(sc)
    return run_skillhub_preflight(samples, sha, skill, expected_cadence_sec=sc["expected_cadence_sec"])


def test_fail_closed_gate_passes_valid_gap_diagnosis() -> None:
    audit = _load_audit("rtx3070_gap_cooling")
    rep = run_spark_diagnosis(audit, scenario_label="RTX 3070 Gap Test")
    assert rep.fail_closed_gate == "PASS"
    assert rep.cited_rows_verified is True
    assert rep.gap_preserved is True
    assert rep.clock_integrity_ok is True
    assert rep.spark_raw_json["gap_acknowledged"] is True
    assert 60 <= rep.health.score <= 95


def test_fail_closed_gate_blocks_hallucinated_gap_row() -> None:
    audit = _load_audit("rtx3070_gap_cooling")
    rep = run_spark_diagnosis(audit, scenario_label="Adversarial Block", simulate_hallucination=True)
    assert rep.fail_closed_gate == "HOLD_FOR_HUMAN_REVIEW"
    assert rep.cited_rows_verified is False
    assert rep.gap_preserved is False
    assert rep.health.grade == "HOLD_REVIEW"
    assert any("Hallucinated" in r for r in rep.gate_reasons)
    assert any("gap_acknowledged=false" in r for r in rep.gate_reasons)


def test_fail_closed_gate_halts_on_clock_rollback() -> None:
    audit = _load_audit("clock_rollback_anomaly")
    rep = run_spark_diagnosis(audit, scenario_label="Clock Rollback")
    assert rep.fail_closed_gate == "HOLD_FOR_HUMAN_REVIEW"
    assert rep.clock_integrity_ok is False
    assert any("rollback" in r.lower() for r in rep.gate_reasons)


def test_openai_compatible_local_spark_http_integration() -> None:
    audit = _load_audit("classroom_10min_gap")

    class MockSparkHandler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            req_body = json.loads(self.rfile.read(length).decode("utf-8"))
            assert req_body["model"] == "Spark-X2.6-4B"
            assert req_body["temperature"] == 0.0
            payload = {
                "verdict": "GAP_WITH_POST_DROP",
                "summary": "600s sensor outage between row #3 and #4.",
                "explanation": "Row #3 recorded 24.3 C and row #4 resumed at 21.6 C after a 600s silent interval.",
                "recommendations": ["Inspect USB SHT40 probe cabling."],
                "cited_rows": [
                    {"row_id": 3, "temp_c": 24.3},
                    {"row_id": 4, "temp_c": 21.6},
                ],
                "gap_acknowledged": True,
                "requires_human_review": True,
                "confidence": 0.96,
            }
            resp = {
                "id": "chatcmpl-spark-local-test",
                "choices": [{"message": {"role": "assistant", "content": json.dumps(payload)}}],
            }
            encoded = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def log_message(self, format: str, *args) -> None:  # noqa: A002
            return

    server = HTTPServer(("127.0.0.1", 0), MockSparkHandler)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        cfg = SparkEndpointConfig(endpoint_url=f"http://127.0.0.1:{port}/v1/chat/completions")
        rep = run_spark_diagnosis(audit, config=cfg, try_live_endpoint=True)
        assert rep.execution_mode == "spark_local_endpoint"
        assert rep.fail_closed_gate == "PASS"
        assert rep.cited_rows_verified is True
        assert rep.gap_preserved is True
    finally:
        server.shutdown()
        server.server_close()


def test_verify_catches_temperature_misquote() -> None:
    audit = _load_audit("steady_idle_healthy")
    bad_json = {
        "verdict": "CONTINUOUS_STABLE",
        "cited_rows": [{"row_id": 1, "temp_c": 41.0}],  # actual is 53.0 C
        "gap_acknowledged": False,
    }
    rep = verify_spark_response(
        audit,
        bad_json,
        scenario_label="Misquote",
        execution_mode="offline_diagnostic_engine",
        endpoint_meta={},
        prompt_used="",
        latency_ms=1.0,
    )
    assert rep.fail_closed_gate == "HOLD_FOR_HUMAN_REVIEW"
    assert rep.cited_rows_verified is False
    assert any("Citation mismatch" in r for r in rep.gate_reasons)
