"""End-to-end FastAPI Web Console API tests."""

from __future__ import annotations

from fastapi.testclient import TestClient

from thermogap_local.server import create_app


def test_web_console_end_to_end_routes() -> None:
    client = TestClient(create_app())

    r_html = client.get("/")
    assert r_html.status_code == 200
    assert "ThermoGap-Local" in r_html.text

    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    h = r_health.json()
    assert h["status"] == "ok"
    assert h["skill_verified"] is True
    assert h["offline_ready"] is True

    r_skill = client.get("/api/skill/manifest")
    assert r_skill.status_code == 200
    assert r_skill.json()["name"] == "thermogap-audit"

    r_live = client.get("/api/telemetry/live?probe_now=false")
    assert r_live.status_code == 200
    live = r_live.json()
    assert "latest" in live
    assert live["latest"]["value_celsius"] > 0

    r_sc = client.get("/api/telemetry/scenarios")
    assert r_sc.status_code == 200
    assert len(r_sc.json()["scenarios"]) == 8

    r_diag = client.post(
        "/api/diagnose",
        json={"source": "replay", "scenario_id": "rtx3070_gap_cooling", "simulate_hallucination": False},
    )
    assert r_diag.status_code == 200
    diag = r_diag.json()
    assert diag["fail_closed_gate"] == "PASS"
    assert diag["audit"]["deterministic_class"] == "GAP_WITH_POST_DROP"

    r_adv = client.post(
        "/api/diagnose",
        json={"source": "replay", "scenario_id": "rtx3070_gap_cooling", "simulate_hallucination": True},
    )
    assert r_adv.status_code == 200
    assert r_adv.json()["fail_closed_gate"] == "HOLD_FOR_HUMAN_REVIEW"

    r_md = client.get("/api/export/markdown?scenario_id=rtx3070_gap_cooling")
    assert r_md.status_code == 200
    assert chr(36) not in r_md.text
    assert "ThermoGap-Local Hardware Audit Receipt" in r_md.text
