"""Unit tests for SkillHub SKILL.md manifest verification and deterministic preflight audit."""

from __future__ import annotations

from pathlib import Path
import pytest

from thermogap_local.sensors import load_jsonl_trace, load_replay_scenarios, scenario_to_samples
from thermogap_local.skillhub_runner import (
    load_skillhub_skill,
    normalize_to_celsius,
    run_skillhub_preflight,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SKILL_DIR = PROJECT_ROOT / "skills" / "thermogap-audit"
REPLAY_JSON = PROJECT_ROOT / "data" / "replay_scenarios.json"
LIVE_JSONL = PROJECT_ROOT / "data" / "live_rtx3070_telemetry.jsonl"


def test_skillhub_manifest_sha256_verified() -> None:
    skill = load_skillhub_skill(SKILL_DIR)
    assert skill.name == "thermogap-audit"
    assert skill.version == "1.0.0"
    assert skill.registry == "https://skill.xfyun.cn"
    assert skill.manifest_verified is True
    assert skill.skill_sha256 == skill.manifest_expected_sha256
    assert "XHToken/Spark-X2.6-4B-GGUF" in skill.compatible_models


def test_normalize_to_celsius_units() -> None:
    assert normalize_to_celsius(54.0, "C") == (54.0, False)
    assert normalize_to_celsius(131.0, "F") == (55.0, True)
    assert normalize_to_celsius(328.15, "K") == (55.0, True)
    with pytest.raises(ValueError):
        normalize_to_celsius(50.0, "Rankine")


def test_preflight_detects_gap_with_post_drop() -> None:
    skill = load_skillhub_skill(SKILL_DIR)
    scenarios = {s["id"]: s for s in load_replay_scenarios(REPLAY_JSON)}
    samples, sha = scenario_to_samples(scenarios["rtx3070_gap_cooling"])
    audit = run_skillhub_preflight(samples, sha, skill, expected_cadence_sec=60.0)
    assert audit.deterministic_class == "GAP_WITH_POST_DROP"
    assert len(audit.gaps) == 1
    assert audit.gaps[0].duration_sec == 600.0
    assert audit.gaps[0].after_row == 4
    assert audit.gaps[0].resume_row == 5
    assert audit.gaps[0].delta_celsius == -14.0


def test_preflight_detects_continuous_cooling_zero_gaps() -> None:
    skill = load_skillhub_skill(SKILL_DIR)
    scenarios = {s["id"]: s for s in load_replay_scenarios(REPLAY_JSON)}
    samples, sha = scenario_to_samples(scenarios["rtx3070_continuous_cooling"])
    audit = run_skillhub_preflight(samples, sha, skill, expected_cadence_sec=60.0)
    assert audit.deterministic_class == "CONTINUOUS_COOLING"
    assert len(audit.gaps) == 0
    assert audit.net_delta_celsius == -17.0


def test_preflight_detects_clock_rollback_flatline_units_and_thermal_critical() -> None:
    skill = load_skillhub_skill(SKILL_DIR)
    scenarios = {s["id"]: s for s in load_replay_scenarios(REPLAY_JSON)}

    s_rb, sha_rb = scenario_to_samples(scenarios["clock_rollback_anomaly"])
    a_rb = run_skillhub_preflight(s_rb, sha_rb, skill, expected_cadence_sec=60.0)
    assert a_rb.deterministic_class == "CLOCK_ANOMALY"
    assert a_rb.clock_rollbacks == [4]

    s_fl, sha_fl = scenario_to_samples(scenarios["flatline_stuck_adc"])
    a_fl = run_skillhub_preflight(s_fl, sha_fl, skill, expected_cadence_sec=60.0)
    assert a_fl.deterministic_class == "SENSOR_FLATLINE_SUSPECT"
    assert len(a_fl.flatline_runs) == 1

    s_mu, sha_mu = scenario_to_samples(scenarios["mixed_units_f_k_c"])
    a_mu = run_skillhub_preflight(s_mu, sha_mu, skill, expected_cadence_sec=60.0)
    assert a_mu.unit_conversions == 3
    assert a_mu.min_celsius == 55.0

    s_th, sha_th = scenario_to_samples(scenarios["thermal_throttle_spike"])
    a_th = run_skillhub_preflight(s_th, sha_th, skill, expected_cadence_sec=60.0)
    assert a_th.deterministic_class == "THERMAL_THROTTLE_RISK"
    codes = {flag.code for flag in a_th.anomalies}
    assert "THERMAL_CRITICAL" in codes
    assert "VRAM_PRESSURE" in codes


def test_preflight_on_real_captured_rtx3070_jsonl() -> None:
    skill = load_skillhub_skill(SKILL_DIR)
    samples, sha = load_jsonl_trace(LIVE_JSONL)
    audit = run_skillhub_preflight(samples, sha, skill, expected_cadence_sec=2.0)
    assert len(audit.gaps) >= 1
    assert audit.deterministic_class in ("SENSOR_DROPOUT_GAP", "GAP_WITH_POST_DROP")
