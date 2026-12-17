"""Unit tests for real hardware telemetry capture, sanitization guard, JSONL/CSV/replay loaders."""

from __future__ import annotations

import json
from pathlib import Path
import re

from thermogap_local.sensors import (
    TelemetrySample,
    capture_live_sample,
    load_jsonl_trace,
    load_replay_scenarios,
    parse_csv_trace,
    probe_nvidia_gpu,
    probe_system_memory,
    sanitize_record,
    sanitize_text,
    save_jsonl_trace,
    scenario_to_samples,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
LIVE_JSONL = PROJECT_ROOT / "data" / "live_rtx3070_telemetry.jsonl"
REPLAY_JSON = PROJECT_ROOT / "data" / "replay_scenarios.json"


def test_sanitize_text_strips_user_paths_ips_and_tokens() -> None:
    dirty = (
        r"Error at C:\Users\alice_secret\proj /home/bob/data "
        "host 192.168.1.42 token sk-1234567890abcdef hf_abcdef123456"
    )
    cleaned = sanitize_text(dirty)
    assert "alice_secret" not in cleaned
    assert "bob" not in cleaned
    assert "192.168.1.42" not in cleaned
    assert "sk-1234567890abcdef" not in cleaned
    assert "hf_abcdef123456" not in cleaned
    assert cleaned.count("[REDACTED]") >= 5


def test_sanitize_record_recursive() -> None:
    rec = {"nested": {"path": r"C:\Users\private_user\file.txt"}, "items": ["10.0.0.5", "ok"]}
    out = sanitize_record(rec)
    assert out["nested"]["path"] == "[REDACTED]\\file.txt" or "private_user" not in out["nested"]["path"]
    assert "10.0.0.5" not in out["items"][0]
    assert out["items"][1] == "ok"


def test_live_jsonl_trace_exists_and_is_sanitized() -> None:
    assert LIVE_JSONL.exists(), "Captured real RTX 3070 JSONL sample must exist"
    raw = LIVE_JSONL.read_text(encoding="utf-8")
    assert not re.search(r"[A-Za-z]:\\Users\\", raw)
    assert "/home/" not in raw
    assert not re.search(r"\b(?:\d{1,3}\.){3}\d{1,3}\b", raw)
    samples, digest = load_jsonl_trace(LIVE_JSONL)
    assert len(samples) >= 10
    assert len(digest) == 64
    assert all(s.value_celsius > 10.0 for s in samples)
    # Verify real collector pause gap exists between consecutive samples
    deltas = [b.timestamp_sec - a.timestamp_sec for a, b in zip(samples, samples[1:])]
    assert max(deltas) >= 5.0


def test_replay_scenarios_complete_and_valid() -> None:
    scenarios = load_replay_scenarios(REPLAY_JSON)
    assert len(scenarios) == 8
    ids = {s["id"] for s in scenarios}
    assert {"rtx3070_gap_cooling", "rtx3070_continuous_cooling", "clock_rollback_anomaly", "mixed_units_f_k_c"} <= ids
    for sc in scenarios:
        samples, sha = scenario_to_samples(sc)
        assert len(samples) >= 4
        assert len(sha) == 64


def test_parse_csv_and_save_jsonl_roundtrip(tmp_path: Path) -> None:
    csv_text = (
        "timestamp_sec,temperature,unit,source\n"
        "0,131.0,F,probe_a\n"
        "60,328.15,K,probe_a\n"
        "720,52.0,C,probe_a\n"
    )
    samples, sha = parse_csv_trace(csv_text)
    assert len(samples) == 3
    assert len(sha) == 64
    out_file = tmp_path / "trace.jsonl"
    saved_sha = save_jsonl_trace(samples, out_file)
    loaded, loaded_sha = load_jsonl_trace(out_file)
    assert saved_sha == loaded_sha
    assert len(loaded) == 3
    assert loaded[0].raw_unit == "F"


def test_system_memory_and_live_capture_work() -> None:
    mem = probe_system_memory()
    assert mem["ram_total_gb"] is None or mem["ram_total_gb"] > 0
    sample = capture_live_sample(1, 0.0, include_cpu_cim=False)
    assert isinstance(sample, TelemetrySample)
    assert sample.value_celsius > 0
    gpu = probe_nvidia_gpu()
    if gpu is not None:
        assert gpu["gpu_temp_c"] > 0
        assert "RTX" in gpu["gpu_name"] or len(gpu["gpu_name"]) > 0
