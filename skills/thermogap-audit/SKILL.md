---
name: thermogap-audit
description: Deterministic preflight audit and provenance verification skill for physical hardware thermal and sensor telemetry logs. Use before invoking a local Spark-X2.6 model to distinguish genuine cooling or thermal throttling from silent sensor dropouts, clock rollbacks, or stuck ADC readings.
version: 1.0.0
license: Apache-2.0
metadata:
  short-description: Audit physical sensor gaps, normalize units, and verify Spark-X2.6 citations fail-closed.
  overview: |
    # ThermoGap Audit (SkillHub Hardware Telemetry Skill)

    Designed for HER Hack-Astron #9 (Spark x SkillHub Hardware Challenge).
    This skill enforces deterministic telemetry hygiene prior to local Spark-X2.6-4B inference
    and applies a fail-closed provenance gate after inference so edge operators never mistake
    a silent sensor outage for genuine cooling.
  skillhub_cli_min_version: "0.2.28"
  skillhub_registry: "https://skill.xfyun.cn"
  compatible_models:
    - "XHToken/Spark-X2.6-4B"
    - "XHToken/Spark-X2.6-4B-GGUF"
    - "XHToken/Spark-X2.6-1.7B-GGUF"
---

# ThermoGap Audit Skill Instructions

## Objective

Given a physical hardware telemetry ledger (NVIDIA GPU thermal/power/VRAM stream, Windows CPU/RAM sensor stream, or external USB/CSV temperature log), guide the agent to:

1. **Sanitize & Hash Input**: Verify zero PII/credentials in telemetry payloads and compute a deterministic SHA-256 provenance digest of the canonical sensor ledger.
2. **Normalize Units**: Convert any Fahrenheit (`F`) or Kelvin (`K`) readings to Celsius (`C`) and record the exact conversion count.
3. **Validate Monotonic Time**: Detect backward clock jumps (`dt < 0`, e.g. RTC reset or NTP step) and flag `CLOCK_ANOMALY`.
4. **Segment Physical Dropout Gaps (`TS_GAP`)**: Flag any interval where `dt > expected_cadence_sec * gap_multiplier` (default `2.5x`). Never linearly interpolate across a `TS_GAP`.
5. **Detect Flatline Freeze & Thermal Anomalies**:
   - Flag `SENSOR_FLATLINE_SUSPECT` when at least 6 consecutive samples report identical temperature and power draw with zero variance.
   - Flag `THERMAL_WARNING` when GPU die temperature reaches `>= 80.0 C` and `THERMAL_CRITICAL` at `>= 88.0 C`.
   - Flag `VRAM_PRESSURE` when GPU memory utilization exceeds `90%`.
6. **Hand Off Structured Evidence to Local Spark-X2.6**: Pass compact verified rows + gap descriptors to local `Spark-X2.6-4B` (`temperature = 0.0`, `seed = 42`, JSON output) to produce an operator-friendly diagnosis citing exact `row_id` and `temp_c`.
7. **Apply Fail-Closed Provenance Gate**:
   - Verify every `cited_rows` entry exists in the raw ledger and matches recorded temperature within `0.05 C`.
   - Verify `gap_acknowledged == true` whenever one or more `TS_GAP` intervals exist.
   - Escalate to `HOLD_FOR_HUMAN_REVIEW` if any citation fails, any gap is glossed over, or a clock rollback occurred.
