# ThermoGap-Local · Edge Hardware Thermal Gap & Anomaly Verifier (Spark-X2.6 × SkillHub)

> **HER Hack-Astron #9 | Spark × SkillHub Hardware Challenge**  
> **Track**: `Sensors and instruments` + `On-device deployment`  
> **License**: Apache-2.0 · **100% Local & Offline-Capable** · **Zero Camera / Zero Face Exposure**

---

## 1. What Problem Does ThermoGap-Local Solve?

A hardware temperature sensor goes silent for 10 minutes (`600s`). When telemetry returns, the reading is lower than before. An operator or student looking at the dashboard asks:

> *"Did the device actually cool down steadily, or did the sensor collector stop reporting during an unobserved interval?"*

Naive charts draw a smooth straight line across missing timestamps, and unconstrained small LLMs frequently hallucinate intermediate temperatures or misquote raw rows. **ThermoGap-Local** solves this end-to-end on real local PC hardware (**NVIDIA GeForce RTX 3070 Laptop GPU + AMD Ryzen 7 5800H + System RAM**) with a **four-layer verifiable architecture**:

1. **Physical Hardware Layer (`sensors.py`)**: Captures real local GPU die temperature, power draw, utilization, VRAM, clocks, and P-state via `nvidia-smi`, plus OS-native host RAM (`GlobalMemoryStatusEx` / `/proc/meminfo`) and CPU/power telemetry (`Win32_Processor` / `Win32_Battery`). Includes a strict privacy sanitization guard and an 8-scenario offline replay suite so reviewers without an NVIDIA GPU can reproduce every case.
2. **SkillHub Skill Layer (`skills/thermogap-audit/SKILL.md` + `skillhub_runner.py`)**: Standard SkillHub `v0.2.28+` (`v0.2.31` verified) package with SHA-256 manifest checksum verification. Runs deterministic preflight auditing before LLM inference: unit normalization (`F`/`K` -> `C`), monotonic clock rollback detection, `TS_GAP` missing-data segmentation (`dt > 2.5x cadence`), flatline freeze detection, and thermal/VRAM threshold alerts.
3. **Local Spark-X2.6 Inference Layer (`spark_engine.py`)**: OpenAI-compatible client targeting local `XHToken/Spark-X2.6-4B-GGUF` (`Q4_K_M`, HF revision `d9c78aae9075d7ac7d638b4e75e64e35022c7bb4`, base `XHToken/Spark-X2.6-4B` revision `12ccdad6047e5a42fc84915b73ec854b50b6cba5`) via `llama-server`, `Ollama`, or `vLLM` (`temperature = 0.0`, `seed = 42`, `response_format = json_object`), paired with a clearly labeled deterministic offline diagnostic fallback engine for zero-weight CI/reviewer reproduction.
4. **Fail-Closed Provenance Gate & Offline Web Console (`server.py` + `static/index.html`)**: Independently verifies every `cited_rows` entry against the raw SHA-256 hardware ledger (`<= 0.05 C` tolerance), verifies `gap_acknowledged`, blocks clock rollbacks (`HOLD_FOR_HUMAN_REVIEW`), computes a transparent 0–100 Hardware Health Score, and exports sanitized Markdown receipts.

---

## 2. Quick Start (One-Click Local Run)

### Prerequisites

- Python `3.11+` (`3.12.10` tested)
- Optional: NVIDIA GPU with `nvidia-smi` for live GPU telemetry (automatically falls back to host sensors + 8 offline replay scenarios if no NVIDIA GPU is attached)
- Optional: Local `llama-server` / `Ollama` serving `XHToken/Spark-X2.6-4B-GGUF` (`Spark-X2.6-4B-Q4_K_M.gguf`) on `http://127.0.0.1:8080/v1/chat/completions`

### Install Dependencies & Editable Package

```bash
pip install -r requirements.txt
pip install --no-build-isolation --no-deps -e .
```

> Tip: You can also invoke `python run_thermogap.py ...` directly from `project/` without installing the package.

### Run Automated Test Suite

```bash
pytest -v
```

### Capture Real Local Hardware Telemetry (with Physical Pause Gap)

```bash
python -m thermogap_local.cli capture --count 14 --interval 0.8 --pause-after 7 --pause-sec 6.5
```

### Run CLI SkillHub + Spark-X2.6 Audit

```bash
# Against local Spark-X2.6-4B endpoint (llama.cpp / Ollama / vLLM):
python -m thermogap_local.cli audit --scenario rtx3070_gap_cooling --spark-endpoint http://127.0.0.1:8080/v1/chat/completions --model Spark-X2.6-4B

# Offline reproducible dry-run (no external API key or GPU required):
python -m thermogap_local.cli audit --scenario rtx3070_gap_cooling --out-md audit_receipt.md
```

### Launch Offline Web Console

```bash
python -m thermogap_local.cli serve --host 127.0.0.1 --port 8765
```

Open `http://127.0.0.1:8765` in any browser. Zero external CDN assets are loaded, so the entire console operates cleanly in air-gapped offline mode.

---

## 3. Repository Layout

```text
project/
├── pyproject.toml
├── requirements.txt
├── run_thermogap.py                  # Zero-install convenience launcher
├── README.md
├── skills/
│   └── thermogap-audit/
│       ├── SKILL.md                  # Standard SkillHub skill package definition
│       └── skill.manifest.json       # SHA-256 checksum manifest
├── data/
│   ├── live_rtx3070_telemetry.jsonl  # Real sanitized RTX 3070 + CPU/RAM capture
│   └── replay_scenarios.json         # N=8 reproducible hardware benchmark suite
├── src/
│   └── thermogap_local/
│       ├── sensors.py                # Real nvidia-smi / OS memory / CPU collector + privacy guard
│       ├── skillhub_runner.py        # SKILL.md parser, SHA-256 verifier & deterministic preflight
│       ├── spark_engine.py           # Spark-X2.6 OpenAI-compat client + Fail-Closed Gate + Scorer
│       ├── server.py                 # FastAPI backend & Markdown receipt exporter
│       ├── cli.py                    # One-click CLI (capture / audit / serve)
│       └── static/index.html         # 100% offline SVG telemetry & verification console
└── tests/
    ├── test_sensors.py
    ├── test_skillhub_runner.py
    ├── test_spark_engine.py
    └── test_web_api.py
```

---

## 4. Known Limitations & Human Review Boundaries

- **Clock Rollbacks (`CLOCK_ANOMALY`)**: When a host RTC resets or NTP steps backward, `ThermoGap-Local` intentionally refuses automated approval (`HOLD_FOR_HUMAN_REVIEW`) so a human operator inspects OS boot and collector logs.
- **Frozen ADC Register vs. Thermal Equilibrium (`SENSOR_FLATLINE_SUSPECT`)**: Continuous timestamps with zero thermal/power variance across `>= 6` samples cannot be proven healthy by a single sensor alone; a secondary diode check or controlled load pulse is required.
- **Safety Scope**: Designed for edge workstation diagnostics and lab instrumentation; not a certified medical or industrial safety PLC controller.
