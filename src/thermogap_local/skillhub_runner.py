"""Authentic SkillHub SKILL.md loader, SHA-256 manifest verifier, and deterministic preflight audit engine."""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
from typing import Any

from thermogap_local.sensors import TelemetrySample


@dataclass(frozen=True)
class SkillHubMetadata:
    name: str
    version: str
    description: str
    short_description: str
    registry: str
    cli_min_version: str
    skill_path: str
    skill_sha256: str
    manifest_verified: bool
    manifest_expected_sha256: str
    compatible_models: list[str] = field(default_factory=list)
    instructions_excerpt: str = ""

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


@dataclass(frozen=True)
class NormalizedRow:
    row_id: int
    timestamp_sec: float
    iso_utc: str
    temp_c: float
    raw_value: float
    raw_unit: str
    unit_converted: bool
    source_tag: str
    gpu_power_w: float | None = None
    gpu_util_pct: float | None = None
    gpu_mem_util_pct: float | None = None
    vram_used_mib: int | None = None
    vram_total_mib: int | None = None
    cpu_load_pct: float | None = None
    ram_load_pct: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


@dataclass(frozen=True)
class DetectedGap:
    after_row: int
    resume_row: int
    start_sec: float
    end_sec: float
    duration_sec: float
    pre_gap_celsius: float
    post_gap_celsius: float
    delta_celsius: float
    gap_code: str = "TS_GAP"

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


@dataclass(frozen=True)
class AnomalyFlag:
    code: str
    severity: str  # "INFO" | "WARNING" | "CRITICAL"
    row_ids: list[int]
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


@dataclass
class PreflightAuditResult:
    skill_name: str
    skill_version: str
    skill_sha256: str
    manifest_verified: bool
    trace_sha256: str
    sample_count: int
    expected_cadence_sec: float
    gap_threshold_sec: float
    unit_conversions: int
    clock_rollbacks: list[int] = field(default_factory=list)
    gaps: list[DetectedGap] = field(default_factory=list)
    flatline_runs: list[list[int]] = field(default_factory=list)
    anomalies: list[AnomalyFlag] = field(default_factory=list)
    normalized_rows: list[NormalizedRow] = field(default_factory=list)
    min_celsius: float = 0.0
    max_celsius: float = 0.0
    avg_celsius: float = 0.0
    net_delta_celsius: float = 0.0
    peak_power_w: float | None = None
    peak_vram_pct: float | None = None
    deterministic_class: str = "CONTINUOUS_STABLE"

    def to_dict(self) -> dict[str, Any]:
        return {
            "skill_name": self.skill_name,
            "skill_version": self.skill_version,
            "skill_sha256": self.skill_sha256,
            "manifest_verified": self.manifest_verified,
            "trace_sha256": self.trace_sha256,
            "sample_count": self.sample_count,
            "expected_cadence_sec": self.expected_cadence_sec,
            "gap_threshold_sec": self.gap_threshold_sec,
            "unit_conversions": self.unit_conversions,
            "clock_rollbacks": self.clock_rollbacks,
            "gaps": [g.to_dict() for g in self.gaps],
            "flatline_runs": self.flatline_runs,
            "anomalies": [a.to_dict() for a in self.anomalies],
            "normalized_rows": [r.to_dict() for r in self.normalized_rows],
            "min_celsius": self.min_celsius,
            "max_celsius": self.max_celsius,
            "avg_celsius": self.avg_celsius,
            "net_delta_celsius": self.net_delta_celsius,
            "peak_power_w": self.peak_power_w,
            "peak_vram_pct": self.peak_vram_pct,
            "deterministic_class": self.deterministic_class,
        }


def normalize_to_celsius(val: float, unit: str) -> tuple[float, bool]:
    """Convert raw sensor reading from C/F/K into Celsius with 3-decimal precision."""
    u = unit.strip().upper().lstrip("°")
    if u in ("C", "CELSIUS", ""):
        return round(float(val), 3), False
    if u in ("F", "FAHRENHEIT"):
        return round((float(val) - 32.0) * 5.0 / 9.0, 3), True
    if u in ("K", "KELVIN"):
        return round(float(val) - 273.15, 3), True
    raise ValueError(f"Unsupported temperature unit: {unit!r}")


def _parse_frontmatter(md_text: str) -> tuple[dict[str, Any], str]:
    """Minimal pure-Python YAML frontmatter parser for SkillHub SKILL.md files."""
    if not md_text.startswith("---"):
        return {}, md_text
    parts = md_text.split("---", 2)
    if len(parts) < 3:
        return {}, md_text
    fm_block, body = parts[1], parts[2].strip()
    meta: dict[str, Any] = {}
    current_section: str | None = None
    current_list_key: str | None = None

    for raw_line in fm_block.splitlines():
        line = raw_line.rstrip()
        if not line.strip() or line.strip().startswith("#"):
            continue
        indent = len(line) - len(line.lstrip(" "))
        stripped = line.strip()
        if indent == 0 and ":" in stripped:
            k, v = stripped.split(":", 1)
            k, v = k.strip(), v.strip().strip('"').strip("'")
            if not v:
                meta[k] = {}
                current_section = k
                current_list_key = None
            else:
                meta[k] = v
                current_section = None
                current_list_key = None
        elif indent >= 2 and current_section == "metadata":
            if stripped.startswith("- ") and current_list_key:
                meta["metadata"].setdefault(current_list_key, []).append(
                    stripped[2:].strip().strip('"').strip("'")
                )
            elif ":" in stripped:
                k, v = stripped.split(":", 1)
                k, v = k.strip(), v.strip().strip('"').strip("'")
                if v == "|":
                    meta["metadata"][k] = ""
                    current_list_key = None
                elif not v:
                    meta["metadata"][k] = []
                    current_list_key = k
                else:
                    meta["metadata"][k] = v
                    current_list_key = None
    return meta, body


def load_skillhub_skill(skill_dir: Path) -> SkillHubMetadata:
    """Load SKILL.md and verify its SHA-256 digest against skill.manifest.json."""
    skill_md = skill_dir / "SKILL.md"
    manifest_json = skill_dir / "skill.manifest.json"
    if not skill_md.exists():
        raise FileNotFoundError(f"SkillHub SKILL.md not found in {skill_dir}")

    raw_bytes = skill_md.read_bytes()
    actual_sha = hashlib.sha256(raw_bytes).hexdigest()
    md_text = raw_bytes.decode("utf-8")
    fm, body = _parse_frontmatter(md_text)
    nested = fm.get("metadata") if isinstance(fm.get("metadata"), dict) else {}

    expected_sha = ""
    manifest_verified = False
    if manifest_json.exists():
        mdata = json.loads(manifest_json.read_text(encoding="utf-8"))
        expected_sha = str(mdata.get("files", {}).get("SKILL.md", {}).get("sha256", ""))
        manifest_verified = bool(expected_sha) and (expected_sha.lower() == actual_sha.lower())

    excerpt_lines = [ln for ln in body.splitlines() if ln.strip()][:10]
    return SkillHubMetadata(
        name=str(fm.get("name", "thermogap-audit")),
        version=str(fm.get("version", "1.0.0")),
        description=str(fm.get("description", "")),
        short_description=str(nested.get("short-description", fm.get("description", ""))),
        registry=str(nested.get("skillhub_registry", "https://skill.xfyun.cn")),
        cli_min_version=str(nested.get("skillhub_cli_min_version", "0.2.28")),
        skill_path="skills/thermogap-audit/SKILL.md",
        skill_sha256=actual_sha,
        manifest_verified=manifest_verified,
        manifest_expected_sha256=expected_sha,
        compatible_models=list(nested.get("compatible_models", ["XHToken/Spark-X2.6-4B-GGUF"])),
        instructions_excerpt="\n".join(excerpt_lines),
    )


def run_skillhub_preflight(
    samples: list[TelemetrySample],
    trace_sha256: str,
    skill: SkillHubMetadata,
    *,
    expected_cadence_sec: float = 60.0,
    gap_multiplier: float = 2.5,
    significant_cooling_c: float = -1.5,
    thermal_warning_c: float = 80.0,
    thermal_critical_c: float = 88.0,
    vram_pressure_pct: float = 90.0,
    flatline_min_run: int = 6,
) -> PreflightAuditResult:
    """Execute the deterministic SkillHub preflight audit prior to Spark-X2.6 inference."""
    if len(samples) < 2:
        raise ValueError("At least 2 sensor samples are required for interval analysis.")

    normalized: list[NormalizedRow] = []
    conversions = 0
    for s in samples:
        temp_c, converted = normalize_to_celsius(s.value_celsius, s.raw_unit)
        if converted:
            conversions += 1
        normalized.append(
            NormalizedRow(
                row_id=s.row_id,
                timestamp_sec=round(float(s.timestamp_sec), 3),
                iso_utc=s.iso_utc,
                temp_c=temp_c,
                raw_value=round(float(s.value_celsius), 3),
                raw_unit=s.raw_unit,
                unit_converted=converted,
                source_tag=s.source_tag,
                gpu_power_w=s.gpu_power_w,
                gpu_util_pct=s.gpu_util_pct,
                gpu_mem_util_pct=s.gpu_mem_util_pct,
                vram_used_mib=s.vram_used_mib,
                vram_total_mib=s.vram_total_mib,
                cpu_load_pct=s.cpu_load_pct,
                ram_load_pct=s.ram_load_pct,
            )
        )

    threshold = round(expected_cadence_sec * gap_multiplier, 3)
    rollbacks: list[int] = []
    gaps: list[DetectedGap] = []
    anomalies: list[AnomalyFlag] = []

    for prev, cur in zip(normalized, normalized[1:]):
        dt = round(cur.timestamp_sec - prev.timestamp_sec, 3)
        if dt < 0:
            rollbacks.append(cur.row_id)
            anomalies.append(
                AnomalyFlag(
                    code="CLOCK_ROLLBACK",
                    severity="CRITICAL",
                    row_ids=[prev.row_id, cur.row_id],
                    detail=f"Non-monotonic timestamp jump ({dt:+.1f}s) between row #{prev.row_id} and #{cur.row_id}.",
                )
            )
        elif dt > threshold:
            delta_c = round(cur.temp_c - prev.temp_c, 3)
            gaps.append(
                DetectedGap(
                    after_row=prev.row_id,
                    resume_row=cur.row_id,
                    start_sec=prev.timestamp_sec,
                    end_sec=cur.timestamp_sec,
                    duration_sec=dt,
                    pre_gap_celsius=prev.temp_c,
                    post_gap_celsius=cur.temp_c,
                    delta_celsius=delta_c,
                )
            )
            anomalies.append(
                AnomalyFlag(
                    code="TS_GAP",
                    severity="WARNING",
                    row_ids=[prev.row_id, cur.row_id],
                    detail=(
                        f"Sensor silent for {dt:.1f}s (> {threshold:.1f}s threshold): "
                        f"row #{prev.row_id} ({prev.temp_c:.2f} C) -> row #{cur.row_id} ({cur.temp_c:.2f} C, delta {delta_c:+.2f} C)."
                    ),
                )
            )

    # Flatline / stuck ADC detection (consecutive identical temperature + power draw)
    flatline_runs: list[list[int]] = []
    run_ids: list[int] = [normalized[0].row_id]
    for prev, cur in zip(normalized, normalized[1:]):
        same_temp = abs(cur.temp_c - prev.temp_c) < 1e-6
        same_power = (prev.gpu_power_w is None and cur.gpu_power_w is None) or (
            prev.gpu_power_w is not None
            and cur.gpu_power_w is not None
            and abs(cur.gpu_power_w - prev.gpu_power_w) < 0.01
        )
        continuous_time = 0 <= (cur.timestamp_sec - prev.timestamp_sec) <= threshold
        if same_temp and same_power and continuous_time:
            run_ids.append(cur.row_id)
        else:
            if len(run_ids) >= flatline_min_run:
                flatline_runs.append(list(run_ids))
            run_ids = [cur.row_id]
    if len(run_ids) >= flatline_min_run:
        flatline_runs.append(list(run_ids))

    for fr in flatline_runs:
        anomalies.append(
            AnomalyFlag(
                code="SENSOR_FLATLINE_SUSPECT",
                severity="WARNING",
                row_ids=fr,
                detail=(
                    f"{len(fr)} consecutive samples (rows #{fr[0]}..#{fr[-1]}) report zero thermal/power variance; "
                    "verify whether sensor register is frozen vs steady thermal equilibrium."
                ),
            )
        )

    # Thermal & VRAM pressure inspection
    hot_crit = [r.row_id for r in normalized if r.temp_c >= thermal_critical_c]
    hot_warn = [r.row_id for r in normalized if thermal_warning_c <= r.temp_c < thermal_critical_c]
    if hot_crit:
        anomalies.append(
            AnomalyFlag(
                code="THERMAL_CRITICAL",
                severity="CRITICAL",
                row_ids=hot_crit,
                detail=f"GPU/die temperature exceeded critical threshold ({thermal_critical_c:.1f} C) on {len(hot_crit)} sample(s).",
            )
        )
    elif hot_warn:
        anomalies.append(
            AnomalyFlag(
                code="THERMAL_WARNING",
                severity="WARNING",
                row_ids=hot_warn,
                detail=f"GPU/die temperature entered warning band ({thermal_warning_c:.1f}-{thermal_critical_c:.1f} C) on {len(hot_warn)} sample(s).",
            )
        )

    vram_pcts: list[float] = []
    vram_high_rows: list[int] = []
    for r in normalized:
        if r.vram_used_mib is not None and r.vram_total_mib:
            pct = round(r.vram_used_mib * 100.0 / r.vram_total_mib, 1)
            vram_pcts.append(pct)
            if pct >= vram_pressure_pct:
                vram_high_rows.append(r.row_id)
    if vram_high_rows:
        anomalies.append(
            AnomalyFlag(
                code="VRAM_PRESSURE",
                severity="WARNING",
                row_ids=vram_high_rows,
                detail=f"VRAM occupancy >= {vram_pressure_pct:.0f}% on {len(vram_high_rows)} sample(s).",
            )
        )

    if conversions > 0:
        anomalies.append(
            AnomalyFlag(
                code="UNIT_NORMALIZED",
                severity="INFO",
                row_ids=[r.row_id for r in normalized if r.unit_converted],
                detail=f"Normalized {conversions} non-Celsius reading(s) to Celsius prior to Spark-X2.6 prompting.",
            )
        )

    temps = [r.temp_c for r in normalized]
    powers = [r.gpu_power_w for r in normalized if r.gpu_power_w is not None]
    net_delta = round(normalized[-1].temp_c - normalized[0].temp_c, 3)

    if rollbacks:
        det_class = "CLOCK_ANOMALY"
    elif hot_crit:
        det_class = "THERMAL_THROTTLE_RISK"
    elif gaps and any(g.delta_celsius <= significant_cooling_c for g in gaps):
        det_class = "GAP_WITH_POST_DROP"
    elif gaps:
        det_class = "SENSOR_DROPOUT_GAP"
    elif flatline_runs:
        det_class = "SENSOR_FLATLINE_SUSPECT"
    elif net_delta <= significant_cooling_c:
        det_class = "CONTINUOUS_COOLING"
    else:
        det_class = "CONTINUOUS_STABLE"

    return PreflightAuditResult(
        skill_name=skill.name,
        skill_version=skill.version,
        skill_sha256=skill.skill_sha256,
        manifest_verified=skill.manifest_verified,
        trace_sha256=trace_sha256,
        sample_count=len(normalized),
        expected_cadence_sec=expected_cadence_sec,
        gap_threshold_sec=threshold,
        unit_conversions=conversions,
        clock_rollbacks=rollbacks,
        gaps=gaps,
        flatline_runs=flatline_runs,
        anomalies=anomalies,
        normalized_rows=normalized,
        min_celsius=min(temps),
        max_celsius=max(temps),
        avg_celsius=round(sum(temps) / len(temps), 2),
        net_delta_celsius=net_delta,
        peak_power_w=max(powers) if powers else None,
        peak_vram_pct=max(vram_pcts) if vram_pcts else None,
        deterministic_class=det_class,
    )
