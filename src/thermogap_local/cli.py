"""One-click CLI for ThermoGap-Local (capture real GPU telemetry, run SkillHub + Spark-X2.6 audit, launch Web Console)."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from thermogap_local.sensors import (
    capture_live_sample,
    load_jsonl_trace,
    load_replay_scenarios,
    save_jsonl_trace,
    scenario_to_samples,
)
from thermogap_local.skillhub_runner import load_skillhub_skill, run_skillhub_preflight
from thermogap_local.spark_engine import SparkEndpointConfig, run_spark_diagnosis
from thermogap_local.server import (
    LIVE_JSONL_PATH,
    REPLAY_PATH,
    SKILL_DIR,
    format_report_markdown,
)


def cmd_capture(args: argparse.Namespace) -> int:
    """Capture real physical RTX 3070 + CPU/RAM telemetry samples (optionally injecting a deliberate collector pause)."""
    samples = []
    t0 = time.time()
    for i in range(1, args.count + 1):
        sample = capture_live_sample(i, t0, include_cpu_cim=(i == 1 or i % 3 == 0))
        samples.append(sample)
        if i == args.pause_after and args.pause_sec > 0:
            time.sleep(args.pause_sec)
        elif i < args.count:
            time.sleep(args.interval)

    out_path = Path(args.out)
    digest = save_jsonl_trace(samples, out_path)
    print(
        json.dumps(
            {
                "status": "captured",
                "count": len(samples),
                "output": str(out_path.name),
                "sha256": digest,
                "first_gpu_temp_c": samples[0].value_celsius,
                "last_gpu_temp_c": samples[-1].value_celsius,
            },
            indent=2,
        )
    )
    return 0


def cmd_audit(args: argparse.Namespace) -> int:
    """Run SkillHub preflight + Spark-X2.6 diagnosis + Fail-Closed Gate from CLI."""
    skill = load_skillhub_skill(SKILL_DIR)
    if args.scenario:
        scenarios = load_replay_scenarios(REPLAY_PATH)
        target = next((s for s in scenarios if s["id"] == args.scenario), None)
        if target is None:
            raise SystemExit(f"Unknown scenario: {args.scenario}")
        samples, sha = scenario_to_samples(target)
        cadence = float(target.get("expected_cadence_sec", args.cadence))
        label = str(target["title"])
    else:
        path = Path(args.jsonl)
        samples, sha = load_jsonl_trace(path)
        cadence = args.cadence
        label = f"JSONL Trace ({path.name})"

    audit = run_skillhub_preflight(samples, sha, skill, expected_cadence_sec=cadence)
    cfg = SparkEndpointConfig.from_env()
    if args.spark_endpoint:
        cfg = SparkEndpointConfig(endpoint_url=args.spark_endpoint, model_id=args.model)

    rep = run_spark_diagnosis(
        audit,
        scenario_label=label,
        config=cfg,
        try_live_endpoint=bool(args.spark_endpoint),
        simulate_hallucination=args.simulate_hallucination,
    )
    if args.out_md:
        Path(args.out_md).write_text(format_report_markdown(rep.to_dict()), encoding="utf-8", newline="\n")

    print(
        json.dumps(
            {
                "scenario": rep.scenario_label,
                "deterministic_class": rep.audit.deterministic_class,
                "fail_closed_gate": rep.fail_closed_gate,
                "health_score": rep.health.score,
                "health_grade": rep.health.grade,
                "execution_mode": rep.execution_mode,
                "gaps_detected": len(rep.audit.gaps),
                "cited_rows_verified": rep.cited_rows_verified,
            },
            indent=2,
        )
    )
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    uvicorn.run("thermogap_local.server:app", host=args.host, port=args.port, log_level="warning")
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description="ThermoGap-Local CLI (Spark-X2.6 x SkillHub)")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_cap = sub.add_parser("capture", help="Capture live sanitized RTX 3070 + CPU/RAM hardware telemetry")
    p_cap.add_argument("--count", type=int, default=12)
    p_cap.add_argument("--interval", type=float, default=1.0)
    p_cap.add_argument("--pause-after", type=int, default=6, help="Pause collector after N samples to create a real physical TS_GAP")
    p_cap.add_argument("--pause-sec", type=float, default=6.0, help="Duration in seconds of deliberate physical collector pause")
    p_cap.add_argument("--out", default=str(LIVE_JSONL_PATH))
    p_cap.set_defaults(func=cmd_capture)

    p_aud = sub.add_parser("audit", help="Run SkillHub preflight + Spark-X2.6 diagnosis + Fail-Closed Gate")
    p_aud.add_argument("--jsonl", default=str(LIVE_JSONL_PATH))
    p_aud.add_argument("--scenario", default=None)
    p_aud.add_argument("--cadence", type=float, default=2.0)
    p_aud.add_argument("--spark-endpoint", default=None)
    p_aud.add_argument("--model", default="Spark-X2.6-4B")
    p_aud.add_argument("--simulate-hallucination", action="store_true")
    p_aud.add_argument("--out-md", default=None)
    p_aud.set_defaults(func=cmd_audit)

    p_srv = sub.add_parser("serve", help="Start the local offline Web Console")
    p_srv.add_argument("--host", default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=8765)
    p_srv.set_defaults(func=cmd_serve)

    args = parser.parse_args()
    raise SystemExit(args.func(args))


if __name__ == "__main__":
    main()
