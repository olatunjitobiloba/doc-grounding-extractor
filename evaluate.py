"""Evaluate v1 baseline vs v2 hardened prompts against golden_set.json."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import statistics
import time
from typing import Any, Optional

from dotenv import find_dotenv, load_dotenv
from google import genai

from extractor import DEFAULT_POSTED_ON, MODEL, build_system_prompt, extract_document

SCORED_FIELDS = [
    "doc_type",
    "event_date",
    "event_time",
    "venue",
    "registration_required",
    "secondary_dates",
]

# Reference Flash paid-tier rates used for relative cost comparison across prompt versions
PRICE_IN_PER_M = 0.75
PRICE_OUT_PER_M = 3.75

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def field_match(field: str, got: Any, exp: Any) -> bool:
    """Compare extracted and expected values strictly by field type without empty-string bypasses."""
    if got is None or exp is None:
        return got is exp
    if field == "secondary_dates":
        if not isinstance(got, list) or not isinstance(exp, list):
            return False
        return sorted(str(x).strip() for x in got) == sorted(str(x).strip() for x in exp)
    if field == "venue" and isinstance(got, str) and isinstance(exp, str):
        got_tokens = _TOKEN_RE.findall(got.lower())
        exp_tokens = _TOKEN_RE.findall(exp.lower())
        if not got_tokens or not exp_tokens:
            return False
        got_norm = " ".join(got_tokens)
        exp_norm = " ".join(exp_tokens)
        return got_norm == exp_norm or f" {exp_norm} " in f" {got_norm} "
    if isinstance(exp, str) and isinstance(got, str):
        return got.strip().lower() == exp.strip().lower()
    return got == exp


def run_eval(
    cases: list[dict[str, Any]],
    system_prompt: str,
    tag: str,
    client: Any = None,
    call_delay_s: float = 4.2,
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    latencies: list[int] = []
    tot_in, tot_out, valid_ok, field_hits, field_total = 0, 0, 0, 0, 0

    for idx, case in enumerate(cases):
        if idx > 0 and call_delay_s > 0:
            time.sleep(call_delay_s)
        res = extract_document(case["text"], system_prompt=system_prompt, client=client)
        latencies.append(res["latency_ms"])
        tot_in += res["tokens_in"]
        tot_out += res["tokens_out"]
        if res["ok"]:
            valid_ok += 1

        diffs: list[str] = []
        data = res["data"] or {}
        for field in SCORED_FIELDS:
            field_total += 1
            if field_match(field, data.get(field), case["expected"].get(field)):
                field_hits += 1
            else:
                diffs.append(f"{field}: got {data.get(field)!r}, exp {case['expected'].get(field)!r}")

        rows.append(
            {
                "id": case["id"],
                "ok": res["ok"],
                "attempts": res["attempts"],
                "latency_ms": res["latency_ms"],
                "tokens_in": res["tokens_in"],
                "tokens_out": res["tokens_out"],
                "diffs": diffs,
                "issues": res["issues"],
            }
        )

    n = max(len(cases), 1)
    cost_per_1k = ((tot_in / n) * PRICE_IN_PER_M + (tot_out / n) * PRICE_OUT_PER_M) / 1000.0
    summary = {
        "tag": tag,
        "model": MODEL,
        "cases": len(cases),
        "schema_pass_pct": round(100 * valid_ok / n, 1),
        "field_acc_pct": round(100 * field_hits / max(field_total, 1), 1),
        "p50_ms": round(statistics.median(latencies)) if latencies else 0,
        "avg_tokens_in": round(tot_in / n, 1),
        "avg_tokens_out": round(tot_out / n, 1),
        "cost_per_1k_usd": round(cost_per_1k, 4),
        "pricing_ref": {"in_per_1m_usd": PRICE_IN_PER_M, "out_per_1m_usd": PRICE_OUT_PER_M},
        "rows": rows,
    }
    print(
        f"=== EVAL [{tag}] | Cases: {summary['cases']} | "
        f"Schema Pass: {summary['schema_pass_pct']}% | Field Acc: {summary['field_acc_pct']}% | "
        f"p50: {summary['p50_ms']}ms | Est. Cost/1k: ${summary['cost_per_1k_usd']} ==="
    )
    for row in rows:
        status = "PASS" if (row["ok"] and not row["diffs"]) else "FAIL"
        detail = row["diffs"] or row["issues"] or ""
        print(f"  [{status}] {row['id']:<24} ({row['latency_ms']}ms, {row['attempts']}x) {detail}")
    return summary


def main(argv: Optional[list[str]] = None) -> int:
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Run v1 vs v2 extraction benchmark.")
    parser.add_argument("--out", default=str(here / "eval_report.json"), help="Output JSON report path.")
    parser.add_argument(
        "--delay",
        type=float,
        default=4.2,
        help="Seconds to pause between API calls to stay under free-tier RPM limits.",
    )
    args = parser.parse_args(argv)

    load_dotenv(find_dotenv(usecwd=True))
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        print("Error: GEMINI_API_KEY is not set in the environment or .env file.")
        return 1

    cases = json.loads((here / "golden_set.json").read_text(encoding="utf-8"))
    prompt_v1 = build_system_prompt("v1", DEFAULT_POSTED_ON)
    prompt_v2 = build_system_prompt("v2", DEFAULT_POSTED_ON)

    with genai.Client(api_key=api_key) as client:
        v1 = run_eval(cases, prompt_v1, tag="v1_baseline", client=client, call_delay_s=args.delay)
        if args.delay > 0:
            time.sleep(args.delay)
        v2 = run_eval(cases, prompt_v2, tag="v2_hardened", client=client, call_delay_s=args.delay)

    report = {
        "v1": v1,
        "v2": v2,
        "delta": {
            "schema_pass_pct": round(v2["schema_pass_pct"] - v1["schema_pass_pct"], 1),
            "field_acc_pct": round(v2["field_acc_pct"] - v1["field_acc_pct"], 1),
            "p50_ms": v2["p50_ms"] - v1["p50_ms"],
            "cost_per_1k_usd": round(v2["cost_per_1k_usd"] - v1["cost_per_1k_usd"], 4),
        },
    }
    Path(args.out).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\n--- MEASURED DIFF (v1 -> v2) ---")
    print(f"Schema Pass : {v1['schema_pass_pct']}% -> {v2['schema_pass_pct']}% ({report['delta']['schema_pass_pct']:+}%)")
    print(f"Field Acc   : {v1['field_acc_pct']}% -> {v2['field_acc_pct']}% ({report['delta']['field_acc_pct']:+}%)")
    print(f"p50 Latency : {v1['p50_ms']}ms -> {v2['p50_ms']}ms ({report['delta']['p50_ms']:+}ms)")
    print(f"Cost / 1k   : ${v1['cost_per_1k_usd']} -> ${v2['cost_per_1k_usd']} ({report['delta']['cost_per_1k_usd']:+})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
