"""CI eval gate: offline quality metrics must stay within committed bounds.

    python -m eval.gate        # exit 1 and list every regression

Runs without an LLM or network, so it can run on every push:
  * the monitoring replay (classifier, detection, alert lifecycle,
    code-only re-plans, currency) - eval/monitoring_eval.py
  * the stored plans from the live verification eval, re-checked with the
    current verifier

LLM-dependent metrics (first-draft pass rate, live re-plans) need Groq
quota and are run by hand; they are reported, not gated.
"""

import sqlite3
import sys
from pathlib import Path
from typing import Dict, List

import yaml

from eval.monitoring_eval import compute_summary
from eval.storage import DB_PATH as EVAL_DB_PATH

THRESHOLDS_PATH = Path(__file__).resolve().parent / "gate_thresholds.yaml"


def stored_plans_summary() -> Dict:
    from models.travel_response import TravelResponse
    from verification.checks import VerificationContext
    from verification.verifier import predict_total_for_plan, verify

    conn = sqlite3.connect(EVAL_DB_PATH)
    rows = conn.execute(
        "SELECT response_json FROM verification_eval_items WHERE response_json IS NOT NULL AND hard_failure = 0"
    ).fetchall()
    conn.close()
    passed = errors = 0
    for (raw,) in rows:
        plan = TravelResponse.model_validate_json(raw)
        report = verify(plan, VerificationContext(predicted_total_usd=predict_total_for_plan(plan)))
        passed += report.passed
        errors += len(report.errors)
    return {
        "n_plans": len(rows),
        "pass_rate_pct": round(100 * passed / len(rows), 1),
        "mean_errors_per_plan": round(errors / len(rows), 2),
    }


def _lookup(summary: Dict, path: str):
    value = summary
    for part in path.split("."):
        value = value[part]
    return value


def check(summaries: Dict[str, Dict], thresholds: Dict) -> List[str]:
    failures = []
    for section, metrics in thresholds.items():
        for path, bound in metrics.items():
            try:
                value = _lookup(summaries[section], path)
            except (KeyError, TypeError):
                failures.append(f"{section}.{path}: missing from the eval output")
                continue
            if value is None:
                failures.append(f"{section}.{path}: no value")
            elif "min" in bound and value < bound["min"]:
                failures.append(f"{section}.{path} = {value}, below the minimum {bound['min']}")
            elif "max" in bound and value > bound["max"]:
                failures.append(f"{section}.{path} = {value}, above the maximum {bound['max']}")
    return failures


def main() -> int:
    thresholds = yaml.safe_load(THRESHOLDS_PATH.read_text(encoding="utf-8"))
    summaries = {"monitoring": compute_summary(), "stored_plans": stored_plans_summary()}
    failures = check(summaries, thresholds)

    n = sum(len(m) for m in thresholds.values())
    if failures:
        print(f"EVAL GATE FAILED: {len(failures)} of {n} metric(s) out of bounds")
        for f in failures:
            print("  - " + f)
        return 1
    print(f"Eval gate passed: {n} metrics within bounds.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
