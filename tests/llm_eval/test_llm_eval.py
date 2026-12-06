import json
import os
import time
from pathlib import Path

import pytest
try:
    from dotenv import load_dotenv
except ImportError:  # CI installs only requirements.txt
    def load_dotenv(*args, **kwargs):
        return False

from tests.llm_eval.checks import FEATURE_TERMS, run_all

load_dotenv()
HERE = Path(__file__).parent
CASES = json.loads((HERE / "cases.json").read_text(encoding="utf-8"))

GOOD = {
    "explanation": "This customer has a high chance of leaving (about 81%). Their tenure of 2 months and "
                   "month-to-month contract raise the risk. Their monthly charges of 85.5 lower it.",
    "recommended_action": "Offer a longer contract.",
}
FACTS = [
    {"feature": "tenure", "value": 2, "effect": "raises"},
    {"feature": "Contract", "value": "Month-to-month", "effect": "raises"},
    {"feature": "MonthlyCharges", "value": 85.5, "effect": "lowers"},
]


def failed(results):
    return [name for name, problems in results.items() if problems]


def test_cases_file_is_valid():
    assert len(CASES) >= 5
    for c in CASES:
        assert c["risk"] in ("low", "medium", "high")
        for f in c["facts"]:
            assert f["feature"] in FEATURE_TERMS, f"unknown feature {f['feature']}"
            assert f["effect"] in ("raises", "lowers")


def test_good_answer_passes_all_checks():
    assert failed(run_all(GOOD, FACTS, 81)) == []


def test_bad_schema_is_caught():
    assert "schema" in failed(run_all({"explanation": ""}, FACTS, 81))
    assert "schema" in failed(run_all("text", FACTS, 81))


def test_unsupplied_feature_is_caught():
    bad = dict(GOOD, explanation=GOOD["explanation"] + " Their fiber optic internet also matters.")
    assert "supplied_only" in failed(run_all(bad, FACTS, 81))


def test_wrong_direction_is_caught():
    bad = dict(GOOD, explanation="Their tenure of 2 months lowers the risk of churn.")
    assert "direction" in failed(run_all(bad, FACTS, 81))


def test_invented_number_is_caught():
    bad = dict(GOOD, explanation="Their tenure of 24 months raises the risk.")
    assert "numbers" in failed(run_all(bad, FACTS, 81))


LIVE = os.getenv("RUN_LLM_EVAL") == "1" and bool(os.getenv("LLM_API_KEY"))


@pytest.mark.skipif(not LIVE, reason="set RUN_LLM_EVAL=1 and LLM_API_KEY to call the real LLM")
def test_live_llm_quality():
    from app.explain import llm

    delay = float(os.getenv("EVAL_DELAY", "7"))
    min_pass = float(os.getenv("EVAL_MIN_PASS", "0.9"))
    rows, passed = [], 0

    for i, case in enumerate(CASES):
        if i:
            time.sleep(delay)
        result, error = None, None
        for attempt in range(3):
            try:
                prompt = llm._build_prompt(case["risk"], case["pct"], case["facts"])
                result = llm._parse(llm._call_gemini(prompt, 20))
                error = None
                break
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
                time.sleep(5)

        if error:
            results = {"call": [error]}
        else:
            results = run_all(result, case["facts"], case["pct"])
        bad = failed(results)
        passed += not bad
        rows.append({"id": case["id"], "passed": not bad, "problems": results, "output": result})
        print(f"{'PASS' if not bad else 'FAIL'}  {case['id']:<22} {bad if bad else ''}")
        for name in bad:
            for problem in results[name]:
                print(f"      - {name}: {problem}")

    rate = passed / len(CASES)
    print(f"\nPassed {passed}/{len(CASES)} ({rate:.0%}), required {min_pass:.0%}")
    (HERE / "last_run.json").write_text(
        json.dumps({"model": os.getenv("LLM_MODEL"), "pass_rate": rate, "cases": rows}, indent=2, default=str),
        encoding="utf-8",
    )
    assert rate >= min_pass
