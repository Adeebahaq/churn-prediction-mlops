import hashlib
import json
import logging
import os
import re
from collections import OrderedDict
from functools import lru_cache
from pathlib import Path

import requests

logger = logging.getLogger(__name__)

PROMPT_VERSION = "v1"
CACHE_SIZE = 500
MAX_EXPLANATION = 600
MAX_ACTION = 300


ALLOWED_FEATURES = {
    "gender", "SeniorCitizen", "Partner", "Dependents", "tenure", "PhoneService",
    "MultipleLines", "InternetService", "OnlineSecurity", "OnlineBackup",
    "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
    "Contract", "PaperlessBilling", "PaymentMethod", "MonthlyCharges", "TotalCharges",
}
SAFE_TEXT = re.compile(r"^[A-Za-z0-9 ()\-./]{1,40}$")

_cache: "OrderedDict[str, dict]" = OrderedDict()


@lru_cache(maxsize=4)
def _prompt_template(path: str) -> str:
    return Path(path).read_text(encoding="utf-8")


def _facts(top_features: list, customer: dict) -> list:
    """Keep only allow-listed features with clean values."""
    facts = []
    for item in top_features or []:
        name = item.get("feature")
        if name not in ALLOWED_FEATURES:
            continue
        value = customer.get(name) if isinstance(customer, dict) else None
        if isinstance(value, bool):
            value = "unknown"
        elif isinstance(value, (int, float)):
            value = round(value, 2)
        elif not (isinstance(value, str) and SAFE_TEXT.match(value)):
            value = "unknown"
        facts.append({
            "feature": name,
            "value": value,
            "effect": "raises" if item.get("shap", 0) > 0 else "lowers",
        })
    return facts


def _build_prompt(risk: str, pct: int, facts: list) -> str:
    path = os.getenv("PROMPT_PATH", f"prompts/{PROMPT_VERSION}.txt")
    lines = "\n".join(f"- {f['feature']} = {f['value']} -> {f['effect']} churn risk" for f in facts)
    return (
        _prompt_template(path)
        .replace("<<RISK>>", risk)
        .replace("<<PERCENT>>", str(pct))
        .replace("<<FACTS>>", lines)
    )


def _call_gemini(prompt: str, timeout: float) -> str:
    model = os.getenv("LLM_MODEL", "gemini-2.5-flash")
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    config = {"temperature": 0.2, "maxOutputTokens": 1500, "responseMimeType": "application/json"}
    if "2.5-flash" in model:
        config["thinkingConfig"] = {"thinkingBudget": 0}  # faster, cheaper, no hidden tokens
    resp = requests.post(
        url,
        headers={"x-goog-api-key": os.environ["LLM_API_KEY"], "Content-Type": "application/json"},
        json={"contents": [{"parts": [{"text": prompt}]}], "generationConfig": config},
        timeout=timeout,
    )
    resp.raise_for_status()
    return resp.json()["candidates"][0]["content"]["parts"][0]["text"]


def _call_ollama(prompt: str, timeout: float) -> str:
    url = os.getenv("OLLAMA_URL", "http://localhost:11434").rstrip("/") + "/api/generate"
    resp = requests.post(
        url,
        json={
            "model": os.getenv("OLLAMA_MODEL", "llama3.2"),
            "prompt": prompt,
            "stream": False,
            "format": "json",
            "options": {"temperature": 0.2},
        },
        timeout=timeout,
    )
    resp.raise_for_status()
    return resp.json()["response"]


def _parse(raw: str) -> dict:

    text = raw.strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)
    data = json.loads(text)
    explanation = data.get("explanation")
    action = data.get("recommended_action")
    if not isinstance(explanation, str) or not isinstance(action, str):
        raise ValueError("missing explanation or recommended_action")
    if not explanation.strip() or not action.strip():
        raise ValueError("empty field")
    return {
        "explanation": explanation.strip()[:MAX_EXPLANATION],
        "recommended_action": action.strip()[:MAX_ACTION],
    }



ACTIONS = {
    "Contract": "Offer a discount for a 1-year or 2-year contract.",
    "tenure": "Reach out with a friendly check-in or onboarding call.",
    "InternetService": "Review the internet service quality and offer a plan check-up.",
    "MonthlyCharges": "Review the plan price and offer a better-value bundle.",
    "TechSupport": "Offer a few months of free tech support.",
    "OnlineSecurity": "Offer a free trial of the online security add-on.",
    "PaymentMethod": "Encourage automatic payment with a small incentive.",
}
DEFAULT_ACTION = {
    "high": "Contact the customer soon with a retention offer.",
    "medium": "Send a light check-in or loyalty offer.",
    "low": "No action needed. Keep monitoring.",
}


def _template(risk: str, pct: int, facts: list) -> dict:
    raises = [f for f in facts if f["effect"] == "raises"][:3]
    lowers = [f for f in facts if f["effect"] == "lowers"][:2]
    parts = [f"This customer has a {risk} risk of churning (about {pct}%)."]
    if raises:
        parts.append("Main factors raising the risk: "
                     + ", ".join(f"{f['feature']} ({f['value']})" for f in raises) + ".")
    if lowers:
        parts.append("Factors lowering it: "
                     + ", ".join(f"{f['feature']} ({f['value']})" for f in lowers) + ".")
    action = DEFAULT_ACTION.get(risk, DEFAULT_ACTION["medium"])
    if risk != "low":
        for f in raises:
            if f["feature"] in ACTIONS:
                action = ACTIONS[f["feature"]]
                break
    return {
        "explanation": " ".join(parts),
        "recommended_action": action,
        "explanation_source": "template",
    }


def explain(probability: float, risk: str, top_features: list, customer: dict) -> dict:
    pct = int(round(probability * 20) * 5)  # nearest 5%, so similar customers share a cache entry
    facts = _facts(top_features, customer)
    provider = os.getenv("LLM_PROVIDER", "hosted").lower()
    if not facts or provider == "template":
        return _template(risk, pct, facts)

    key = hashlib.sha256(json.dumps([PROMPT_VERSION, risk, pct, facts], sort_keys=True).encode()).hexdigest()
    if key in _cache:
        _cache.move_to_end(key)
        return {**_cache[key], "explanation_source": "cache"}

    timeout = float(os.getenv("LLM_TIMEOUT", "8"))
    try:
        prompt = _build_prompt(risk, pct, facts)
        if provider == "hosted":
            if not os.getenv("LLM_API_KEY"):
                raise RuntimeError("LLM_API_KEY not set")
            raw = _call_gemini(prompt, timeout)
        elif provider == "ollama":
            raw = _call_ollama(prompt, timeout)
        else:
            raise RuntimeError(f"unknown LLM_PROVIDER '{provider}'")
        result = _parse(raw)
    except Exception as exc:  
        status = getattr(getattr(exc, "response", None), "status_code", "")
        logger.warning("LLM failed (%s %s), using template", type(exc).__name__, status)
        return _template(risk, pct, facts)

    _cache[key] = result
    while len(_cache) > CACHE_SIZE:
        _cache.popitem(last=False)
    return {**result, "explanation_source": "llm"}