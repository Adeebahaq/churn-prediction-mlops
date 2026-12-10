import re

FEATURE_TERMS = {
    "gender": ["gender", "female", "male"],
    "SeniorCitizen": ["senior", "elderly"],
    "Partner": ["partner"],
    "Dependents": ["dependent"],
    "tenure": ["tenure"],
    "PhoneService": ["phone service"],
    "MultipleLines": ["multiple lines"],
    "InternetService": ["internet", "fiber", "fibre", "dsl"],
    "OnlineSecurity": ["online security"],
    "OnlineBackup": ["online backup", "backup"],
    "DeviceProtection": ["device protection"],
    "TechSupport": ["tech support", "technical support"],
    "StreamingTV": ["streaming tv"],
    "StreamingMovies": ["streaming movies"],
    "Contract": ["contract", "month-to-month", "one-year", "two-year", "one year", "two year"],
    "PaperlessBilling": ["paperless"],
    "PaymentMethod": ["payment method", "electronic check", "credit card", "bank transfer", "mailed check"],
    "MonthlyCharges": ["monthly charge", "monthly bill", "monthly fee"],
    "TotalCharges": ["total charge", "total bill"],
}
RAISE_WORDS = ("raise", "increase", "elevate", "heighten", "push", "drive", "contribut", "add to")
LOWER_WORDS = ("lower", "reduce", "decrease", "protect", "offset", "mitigate", "lessen")


def _mentions(text: str, feature: str) -> bool:
    terms = FEATURE_TERMS.get(feature, [feature.lower()])
    return any(re.search(r"\b" + re.escape(t), text) for t in terms)


def _sentences(text: str):
    return [s for s in re.split(r"(?<=[.!?])\s+", text.lower()) if s.strip()]


def check_schema(result) -> list:
    problems = []
    if not isinstance(result, dict):
        return ["result is not an object"]
    for key in ("explanation", "recommended_action"):
        val = result.get(key)
        if not isinstance(val, str) or not val.strip():
            problems.append(f"'{key}' is missing or empty")
    if isinstance(result.get("explanation"), str) and len(result["explanation"]) > 800:
        problems.append("explanation is longer than 800 characters")
    return problems


def check_only_supplied_features(explanation: str, facts: list) -> list:

    text = explanation.lower()
    supplied = {f["feature"] for f in facts}
    return [
        f"mentions '{feat}', which was not supplied"
        for feat in FEATURE_TERMS
        if feat not in supplied and _mentions(text, feat)
    ]


def check_direction(explanation: str, facts: list) -> list:
    problems = []
    for sentence in _sentences(explanation):
        mentioned = [f for f in facts if _mentions(sentence, f["feature"])]
        effects = {f["effect"] for f in mentioned}
        if len(effects) != 1:
            continue
        effect = effects.pop()
        says_raise = any(w in sentence for w in RAISE_WORDS)
        says_lower = any(w in sentence for w in LOWER_WORDS)
        if effect == "raises" and says_lower and not says_raise:
            problems.append(f"direction wrong (should raise risk): '{sentence}'")
        if effect == "lowers" and says_raise and not says_lower:
            problems.append(f"direction wrong (should lower risk): '{sentence}'")
    return problems


def check_numbers(explanation: str, facts: list, pct: int) -> list:
    allowed = [float(pct) + d for d in (-2, -1, 0, 1, 2)]
    for f in facts:
        if isinstance(f["value"], (int, float)) and not isinstance(f["value"], bool):
            allowed.append(float(f["value"]))
    problems = []
    for raw in re.findall(r"\d+(?:\.\d+)?", explanation.replace(",", "")):
        if not any(abs(float(raw) - a) < 0.051 for a in allowed):
            problems.append(f"number {raw} is not in the input")
    return problems


def run_all(result, facts: list, pct: int) -> dict:
    schema = check_schema(result)
    if schema:
        return {"schema": schema, "supplied_only": [], "direction": [], "numbers": []}
    text = result["explanation"]
    return {
        "schema": [],
        "supplied_only": check_only_supplied_features(text, facts),
        "direction": check_direction(text, facts),
        "numbers": check_numbers(text, facts, pct),
    }
