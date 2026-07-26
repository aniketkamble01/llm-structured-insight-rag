"""
extract.py
----------
Runs every record in data/raw_records.json through an LLM prompt, validates
each response against the Pydantic schema in schema.py, and writes the
validated results to results/validated_results.json.

Two LLM backends are supported (pick one with --backend):
  - "gemini" : uses Google Gemini's free API tier (needs GEMINI_API_KEY env var)
  - "mock"   : a deterministic offline stand-in for the LLM, used so the
               pipeline can be demonstrated / graded without any network
               access or API key. It applies simple keyword heuristics to
               produce a plausible JSON response in the exact same shape
               a real LLM call would return, so the rest of the pipeline
               (parsing + validation) is exercised identically either way.

Usage:
    python extract.py --backend gemini
    python extract.py --backend mock
"""

import os
import sys
import json
import argparse
from pathlib import Path

from pydantic import ValidationError
from schema import ExtractedInsight, ValidatedRecord

BASE_DIR = Path(__file__).parent
DATA_PATH = BASE_DIR / "data" / "raw_records.json"
PROMPT_PATH = BASE_DIR / "prompt_template.txt"
RESULTS_PATH = BASE_DIR / "results" / "validated_results.json"


def load_records():
    with open(DATA_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def load_prompt_template():
    with open(PROMPT_PATH, "r", encoding="utf-8") as f:
        return f.read()


def build_prompt(template: str, customer_message: str) -> str:
    return template.replace("{customer_message}", customer_message)


# ---------------------------------------------------------------------------
# Backend 1: Google Gemini (free API tier)
# ---------------------------------------------------------------------------
def call_gemini(prompt: str) -> str:
    """Calls Gemini and returns the raw text response (expected to be JSON)."""
    import google.generativeai as genai

    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError(
            "GEMINI_API_KEY environment variable is not set. "
            "Get a free key from https://aistudio.google.com/apikey"
        )
    genai.configure(api_key=api_key)
    model = genai.GenerativeModel("gemini-1.5-flash")
    response = model.generate_content(prompt)
    return response.text.strip()


# ---------------------------------------------------------------------------
# Backend 2: Offline mock (no network / no API key needed)
# ---------------------------------------------------------------------------
def call_mock(prompt: str, customer_message: str) -> str:
    """
    Deterministic stand-in for an LLM call. Uses simple keyword heuristics
    so the pipeline is fully runnable offline for demo/grading purposes.
    Returns a JSON string in the exact shape a real LLM is instructed to
    produce (see prompt_template.txt).
    """
    text_lower = customer_message.lower()

    # crude category heuristic
    if any(k in text_lower for k in ["charge", "refund", "billing", "payment", "subscription"]):
        category = "Billing"
    elif any(k in text_lower for k in ["crash", "bug", "load", "slow", "error", "upload"]):
        category = "Technical Issue"
    elif any(k in text_lower for k in ["locked", "login", "password", "email address", "access"]):
        category = "Account Access"
    elif any(k in text_lower for k in ["order", "arrive", "delivery", "shipping"]):
        category = "Shipping/Delivery"
    elif any(k in text_lower for k in ["dashboard", "redesign", "love", "great", "kudos", "different from what was shown"]):
        category = "Product Feedback"
    elif any(k in text_lower for k in ["dark mode", "feature", "api", "add-on"]):
        category = "Feature Request"
    else:
        category = "General Inquiry"

    # crude urgency heuristic
    if any(k in text_lower for k in ["urgent", "immediately", "furious", "asap", "locked", "tomorrow", "hours"]):
        urgency = "high"
    elif any(k in text_lower for k in ["annoyed", "frustrat", "third time", "please", "disappointed", "wasted"]):
        urgency = "medium"
    else:
        urgency = "low"

    summary = customer_message.strip().split(".")[0][:120]

    return json.dumps({"category": category, "urgency": urgency, "summary": summary})


# ---------------------------------------------------------------------------
# Parsing + validation
# ---------------------------------------------------------------------------
def parse_and_validate(raw_response: str, record_id: int, record_text: str):
    """
    Parses the raw LLM string into JSON, then validates it against the
    ExtractedInsight schema. Returns (ValidatedRecord | None, error | None).
    """
    try:
        parsed = json.loads(raw_response)
    except json.JSONDecodeError as e:
        return None, f"JSON parse error: {e}"

    try:
        insight = ExtractedInsight(**parsed)
    except ValidationError as e:
        return None, f"Schema validation error: {e}"

    validated = ValidatedRecord(id=record_id, text=record_text, extraction=insight)
    return validated, None


def run_pipeline(backend: str):
    records = load_records()
    template = load_prompt_template()

    validated_results = []
    failures = []

    for record in records:
        prompt = build_prompt(template, record["text"])

        if backend == "gemini":
            raw_response = call_gemini(prompt)
        elif backend == "mock":
            raw_response = call_mock(prompt, record["text"])
        else:
            raise ValueError(f"Unknown backend: {backend}")

        validated, error = parse_and_validate(raw_response, record["id"], record["text"])

        if validated is not None:
            validated_results.append(json.loads(validated.model_dump_json()))
        else:
            print(f"[WARN] Record {record['id']} failed validation: {error}")
            failures.append({"id": record["id"], "raw_response": raw_response, "error": error})

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(validated_results, f, indent=2, ensure_ascii=False)

    print(f"\nProcessed {len(records)} records.")
    print(f"Validated successfully: {len(validated_results)}")
    print(f"Failed validation: {len(failures)}")
    print(f"Results saved to: {RESULTS_PATH}")

    return validated_results, failures


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run structured extraction pipeline.")
    parser.add_argument(
        "--backend", choices=["gemini", "mock"], default="mock",
        help="Which LLM backend to use (default: mock, works offline with no API key)."
    )
    args = parser.parse_args()
    run_pipeline(args.backend)
