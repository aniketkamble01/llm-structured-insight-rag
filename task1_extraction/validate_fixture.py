"""
validate_fixture.py
--------------------
Demonstrates schema-validation failure handling using a HARD-CODED malformed
LLM output (we do not rely on the live LLM spontaneously producing a bad
response). This fixture is modeled on a realistic bad response an LLM could
return: wrong casing on the enum field, plus an unexpected extra field.

Run:
    python validate_fixture.py
"""

import json
from pydantic import ValidationError
from schema import ExtractedInsight

# ---------------------------------------------------------------------------
# The hardcoded malformed fixture (authored by hand, modeled on a realistic
# bad LLM response).
#
# Problems with this fixture, on purpose:
#   1. "urgency": "HIGH!!"   -> wrong casing + extra punctuation.
#                               Not one of the allowed literal values
#                               ("low" | "medium" | "high").
#   2. "confidence": 0.87    -> an extra field the schema does not expect.
#      (Pydantic, by default, IGNORES unknown extra fields rather than
#      erroring on them -- so this alone would NOT fail validation. The
#      real failure here is caused by the invalid "urgency" value.)
# ---------------------------------------------------------------------------
MALFORMED_FIXTURE = {
    "category": "Billing",
    "urgency": "HIGH!!",
    "summary": "Customer was double-charged and wants an urgent refund.",
    "confidence": 0.87,
}


def handle_malformed_record(raw_dict: dict):
    """
    Attempts to validate raw_dict against ExtractedInsight.
    On failure, applies a normalization strategy (lower-case + strip
    punctuation from the urgency field) and retries once. If it still
    fails, the record is flagged and discarded (not silently accepted).
    """
    try:
        validated = ExtractedInsight(**raw_dict)
        return validated, "validated_first_try"
    except ValidationError as e:
        print("[VALIDATION FAILED] First attempt raised:")
        print(str(e))
        print()

        # --- Normalization attempt ---------------------------------------
        normalized = dict(raw_dict)
        if "urgency" in normalized and isinstance(normalized["urgency"], str):
            cleaned = normalized["urgency"].lower().strip(" !.")
            normalized["urgency"] = cleaned
        # drop any field not defined on the schema
        allowed_keys = set(ExtractedInsight.model_fields.keys())
        normalized = {k: v for k, v in normalized.items() if k in allowed_keys}

        try:
            validated = ExtractedInsight(**normalized)
            print("[RECOVERED] Normalization fixed the record:")
            print(validated.model_dump_json())
            return validated, "recovered_after_normalization"
        except ValidationError as e2:
            print("[DISCARDED] Still invalid after normalization, flagging record:")
            print(str(e2))
            return None, "discarded_unfixable"


if __name__ == "__main__":
    print("=" * 70)
    print("Feeding hardcoded malformed fixture through the validation step")
    print("=" * 70)
    print("Raw fixture:")
    print(json.dumps(MALFORMED_FIXTURE, indent=2))
    print()

    result, outcome = handle_malformed_record(MALFORMED_FIXTURE)

    print()
    print("=" * 70)
    print(f"OUTCOME: {outcome}")
    print("=" * 70)
