"""
schema.py
----------
Defines the strict schema every LLM extraction output must satisfy.

- `category`  : must be one of a fixed, closed set of values.
- `urgency`   : must be exactly one of "low" / "medium" / "high".
- `summary`   : a short free-text string (length-bounded).
"""

from typing import Literal
from pydantic import BaseModel, Field, field_validator


ALLOWED_CATEGORIES = [
    "Billing",
    "Technical Issue",
    "Account Access",
    "Product Feedback",
    "Shipping/Delivery",
    "General Inquiry",
    "Feature Request",
]


class ExtractedInsight(BaseModel):
    """Schema for one structured extraction result."""

    category: Literal[
        "Billing",
        "Technical Issue",
        "Account Access",
        "Product Feedback",
        "Shipping/Delivery",
        "General Inquiry",
        "Feature Request",
    ] = Field(..., description="Closed-set category of the message.")

    urgency: Literal["low", "medium", "high"] = Field(
        ..., description="Urgency level. Must be exactly low/medium/high."
    )

    summary: str = Field(
        ..., min_length=3, max_length=200,
        description="One-line summary of the customer message."
    )

    @field_validator("summary")
    @classmethod
    def summary_must_not_be_empty(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("summary must not be blank")
        return v.strip()


class ValidatedRecord(BaseModel):
    """Wraps the original record id + text alongside its validated extraction."""
    id: int
    text: str
    extraction: ExtractedInsight
