from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, Field, StringConstraints


class PredictRequest(BaseModel):
    message: str = Field(..., min_length=1)


class PredictResponse(BaseModel):
    input_text: str
    normalized_text: str
    predicted_specialty: str
    specialty_confidence: float | None
    top_predictions: list[dict[str, float | str]] = Field(default_factory=list)
    urgency: str
    urgency_reason: str
    symptoms: list[str]
    recommendation: str
    disclaimer: str


class GuidanceRequest(BaseModel):
    question: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1, max_length=500)
    ]
    mode: Literal["extractive", "generative"] = "extractive"


class GuidanceSource(BaseModel):
    id: str
    title: str
    url: str
    passage: str
    similarity: float


class GuidanceResponse(BaseModel):
    mode: Literal["extractive", "generative"]
    status: Literal["answered", "insufficient_evidence"]
    answer: str
    source_ids: list[str] = Field(default_factory=list)
    retrieved: list[GuidanceSource] = Field(default_factory=list)
