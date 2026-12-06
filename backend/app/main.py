from __future__ import annotations

from fastapi import FastAPI, HTTPException

from .model_loader import specialty_model
from .preprocessing import normalize_text
from .rag import GenerationUnavailable, answer_guidance
from .recommendation import DISCLAIMER, build_recommendation
from .schemas import GuidanceRequest, GuidanceResponse, PredictRequest, PredictResponse
from .symptom_extractor import extract_symptoms
from .urgency_rules import classify_urgency


app = FastAPI(
    title="Darija Health NLP",
    description="Moroccan medical triage orientation API. This API does not diagnose.",
    version="0.1.0",
)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/guidance", response_model=GuidanceResponse)
def guidance(request: GuidanceRequest) -> GuidanceResponse:
    """Explore sourced public health service information with a synthetic question."""
    try:
        return answer_guidance(request)
    except GenerationUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest) -> PredictResponse:
    normalized = normalize_text(request.message)
    symptoms = extract_symptoms(normalized)
    specialty, confidence, top_predictions = specialty_model.predict(normalized, symptoms)
    urgency = classify_urgency(normalized, symptoms)
    return PredictResponse(
        input_text=request.message,
        normalized_text=normalized,
        predicted_specialty=specialty,
        specialty_confidence=confidence,
        top_predictions=top_predictions,
        urgency=urgency["urgency"],
        urgency_reason=urgency["reason"],
        symptoms=symptoms,
        recommendation=build_recommendation(urgency["urgency"], specialty),
        disclaimer=DISCLAIMER,
    )
