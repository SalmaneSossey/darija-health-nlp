from backend.app.symptom_extractor import extract_symptoms
from backend.app.urgency_rules import classify_urgency


def test_extract_chest_pain() -> None:
    symptoms = extract_symptoms("3ndi wje3 f sedri")
    assert "chest_pain" in symptoms


def test_high_urgency_breathing() -> None:
    text = "عندي ضيق في التنفس"
    symptoms = extract_symptoms(text)
    result = classify_urgency(text, symptoms)
    assert result["urgency"] == "high"


def test_high_urgency_arabic_script_darija_respiratory_distress() -> None:
    text = "عندي ألم قوي فالصدر وما قادرش نتنفس"
    symptoms = extract_symptoms(text)
    result = classify_urgency(text, symptoms)
    assert "chest_pain" in symptoms
    assert "shortness_of_breath" in symptoms
    assert result["urgency"] == "high"


def test_isolated_vomiting_and_infant_age_do_not_trigger_high_urgency() -> None:
    vomiting = "wldi kayt9aya"
    symptoms = extract_symptoms(vomiting)
    assert "vomiting" in symptoms
    assert classify_urgency(vomiting, symptoms)["urgency"] == "medium"
    infant = "J'ai un bébé de 3 mois."
    assert classify_urgency(infant, extract_symptoms(infant))["urgency"] != "high"
