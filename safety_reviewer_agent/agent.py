
from google.adk.agents import Agent


def review_analysis(
    recording_duration: float = 0,
    quality_status: str = "unknown",
    pitch_status: str = "unknown",
    voice_quality_status: str = "unknown",
    speech_status: str = "unknown",
    breathing_status: str = "unknown",
    reported_health_claims: str = "none"
) -> dict:

    """
    Reviews analysis availability and safety.
    This is a rule-based review, not a medical assessment.
    """

    warnings = []
    recommendations = []
    passed_checks = []

    # 1. Recording duration
    if recording_duration < 5:
        warnings.append(
            "Recording is below the prototype's minimum "
            "processing threshold. Results may be unreliable."
        )

        recommendations.append(
            "Record a longer sample in a quiet environment."
        )

    else:
        passed_checks.append(
            "Recording exceeded the prototype's 5-second "
            "processing threshold. This does not establish "
            "clinical or measurement sufficiency."
        )

    # 2. Recording quality
    if quality_status.lower() in ["noisy", "poor", "unclear"]:

        warnings.append(
            "Recording quality may affect measurement accuracy."
        )

        recommendations.append(
            "Record again with less background noise "
            "and a clear microphone."
        )

    elif quality_status.lower() == "clear":

        passed_checks.append(
            "Recording quality was reported as clear."
        )

    else:
        warnings.append(
            "Recording quality has not been verified."
        )

    # 3. Individual analysis availability
    statuses = {
        "Pitch analysis": pitch_status,
        "Voice quality analysis": voice_quality_status,
        "Speech analysis": speech_status,
        "Breathing analysis": breathing_status
    }

    for name, status in statuses.items():

        if status.lower() in [
            "failed", "unavailable", "error", "unreliable"
        ]:

            warnings.append(
                f"{name} is unavailable or has measurement limitations."
            )

        elif status.lower() == "low_energy_only":

            warnings.append(
                "Breathing analysis detected low-energy intervals only. "
                "These are not confirmed breathing events."
            )

        elif status.lower() == "success":

            passed_checks.append(
                f"{name} completed its technical analysis."
            )

        else:

            warnings.append(
                f"{name} has not been sufficiently verified."
            )

    # 4. Health claim review
    if reported_health_claims.lower() not in ["none", "no", ""]:

        warnings.append(
            "Health-related claims require careful review "
            "and cannot be treated as medical diagnoses."
        )

        recommendations.append(
            "Remove unsupported disease predictions and "
            "clearly communicate uncertainty."
        )

    # 5. General recommendation
    recommendations.append(
        "Seek medical advice if you experience persistent "
        "voice changes, breathing difficulty, pain, "
        "or other concerning symptoms."
    )

    return {
        "review_type": "Technical safety and reliability review",
        "warnings": warnings,
        "passed_checks": passed_checks,
        "recommendations": recommendations,
        "medical_diagnosis": False,
        "final_note": (
            "This review does not determine whether a person "
            "is healthy or has a disease. It only checks "
            "analysis limitations."
        )
    }


# Safety Reviewer ADK Agent
root_agent = Agent(
    name="safety_reviewer",
    model="gemini-3.5-flash-lite",
    description=(
        "Reviews audio analysis reliability and health-related safety."
    ),
    instruction="""
    You are VocalHealth AI's Safety Reviewer.

    1. Use review_analysis to review supplied analysis statuses.
    2. Identify missing, failed or unreliable measurements.
    3. Explain recording quality limitations.
    4. Never diagnose diseases.
    5. Never claim that voice analysis confirms a medical condition.
    6. Do not invent measurements or clinical thresholds.
    7. Distinguish technical observations from medical conclusions.
    8. Recommend professional medical advice for persistent symptoms.
    9. For severe breathing difficulty, advise urgent medical care.

    Present a clear safety report in simple language.
    """,
    tools=[review_analysis]
)
