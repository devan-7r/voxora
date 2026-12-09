
from google.adk.agents import Agent

# Import all six specialist agents
from pitch_agent.agent import root_agent as pitch
from voice_quality_agent.agent import root_agent as voice
from speech_agent.agent import root_agent as speech
from breathing_agent.agent import root_agent as breathing
from performance_coach_agent.agent import root_agent as coach
from safety_reviewer_agent.agent import root_agent as safety


def generate_vocalhealth_report(
    pitch_results: str,
    voice_quality_results: str,
    speech_results: str,
    breathing_results: str,
    coaching_results: str,
    safety_results: str
) -> dict:

    return {
        "report_title": "Voxora - Voice Analysis Report",
        "sections": {
            "pitch_analysis": pitch_results,
            "voice_quality_analysis": voice_quality_results,
            "speech_analysis": speech_results,
            "breathing_analysis": breathing_results,
            "performance_coaching": coaching_results,
            "safety_review": safety_results
        },
        "important_disclaimer": (
            "This report describes technical voice characteristics "
            "and general speaking exercises. It is not a medical "
            "diagnosis and cannot confirm or rule out diseases. "
            "Breathing rate must not be inferred from silent intervals."
        )
    }


root_agent = Agent(
    name="vocalhealth_coordinator",
    model="gemini-3.5-flash-lite",

    description=(
        "Coordinates six specialist agents to produce "
        "a structured VocalHealth voice analysis report."
    ),

    instruction="""
    You are the main Coordinator of VocalHealth AI.

    You manage six specialist agents:

    1. Pitch Analyst
    2. Voice Quality Analyst
    3. Speech Analyst
    4. Breathing Analyst
    5. Performance Coach
    6. Safety Reviewer

    WORKFLOW:

    When the user provides an audio file path:

    1. Delegate pitch analysis to Pitch Analyst.
    2. Delegate voice quality analysis to Voice Quality Analyst.
    3. Delegate speech analysis to Speech Analyst.
    4. Delegate low-energy interval analysis to Breathing Analyst.
    5. Give available speech results to Performance Coach.
    6. Give all available analysis summaries to Safety Reviewer.

    Collect the actual outputs from the specialists.

    Then use generate_vocalhealth_report to organise
    their results into one report.

    IMPORTANT RULES:

    - Never invent numerical measurements.
    - Never modify specialist measurements.
    - Clearly identify unavailable measurements.
    - Never interpret silence as confirmed breathing.
    - Never diagnose diseases.
    - Never label a person medically healthy or unhealthy.
    - Keep technical measurements separate from coaching.
    - Include the safety review and disclaimer.
    - If a specialist fails, report that its analysis is unavailable.
    - Do not pretend an agent ran if it did not.

    Present the final report in clear, beginner-friendly language.
    """,

    tools=[generate_vocalhealth_report],

    sub_agents=[
        pitch,
        voice,
        speech,
        breathing,
        coach,
        safety
    ]
)
