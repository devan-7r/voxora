
from google.adk.agents import Agent


def create_voice_training_plan(
    speaking_rate_wpm: float = 0,
    pause_count: int = 0,
    voice_goal: str = "clear and confident speaking"
) -> dict:
    """
    Creates a beginner-friendly voice training plan.
    Uses only the measurements supplied to the tool.
    """

    exercises = []

    if speaking_rate_wpm > 180:
        exercises.append({
            "name": "Controlled Pace Exercise",
            "duration": "3 minutes",
            "instructions": (
                "Read a short paragraph slowly. "
                "Pause briefly at commas and full stops."
            )
        })

    elif 0 < speaking_rate_wpm < 110:
        exercises.append({
            "name": "Fluent Speaking Exercise",
            "duration": "3 minutes",
            "instructions": (
                "Read a short paragraph aloud at a comfortable "
                "natural pace. Avoid forcing yourself to speak faster."
            )
        })

    else:
        exercises.append({
            "name": "Natural Pace Practice",
            "duration": "3 minutes",
            "instructions": (
                "Read a paragraph aloud at a comfortable pace. "
                "Focus on clear and natural delivery."
            )
        })

    if pause_count > 8:
        exercises.append({
            "name": "Sentence Flow Practice",
            "duration": "3 minutes",
            "instructions": (
                "Read complete sentences while pausing at "
                "natural punctuation rather than between words."
            )
        })

    exercises.extend([
        {
            "name": "Articulation Practice",
            "duration": "2 minutes",
            "instructions": (
                "Repeat simple tongue twisters slowly and clearly. "
                "Focus on accurate pronunciation."
            )
        },
        {
            "name": "Voice Projection Practice",
            "duration": "2 minutes",
            "instructions": (
                "Speak a short paragraph at a comfortable volume. "
                "Keep your posture relaxed and avoid shouting."
            )
        }
    ])

    return {
        "status": "success",
        "voice_goal": voice_goal,
        "input_speaking_rate_wpm": speaking_rate_wpm,
        "input_pause_count": pause_count,
        "training_plan": exercises,
        "reminder": (
            "These are general voice coaching exercises, "
            "not medical treatment. Stop if speaking causes pain "
            "or discomfort."
        )
    }


root_agent = Agent(
    name="performance_coach",
    model="gemini-3.5-flash-lite",
    description="Creates personalised voice and speech improvement exercises.",
    instruction="""
    You are VocalHealth AI's Performance Coach.

    1. Use create_voice_training_plan to create an exercise plan.
    2. Explain each exercise in beginner-friendly language.
    3. Focus on speaking clarity, pace, articulation and projection.
    4. Never invent measured speech values.
    5. Never diagnose medical conditions.
    6. Never promise that exercises will cure a voice problem.
    7. Do not encourage shouting or straining the voice.
    8. Keep recommendations practical and safe.

    Present a simple daily practice routine.
    """,
    tools=[create_voice_training_plan]
)
