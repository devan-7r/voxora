
import math
import numpy as np
import parselmouth

from google.adk.agents import Agent
from audio_utils import load_mono_16k


def _safe_round(value: float, digits: int) -> float | None:
    if value is None or math.isnan(value) or math.isinf(value):
        return None
    return round(float(value), digits)


def analyze_voice_quality(audio_path: str) -> dict:
    try:
        audio, sr = load_mono_16k(audio_path)

        if len(audio) == 0:
            return {"error": "Audio recording is empty."}

        sound = parselmouth.Sound(audio, sampling_frequency=sr)

        point_process = parselmouth.praat.call(
            sound,
            "To PointProcess (periodic, cc)",
            65,
            400
        )

        jitter = parselmouth.praat.call(
            point_process,
            "Get jitter (local)",
            0, 0, 0.0001, 0.02, 1.3
        )

        shimmer = parselmouth.praat.call(
            [sound, point_process],
            "Get shimmer (local)",
            0, 0, 0.0001, 0.02, 1.3, 1.6
        )

        harmonicity = sound.to_harmonicity_cc()

        hnr = parselmouth.praat.call(
            harmonicity,
            "Get mean",
            0,
            0
        )

        jitter_pct = _safe_round(jitter * 100, 3)
        shimmer_pct = _safe_round(shimmer * 100, 3)
        hnr_db = _safe_round(hnr, 2)

        if jitter_pct is None and shimmer_pct is None and hnr_db is None:
            return {
                "status": "unavailable",
                "duration_seconds": round(len(audio) / sr, 2),
                "error": "No reliable voiced segments detected for voice quality measurement.",
            }

        return {
            "status": "success",
            "duration_seconds": round(len(audio) / sr, 2),
            "jitter_local_percent": jitter_pct,
            "shimmer_local_percent": shimmer_pct,
            "hnr_db": hnr_db,
            "note": "Measurements depend on recording quality and suitable voiced segments."
        }

    except Exception as error:
        return {"error": str(error)}


root_agent = Agent(
    name="voice_quality_analyst",
    model="gemini-3.5-flash-lite",
    description="Analyzes jitter, shimmer and HNR from voice recordings.",
    instruction="""
    You are VocalHealth AI's Voice Quality Analyst.

    1. Use analyze_voice_quality to measure the recording.
    2. Explain jitter, shimmer and HNR in simple language.
    3. Report only measurements returned by the tool.
    4. Explain missing or unreliable measurements.
    5. Never invent numerical values.
    6. Never diagnose diseases.
    7. Never label a voice healthy or unhealthy.
    8. Explain that microphone and recording conditions affect results.
    9. Jitter and shimmer require suitable voiced segments.

    Present the results in beginner-friendly language.
    """,
    tools=[analyze_voice_quality]
)
